"""교통 소음 환경에서 VAD 들의 강건성을 비교한다.

비교 대상 (--model 이름=백엔드[:경로])
  rnnoise:<librnnoise.so>  RNNoise (48 kHz, 10 ms 프레임). VAD 확률과 노이즈 제거 출력을 함께 낸다
  silero                   Silero VAD (silero-vad 패키지, 16 kHz, 32 ms 청크, 상태 유지 스트리밍)
  firered                  FireRedVAD Stream-VAD (16 kHz, 10 ms 프레임, 인과적 스트리밍 모델)
  webrtc                   WebRTC VAD (16 kHz, 10 ms 프레임, 이진 판정. 점수 = 모드 0~3 중 발화로 본 모드 수)

평가 데이터
  음성: KsponSpeech_eval(학습에 안 쓴 발화, 16 kHz pcm)에서 --n 개를 고정 시드로 뽑는다.
  소음: 도시 소리 데이터 교통소음 검증 세트(VS_1)를 prep_data.py noise --all 로 만든 bg.pcm·fg.pcm.
  발화마다 앞뒤에 0.5~1.5 s 무음을 두고 배경 소음을 깔고, 절반은 전경 소음(경적·사이렌)을 더해
  SNR(--snrs, 발화 구간 전력 기준)을 맞춘다. 모든 모델이 같은 48 kHz 혼합 신호를 받는다
  (16 kHz 모델에는 같은 신호를 1/3 로 내려 준다).

정답: 깨끗한 음성의 10 ms 프레임 RMS 가 그 발화 최대 프레임 RMS 보다 40 dB 이상 낮지 않으면 발화.
모델 출력은 프레임 중심 시각이 가장 가까운 것을 10 ms 정답 프레임에 붙인다.

지표
  auc          프레임 점수의 ROC-AUC (주 지표, 임계값과 무관)
  tpr@fpr5     비발화 프레임의 5% 만 발화로 잘못 잡도록 임계값을 맞췄을 때 발화 프레임 검출률
  recall@0.5   임계값 0.5 에서 발화 프레임 검출률 (webrtc 는 모드 3 판정)
  fa@0.5       임계값 0.5 에서 비발화 프레임을 발화로 잘못 잡는 비율 (webrtc 는 모드 3 판정)
  auc_fg       전경 소음(경적·사이렌)이 섞인 발화만의 AUC
  sisdr_out    RNNoise 출력의 SI-SDR(dB, 깨끗한 음성 기준). 다른 VAD 는 오디오를 내지 않아 빈칸

  python tools/eval_vad.py --speech <KsponSpeech_eval 폴더> --noise <bg.pcm·fg.pcm 폴더> \\
      --model "RNNoise 사전학습=rnnoise:build/up_Ga_12/librnnoise.so.0.4.1" --model "Silero=silero" ... --out results/x.md
"""
import argparse
import ctypes
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR, FRAME = 48000, 480
ROOT = Path(__file__).resolve().parent.parent
FIRERED_MODEL = os.environ.get("FIRERED_MODEL", "/mnt/data/models/FireRedVAD/Stream-VAD")


# ── 평가 데이터 ──────────────────────────────────────────────────────────────

def load_pcm48(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<i2").astype(np.float32)


def build_mixtures(a):
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    utts = sorted(Path(a.speech).rglob("*.pcm"))
    utts = rng.sample(utts, min(a.n, len(utts)))
    bg, fg = load_pcm48(Path(a.noise) / "bg.pcm"), load_pcm48(Path(a.noise) / "fg.pcm")
    parts = {"clean": [], "label": [], "bg": [], "fg": [], "has_fg": []}
    for u in utts:
        s = np.fromfile(u, dtype="<i2").astype(np.float32)
        s = resample_poly(s, 3, 1).astype(np.float32)
        s = s[: len(s) // FRAME * FRAME]
        if len(s) < FRAME * 50:  # 0.5 s 미만 발화는 뺀다
            continue
        pre, post = (int(rng.uniform(0.5, 1.5) * SR) // FRAME * FRAME for _ in range(2))
        seg = np.concatenate([np.zeros(pre, np.float32), s, np.zeros(post, np.float32)])
        rms = np.sqrt(np.mean(seg.reshape(-1, FRAME) ** 2, axis=1) + 1e-9)
        lab = 20 * np.log10(rms / rms.max()) > -40
        L = len(seg)
        o = nrng.integers(0, len(bg) - L)
        b = bg[o : o + L]
        f = np.zeros(L, np.float32)
        use_fg = rng.random() < 0.5
        if use_fg:
            o = nrng.integers(0, len(fg) - L)
            f = fg[o : o + L]
        parts["clean"].append(seg); parts["label"].append(lab); parts["bg"].append(b); parts["fg"].append(f)
        parts["has_fg"].append(np.full(len(lab), use_fg))
    return parts


def mix(parts, snr):
    out = []
    for c, lab, b, f in zip(parts["clean"], parts["label"], parts["bg"], parts["fg"]):
        sp = np.mean(c.reshape(-1, FRAME)[lab] ** 2)
        n = b + f
        n = n * np.sqrt(sp / (np.mean(n**2) + 1e-9) / 10 ** (snr / 10))
        out.append(c + n)
    m = np.concatenate(out)
    peak = np.abs(m).max()
    g = 32000 / peak if peak > 32000 else 1.0  # 클리핑 방지(음성·소음 같은 비율로 줄임)
    return np.clip(m * g, -32768, 32767).astype(np.float32), g


def align(scores: np.ndarray, first_center_ms: float, hop_ms: float, n_ref: int) -> np.ndarray:
    """백엔드 프레임 점수를 10 ms 정답 프레임(중심 10i+5 ms)에 가장 가까운 중심끼리 붙인다."""
    t = np.arange(n_ref) * 10.0 + 5.0
    idx = np.clip(np.round((t - first_center_ms) / hop_ms).astype(int), 0, len(scores) - 1)
    return scores[idx]


# ── 백엔드 ──────────────────────────────────────────────────────────────────

def run_rnnoise(lib_path: str, x48: np.ndarray):
    lib = ctypes.CDLL(lib_path)
    lib.rnnoise_create.restype = ctypes.c_void_p
    lib.rnnoise_create.argtypes = [ctypes.c_void_p]
    lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    fp = ctypes.POINTER(ctypes.c_float)
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, fp, fp]
    st = lib.rnnoise_create(None)
    n = len(x48) // FRAME
    vad = np.empty(n, np.float32)
    y = np.empty(n * FRAME, np.float32)
    buf_in, buf_out = np.empty(FRAME, np.float32), np.empty(FRAME, np.float32)
    pi, po = buf_in.ctypes.data_as(fp), buf_out.ctypes.data_as(fp)
    for i in range(n):
        buf_in[:] = x48[i * FRAME : (i + 1) * FRAME]
        vad[i] = lib.rnnoise_process_frame(st, po, pi)
        y[i * FRAME : (i + 1) * FRAME] = buf_out
    lib.rnnoise_destroy(st)
    return vad, vad > 0.5, y


def run_silero(x16: np.ndarray, n_ref: int):
    import torch
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    m = load_silero_vad()
    m.reset_states()
    x = torch.from_numpy(x16 / 32768.0)
    n = len(x) // 512
    p = np.empty(n, np.float32)
    with torch.no_grad():
        for k in range(n):
            p[k] = m(x[k * 512 : (k + 1) * 512], 16000).item()
    s = align(p, 16.0, 32.0, n_ref)
    return s, s > 0.5, None


def run_firered(x16: np.ndarray, n_ref: int):
    import torch
    sys.path.insert(0, str(ROOT / "third_party" / "FireRedVAD"))
    from fireredvad import FireRedStreamVad, FireRedStreamVadConfig
    torch.set_num_threads(1)
    v = FireRedStreamVad.from_pretrained(FIRERED_MODEL, FireRedStreamVadConfig(use_gpu=False, chunk_max_frame=10**8))  # 자르지 않고 한 번에(상태 유지)
    res, _ = v.detect_full(np.clip(x16, -32768, 32767).astype(np.int16))
    p = np.array([r.raw_prob for r in res], np.float32)
    s = align(p, 12.5, 10.0, n_ref)  # 25 ms 창, 10 ms 이동
    return s, s > 0.5, None


def run_webrtc(x16: np.ndarray, n_ref: int):
    import webrtcvad
    pcm = np.clip(np.round(x16), -32768, 32767).astype("<i2")
    n = len(pcm) // 160
    frames = [pcm[k * 160 : (k + 1) * 160].tobytes() for k in range(n)]
    dec = np.zeros((4, n), bool)
    for mode in range(4):
        v = webrtcvad.Vad(mode)
        dec[mode] = [v.is_speech(f, 16000) for f in frames]
    score = align(dec.sum(0).astype(np.float32), 5.0, 10.0, n_ref)
    hard = align(dec[3].astype(np.float32), 5.0, 10.0, n_ref) > 0.5
    return score, hard, None


# ── 지표 ────────────────────────────────────────────────────────────────────

def roc(score, label):
    order = np.argsort(-score, kind="mergesort")
    s, l = score[order], label[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(l)[distinct]; fp = np.cumsum(~l)[distinct]
    tpr = np.r_[0, tp / l.sum()]; fpr = np.r_[0, fp / (~l).sum()]
    return fpr, tpr


def auc(score, label):
    fpr, tpr = roc(score, label)
    return float(np.trapezoid(tpr, fpr))


def tpr_at(score, label, target=0.05):
    fpr, tpr = roc(score, label)
    return float(np.interp(target, fpr, tpr))


def sisdr(ref, est):
    # RNNoise 출력의 지연을 0~3 프레임에서 찾아 가장 좋은 값을 쓴다.
    best = -np.inf
    for d in range(0, 4 * FRAME, FRAME // 4):
        e = est[d:]; r = ref[: len(e)]
        t = np.dot(e, r) / (np.dot(r, r) + 1e-9) * r
        best = max(best, 10 * np.log10(np.sum(t**2) / (np.sum((e - t) ** 2) + 1e-9)))
    return float(best)


def job(args):
    name, backend, snr, x48, clean, labels, has_fg = args
    n_ref = len(x48) // FRAME
    kind, _, path = backend.partition(":")
    if kind == "rnnoise":
        score, hard, y = run_rnnoise(path, x48)
    else:
        x16 = resample_poly(x48, 1, 3).astype(np.float32)
        score, hard, y = {"silero": run_silero, "firered": run_firered, "webrtc": run_webrtc}[kind](x16, n_ref)
    score, hard = score[:n_ref], hard[:n_ref]
    lab, fgm = labels[:n_ref], has_fg[:n_ref]
    return {
        "model": name, "backend": backend, "snr": snr,
        "auc": auc(score, lab),
        "tpr@fpr5": tpr_at(score, lab),
        "recall@0.5": float(hard[lab].mean()),
        "fa@0.5": float(hard[~lab].mean()),
        "auc_fg": auc(score[fgm], lab[fgm]),
        "sisdr_in": sisdr(clean, x48),
        "sisdr_out": sisdr(clean, y) if y is not None else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speech", required=True)
    p.add_argument("--noise", required=True)
    p.add_argument("--model", action="append", required=True, help="이름=백엔드[:경로]")
    p.add_argument("--snrs", default="0,5,10,20")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    models = [m.split("=", 1) for m in a.model]
    snrs = [float(s) for s in a.snrs.split(",")]
    parts = build_mixtures(a)
    clean_all = np.concatenate(parts["clean"])
    labels = np.concatenate(parts["label"]); has_fg = np.concatenate(parts["has_fg"])
    n_utt = len(parts["clean"]); minutes = len(clean_all) / SR / 60
    print(f"{n_utt} utterances ({sum(bool(h[0]) for h in parts["has_fg"])} with foreground noise), "
          f"{minutes:.1f} min, speech frames {labels.mean():.2f}", flush=True)

    jobs = []
    for snr in snrs:
        x, g = mix(parts, snr)
        for name, backend in models:
            jobs.append((name, backend, snr, x, clean_all * g, labels, has_fg))
    with ProcessPoolExecutor(min(len(jobs), a.workers)) as ex:
        rows = list(ex.map(job, jobs))

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"n_utterances": n_utt, "minutes": round(minutes, 2), "speech_frame_ratio": float(labels.mean()),
            "seed": a.seed, "speech": a.speech, "noise": a.noise, "models": dict(models)}
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, ensure_ascii=False))
    keys = ["auc", "tpr@fpr5", "recall@0.5", "fa@0.5", "auc_fg", "sisdr_out"]
    lines = [f"# VAD 강건성 비교 ({n_utt} 발화, {minutes:.1f}분, seed {a.seed})", ""]
    for snr in snrs:
        r0 = next(r for r in rows if r["snr"] == snr)
        lines += [f"## SNR {snr:g} dB (입력 SI-SDR {r0['sisdr_in']:.2f} dB)", "",
                  "| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for r in rows:
            if r["snr"] == snr:
                lines.append(f"| {r['model']} | " + " | ".join(
                    "-" if r[k] is None else f"{r[k]:.3f}" for k in keys) + " |")
        lines.append("")
    out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
