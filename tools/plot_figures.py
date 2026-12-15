"""모델 개발 보고서 그림을 평가 산출물에서 다시 그린다.

  snr      results/vad_compare.json → docs/figures/vad_snr.png
           SNR 별 AUC 와 오검출 5% 검출률, 5개 모델
  example  평가 집합의 발화 하나를 eval_vad.py 와 같은 방식으로 섞어 다섯 모델을 돌린다
           → docs/figures/vad_example.png (+ 같은 이름 .json: 고른 발화·소음·발화별 AUC)
           고르는 규칙은 고정이다: 평가 시드 0 표본 순서에서 전경 소음이 섞이고 발화 길이가
           4~8 s 인 첫 발화. 결과를 보고 고르지 않는다.

  python tools/plot_figures.py snr
  python tools/plot_figures.py example [--snr 5] [--recompute]   (모델 출력은 work/figcache 에 캐시)
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import eval_vad as ev  # noqa: E402


RESULTS = ROOT / "results" / "vad_compare.json"
OUT = ROOT / "docs" / "figures"
CACHE = ROOT / "work" / "figcache"
DPI = 300
CM = 1 / 2.54
WIDTH = 16 * CM  # 보고서 본문 폭 16 cm. bbox 를 자르지 않아 인쇄 크기가 그대로다

# 모델 → (색, 표식, 선). 색은 Okabe-Ito 중 흰 바탕 대비 3:1 이상인 색과 회색만 쓴다.
# 흑백 인쇄용으로 표식을 모두 다르게 하고, 이 보고서의 모델(파인튜닝)만 채운 표식·굵은 선이다.
STYLE = {
    "RNNoise 파인튜닝": ("#D55E00", "o", "-"),
    "RNNoise 사전학습": ("#0072B2", "s", "-"),
    "Silero VAD": ("#009E73", "^", "-"),
    "FireRedVAD": ("#CC79A7", "D", "-"),
    "WebRTC VAD": ("#666666", "v", "--"),
}
MAIN = "RNNoise 파인튜닝"
SHADE = "#E8E8E8"

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",  # 한글 글리프 포함(Pan-CJK)
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "savefig.dpi": DPI,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=DPI, metadata={"Software": None})
    # LaTeX 보고서용 벡터 PDF. 스펙트로그램은 rasterized 라 그 부분만 DPI 로 들어간다
    fig.savefig(p.with_suffix(".pdf"), dpi=DPI, metadata={"Creator": None, "Producer": None})
    plt.close(fig)
    print("wrote", p.relative_to(ROOT), "+ .pdf")


def panel_letter(fig, ax, letter, dx=-0.055, dy=0.0):
    """논문식 패널 문자. 축 왼쪽 위 바깥에 굵게."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, letter, fontsize=10, fontweight="bold", va="bottom", ha="left")


def line_kw(name, ms=4.2):
    c, mk, ls = STYLE[name]
    main = name == MAIN
    return dict(color=c, marker=mk, ls=ls, lw=1.6 if main else 1.0, ms=ms if main else ms - 0.4,
                mfc=c if main else "white", mec=c, mew=0.9, zorder=4 if main else 3, clip_on=False)


# ── 그림: SNR 별 성능 ───────────────────────────────────────────────────────

def fig_snr(_):
    rows = json.loads(RESULTS.read_text())["rows"]
    snrs = sorted({r["snr"] for r in rows})
    val = lambda name, key: [next(r[key] for r in rows if r["model"] == name and r["snr"] == s) for s in snrs]
    panels = [("auc", "프레임 ROC-AUC", (0.6, 1.0), np.arange(0.6, 1.01, 0.1)),
              ("tpr@fpr5", "검출률 (오검출률 5% 기준)", (0.0, 1.0), np.arange(0, 1.01, 0.2))]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 6.2 * CM))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.80, wspace=0.32)
    for ax, (key, ylabel, ylim, yt) in zip(axes, panels):
        for name in STYLE:
            ax.plot(snrs, val(name, key), label=name, **line_kw(name))
        ax.set_xticks(snrs)
        ax.set_xlim(-1, 21)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_ylabel(ylabel)
        ax.spines["left"].set_bounds(*ylim)
        ax.spines["bottom"].set_bounds(0, 20)
    for ax, letter in zip(axes, "ab"):
        panel_letter(fig, ax, letter, dx=-0.075, dy=0.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0), handlelength=2.4,
               columnspacing=1.3, handletextpad=0.5)
    save(fig, "vad_snr.png")


# ── 그림: 발화 하나 예시 ─────────────────────────────────────────────────────


def fig_example(a):
    cache = CACHE / f"vad_example_snr{a.snr:g}.npz"
    if a.recompute or not cache.exists():
        compute_example(a, cache)
    draw_example(np.load(cache, allow_pickle=True), a.snr)


def fg_source_at(noise_dir: Path, offset: int) -> str:
    """fg.pcm 의 표본 위치가 어느 원본 파일에서 왔는지(prep_data.py 가 목록 순서대로 이어 붙였다)."""
    pos = 0
    for line in (noise_dir / "fg.list").read_text().splitlines():
        info = sf.info(line)
        g = np.gcd(48000, info.samplerate)
        n = -(-info.frames * (48000 // g) // (info.samplerate // g))  # resample_poly 출력 길이
        if offset < pos + n:
            return line
        pos += n
    return "?"


def spec_db(x):
    f, t, z = stft(x, fs=ev.SR, nperseg=1024, noverlap=1024 - ev.FRAME, boundary=None, padded=False)
    return f, t, 20 * np.log10(np.abs(z) + 1e-6)


def compute_example(a, cache):
    meta = json.loads(RESULTS.read_text())["meta"]
    noise_dir = ROOT / meta["noise"]
    # eval_vad.build_mixtures 를 그대로 다시 돌려 평가 때와 같은 표본·소음 위치를 얻는다
    import random
    args = SimpleNamespace(speech=meta["speech"], noise=str(noise_dir), n=300, seed=meta["seed"])
    rng = random.Random(args.seed)
    utts = sorted(Path(args.speech).rglob("*.pcm"))
    utts = rng.sample(utts, min(args.n, len(utts)))
    parts = ev.build_mixtures(args)
    # build_mixtures 가 0.5 s 미만 발화를 빼므로 남은 순서와 원본 경로를 다시 맞춘다
    kept = [u for u in utts if len(np.fromfile(u, dtype="<i2")) * 3 // ev.FRAME * ev.FRAME >= ev.FRAME * 50]
    assert len(kept) == len(parts["clean"])

    pick = None
    for i, (lab, hf) in enumerate(zip(parts["label"], parts["has_fg"])):
        sp_sec = lab.sum() * 0.01
        if hf[0] and 4.0 <= sp_sec <= 8.0:
            pick = i
            break
    one = {k: [v[pick]] for k, v in parts.items()}
    x48, _ = ev.mix(one, a.snr)
    clean, lab = one["clean"][0], one["label"][0]
    n_ref = len(x48) // ev.FRAME

    # 소음 출처: build_mixtures 의 nrng 호출 순서를 그대로 따라가 이 발화의 fg 위치를 찾는다
    nrng = np.random.default_rng(args.seed)
    bg_len = len(np.memmap(noise_dir / "bg.pcm", dtype="<i2", mode="r"))
    fg_len = len(np.memmap(noise_dir / "fg.pcm", dtype="<i2", mode="r"))
    fg_off = None
    for i, (c, hf) in enumerate(zip(parts["clean"], parts["has_fg"])):
        nrng.integers(0, bg_len - len(c))
        if hf[0]:
            o = int(nrng.integers(0, fg_len - len(c)))
            if i == pick:
                fg_off = o
    fg_src = fg_source_at(noise_dir, fg_off)

    scores, outs = {}, {}
    x16 = resample_poly(x48, 1, 3).astype(np.float32)
    for name, backend in meta["models"].items():
        kind, _, path = backend.partition(":")
        if kind == "rnnoise":
            s, _, y = ev.run_rnnoise(str(ROOT / path), x48)
            outs[name] = y
        else:
            s, _, _ = {"silero": ev.run_silero, "firered": ev.run_firered, "webrtc": ev.run_webrtc}[kind](x16, n_ref)
            if kind == "webrtc":
                s = np.asarray(s) / 4  # 점수 = 발화로 본 모드 수(0~4). 그림에서는 0~1 로 맞춘다(AUC 는 그대로)
        scores[name] = np.asarray(s, np.float32)[:n_ref]

    side = {
        "rule": "평가 시드 0 표본 순서에서 전경 소음이 섞이고 발화(정답) 길이 4~8 s 인 첫 발화",
        "utterance": str(kept[pick]), "index": pick, "snr_db": a.snr,
        "speech_sec": round(float(lab.sum()) * 0.01, 2), "total_sec": round(len(clean) / ev.SR, 2),
        "fg_noise_file": fg_src, "fg_offset_samples": fg_off,
        "auc_this_utterance": {k: round(ev.auc(v, lab[: len(v)]), 3) for k, v in scores.items()},
    }
    # 발화 앞·뒤 비발화 구간(소음만 있는 구간)의 발화 확률 범위. 본문 서술의 근거
    on, off = int(np.argmax(lab)), int(len(lab) - np.argmax(lab[::-1]))
    side["noise_only_sec"] = {"before": [0, round(on * 0.01, 2)], "after": [round(off * 0.01, 2), round(n_ref * 0.01, 2)]}
    side["prob_noise_only"] = {
        k: {seg: {"mean": round(float(v[sl].mean()), 3), "max": round(float(v[sl].max()), 3)}
            for seg, sl in (("before", slice(0, on)), ("after", slice(off, n_ref)))}
        for k, v in scores.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vad_example.json").write_text(json.dumps(side, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(side, ensure_ascii=False, indent=2))

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x48=x48, lab=lab[:n_ref], pre=outs["RNNoise 사전학습"], ft=outs["RNNoise 파인튜닝"],
                        names=np.array(list(scores)), scores=np.stack([scores[k] for k in scores]),
                        noise_only=np.array([on, off]))
    print("cached", cache.relative_to(ROOT))


def draw_example(d, snr):
    x48, lab = d["x48"], d["lab"].astype(bool)
    scores = dict(zip(d["names"].tolist(), d["scores"]))
    on, off = d["noise_only"].tolist()
    n_ref = len(lab)
    T = n_ref * 0.01
    tt = np.arange(n_ref) * 0.01 + 0.005

    fig = plt.figure(figsize=(WIDTH, 16 * CM))
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 2.9], hspace=0.12,
                             left=0.085, right=0.915, top=0.965, bottom=0.065)
    sg = outer[0].subgridspec(3, 2, width_ratios=[1, 0.018], hspace=0.32, wspace=0.025)
    vg = outer[1].subgridspec(5, 2, width_ratios=[1, 0.018], hspace=0.62, wspace=0.025)

    # a-c 스펙트로그램: 같은 색 범위(입력 기준 상위 0.5% ~ 그 아래 75 dB)
    _, _, ref = spec_db(x48)
    vmax = np.percentile(ref, 99.5)
    vmin = vmax - 75
    specs = [("입력 신호", x48),
             ("RNNoise 사전학습 출력", d["pre"]),
             ("RNNoise 파인튜닝 출력", d["ft"])]
    sax = []
    for i, (label, sig) in enumerate(specs):
        ax = fig.add_subplot(sg[i, 0])
        f, t, db = spec_db(sig)
        k = f <= 8000
        im = ax.pcolormesh(t, f[k] / 1000, db[k], cmap="magma", vmin=vmin, vmax=vmax, shading="auto",
                           rasterized=True)
        ax.set_xlim(0, T)
        ax.set_yticks([0, 4, 8])
        ax.tick_params(axis="x", labelbottom=False, length=0)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_title(label, loc="left", fontsize=7.5, pad=2.5)
        sax.append(ax)
    sax[1].set_ylabel("주파수 (kHz)")
    cax = fig.add_subplot(sg[:, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("상대 크기 (dB)", fontsize=7.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7, width=0.5, length=2)
    # d 발화 확률: 회색 띠 = 정답 발화 구간. 에너지 기준 정답은 발화 안에서 프레임 단위로 끊기므로
    # 그림에서는 0.2 s 미만의 틈만 메워 구간으로 보인다(평가 수치는 원래 정답으로 계산했다)
    shade = lab.copy()
    gap, i0 = 20, None
    for k in range(len(lab)):
        if not lab[k] and i0 is None:
            i0 = k
        elif lab[k] and i0 is not None:
            if i0 > 0 and k - i0 < gap:
                shade[i0:k] = True
            i0 = None
    vax = []
    for i, name in enumerate(STYLE):
        ax = fig.add_subplot(vg[i, 0], sharex=sax[0])
        ax.fill_between(tt, 0, 1, where=shade, step="mid", color=SHADE, lw=0, zorder=1)
        c, _, ls = STYLE[name]
        ax.plot(tt, scores[name], color=c, lw=1.1 if name == MAIN else 0.8, ls="-", zorder=3)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 1])
        ax.spines["left"].set_bounds(0, 1)
        ax.margins(y=0.08)
        ax.set_ylim(-0.08, 1.12)
        ax.text(0.0, 1.06, name, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left",
                fontweight="bold" if name == MAIN else "normal")
        if i < 4:
            ax.tick_params(axis="x", labelbottom=False, length=0)
            ax.spines["bottom"].set_visible(False)
        vax.append(ax)
    vax[2].set_ylabel("발화 확률")
    vax[-1].set_xlabel("시간 (s)")
    vax[-1].spines["bottom"].set_bounds(0, T)
    fig.add_subplot(vg[:, 1]).axis("off")

    for ax, letter in zip(sax + [vax[0]], "abcd"):
        panel_letter(fig, ax, letter, dx=-0.075, dy=0.008)
    save(fig, "vad_example.png")



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("snr").set_defaults(fn=fig_snr)
    e = sub.add_parser("example")
    e.add_argument("--snr", type=float, default=5)
    e.add_argument("--recompute", action="store_true", help="모델을 다시 돌린다(기본: work/figcache 캐시가 있으면 그림만)")
    e.set_defaults(fn=fig_example)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
