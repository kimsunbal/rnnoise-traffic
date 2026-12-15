"""학습용 음성·소음을 dump_features 가 읽는 48 kHz 16-bit mono raw PCM(little endian)으로 만든다.

발표 자료(인공지능 종합 설계) 12·13장을 따른다. 변환은 발표 때처럼 ffmpeg 로 한다.

  speech: KsponSpeech_01 의 .pcm(16 kHz s16le headerless)을 이름순으로 이어 붙인 뒤 48 kHz 로 올린다.
            ffmpeg -ar 16000 -ac 1 -f s16le -i combined.pcm -ar 48000 -ac 1 -f s16le speech_48k.pcm
  noise : 도시 소리 데이터 교통소음 wav 에서 종류별 개수를 고정 시드로 뽑아 배경(bg)·전경(fg) 파일을 만든다.
          발표 때는 ffmpeg concat 으로 이었지만, 이 데이터는 샘플레이트(44.1/48/32/22.05 kHz)·채널·비트 수가
          파일마다 섞여 있어 concat 이 첫 파일 형식으로 나머지를 잘못 읽는다(검증 세트에서 길이가 3.73 h → 2.40 h).
          그래서 파일마다 따로 디코딩해 mono 로 섞고 48 kHz 로 리샘플한 뒤 잇는다.
            배경: 차량주행음 500, 이륜차주행음 500, 비행기 200, 기차 200
            전경: 차량경적 500, 이륜차경적 500, 차량사이렌 500

쓴 파일 목록은 출력 옆 <이름>.list 에 남긴다(어떤 파일로 학습했는지 재현용).

  python tools/prep_data.py speech <KsponSpeech_01 폴더> <out.pcm>
  python tools/prep_data.py noise  <TS_1.교통소음 폴더> <out_dir> [--seed 0] [--all]
      → out_dir/bg.pcm, fg.pcm, bg.list, fg.list
      --all 이면 종류마다 전부 쓴다(평가용 검증 세트를 만들 때).
"""
import argparse
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BACKGROUND = {"3.차량주행음": 500, "5.이륜차주행음": 500, "6.비행기": 200, "8.기차": 200}
FOREGROUND = {"1.차량경적": 500, "4.이륜차경적": 500, "2.차량사이렌": 500}
OUT_ARGS = ["-ar", "48000", "-ac", "1", "-f", "s16le", "-c:a", "pcm_s16le"]


def hours(p: Path) -> float:
    return p.stat().st_size / 2 / 48000 / 3600


def finish(tmp: Path, out: Path, files: list[Path]):
    tmp.rename(out)
    out.with_suffix(".list").write_text("".join(f"{f}\n" for f in files))


def cmd_speech(a):
    files = sorted(Path(a.src).rglob("*.pcm"))
    if not files:
        sys.exit(f"no .pcm under {a.src}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    print(f"speech: {len(files)} files from {a.src}", flush=True)
    ff = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "0",
                           "-ar", "16000", "-ac", "1", "-f", "s16le", "-i", "pipe:0", *OUT_ARGS, str(tmp)],
                          stdin=subprocess.PIPE)
    for i, f in enumerate(files, 1):
        ff.stdin.write(f.read_bytes())
        if i % 20000 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    finish(tmp, out, files)
    print(f"speech: wrote {out} ({hours(out):.2f} h)")


def load_wav(path: str) -> bytes:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 48000:
        g = np.gcd(48000, sr)
        x = resample_poly(x, 48000 // g, sr // g)
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


def pick(src: Path, table: dict[str, int], rng: random.Random, take_all: bool) -> list[Path]:
    chosen = []
    for cat, n in table.items():
        dirs = [d for d in src.rglob(cat) if d.is_dir()]
        if len(dirs) != 1:
            sys.exit(f"category folder {cat!r}: expected 1 under {src}, found {len(dirs)}")
        files = sorted(dirs[0].glob("*.wav"))
        k = len(files) if take_all else n
        if len(files) < k:
            sys.exit(f"{cat}: need {k} files, only {len(files)}")
        chosen += rng.sample(files, k)
        print(f"  {cat}: {k}/{len(files)}", flush=True)
    rng.shuffle(chosen)  # 종류가 덩어리로 몰리지 않게 섞는다
    return chosen


def cmd_noise(a):
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    for name, table in (("bg", BACKGROUND), ("fg", FOREGROUND)):
        print(f"{name}:", flush=True)
        files = pick(src, table, rng, a.all)
        dest, tmp = out / f"{name}.pcm", out / f"{name}.partial"
        with open(tmp, "wb") as fo, ProcessPoolExecutor(16) as ex:
            for b in ex.map(load_wav, map(str, files), chunksize=32):
                fo.write(b)
        finish(tmp, dest, files)
        print(f"{name}: wrote {dest} ({len(files)} files, {hours(dest):.2f} h)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speech"); s.add_argument("src"); s.add_argument("out")
    n = sub.add_parser("noise"); n.add_argument("src"); n.add_argument("out")
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--all", action="store_true")
    a = p.parse_args()
    {"speech": cmd_speech, "noise": cmd_noise}[a.cmd](a)


if __name__ == "__main__":
    main()
