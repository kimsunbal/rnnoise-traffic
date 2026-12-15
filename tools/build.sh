#!/usr/bin/env bash
# rnnoise 를 autotools 없이 gcc 로 직접 빌드한다(서버에 autoreconf 가 없다).
# 소스 목록은 third_party/rnnoise/Makefile.am 의 RNNOISE_SOURCES·dump_features_SOURCES 를 그대로 옮겼다.
#
#   tools/build.sh                     # upstream 기본 가중치로 빌드 → build/default/
#   tools/build.sh <name> <model_c>    # dump_rnnoise_weights.py 가 만든 rnnoise_data.c/.h 폴더로 빌드 → build/<name>/
#
# 결과: build/<name>/librnnoise.so.0.4.1 (upstream 과 같은 이름이라 기존 파일과 바꿔 끼울 수 있다), build/<name>/dump_features
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
SRC="$ROOT/third_party/rnnoise"
NAME="${1:-default}"; MODEL_C="${2:-}"
OUT="$ROOT/build/$NAME"; mkdir -p "$OUT"

[ -f "$SRC/src/rnnoise_data.c" ] || (cd "$SRC" && sh download_model.sh > /dev/null)

DATA_C="$SRC/src/rnnoise_data.c"; DATA_INC="$SRC/src"
if [ -n "$MODEL_C" ]; then
  DATA_C="$MODEL_C/rnnoise_data.c"; DATA_INC="$MODEL_C"
fi

CFLAGS=(-O3 -fPIC -DRNNOISE_BUILD -DDISABLE_DEBUG_FLOAT -I"$DATA_INC" -I"$SRC/include" -I"$SRC/src" -I"$SRC")
COMMON=(denoise.c pitch.c kiss_fft.c celt_lpc.c parse_lpcnet_weights.c rnnoise_tables.c)
LIB=("${COMMON[@]}" rnn.c nnet.c nnet_default.c)

objs=()
for f in "${LIB[@]}"; do
  gcc "${CFLAGS[@]}" -c "$SRC/src/$f" -o "$OUT/${f%.c}.o"; objs+=("$OUT/${f%.c}.o")
done
gcc "${CFLAGS[@]}" -c "$DATA_C" -o "$OUT/rnnoise_data.o"; objs+=("$OUT/rnnoise_data.o")
gcc -shared -Wl,-soname,librnnoise.so.0 -o "$OUT/librnnoise.so.0.4.1" "${objs[@]}" -lm

# dump_features 는 학습용 특징 추출기라 TRAINING 매크로로 따로 컴파일한다(denoise.c 가 학습 경로를 켠다).
src=(dump_features.c "${COMMON[@]}")
gcc "${CFLAGS[@]}" -DTRAINING=1 -o "$OUT/dump_features" "${src[@]/#/$SRC/src/}" -lm

echo "built $OUT: $(ls "$OUT" | grep -v '\.o$' | tr '\n' ' ')"
