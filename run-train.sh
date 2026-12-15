#!/usr/bin/env bash
# 데이터 준비 → 특징 추출 → 파인튜닝 → 양자화·빌드 → 평가를 한 번에 돈다.
# 설정은 발표 자료 15·16장 스크린샷의 실제 명령을 따른다.
#   train_rnnoise.py --initial-checkpoint models/rnnoise10Ga_12.pth --epochs 10 --batch-size 64 --lr 0.0005
#   시퀀스 200,000 개 (에폭당 3,125 업데이트), 덤프는 rnnoise_10.pth --quantize
#
# 단, 배치는 64 → 256 으로 키웠다(사용자 결정, 2026-12-15). 이 GPU 에서 10 에폭이 65분 → 29분.
#   업데이트 수가 1/4(31,250 → 7,810)이 되므로 학습률은 Adam 관례대로 √4 배(5e-4 → 1e-3, upstream 기본값),
#   스텝당 학습률 감쇠는 4배(5e-5 → 2e-4)로 올려 에폭 기준 감쇠 모양을 원래와 같게 맞췄다.
#   원래 설정으로 돌리려면 BATCH=64 LR=0.0005 LR_DECAY=0.00005.
#
# 단계마다 결과 파일이 있으면 건너뛰므로 끊겨도 다시 돌리면 이어서 한다.
# 학습 단계만은 중간 재개를 하지 않는다(학습률 스케줄이 처음부터 다시 돌아서). 끊기면 work/train 을 지우고 다시 돈다.
#
# 위치: 원천·중간 PCM 은 data/ (→ /mnt/data/rnnoise-traffic, HDD), 특징(157 GB)·학습 결과는 work/ (NVMe).
#
#   TMP="$(git rev-parse --show-toplevel)/tmp" && mkdir -p "$TMP"
#   nohup setsid ./run-train.sh >> "$TMP/run-train.out" 2>&1 < /dev/null &
set -Eeuo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
TMP="$ROOT/tmp"; mkdir -p "$TMP"
rm -f "$TMP/train.done" "$TMP/train.failed"
trap 'echo "$(date -Is) FAILED at line $LINENO"; touch "$TMP/train.failed"' ERR

AIHUB="${AIHUB_DATA_ROOT:-/mnt/data/aihub}"
DATA="$ROOT/data"; WORK="$ROOT/work"; mkdir -p "$DATA" "$WORK"
PY="$ROOT/.venv/bin/python"; RN="$ROOT/third_party/rnnoise"
COUNT="${COUNT:-200000}"; JOBS="${JOBS:-16}"
EPOCHS="${EPOCHS:-10}"; BATCH="${BATCH:-256}"; LR="${LR:-0.001}"; LR_DECAY="${LR_DECAY:-0.0002}"
INIT="${INIT:-$RN/models/rnnoise10Ga_12.pth}"
SEQ_BYTES=$((2000 * 98 * 4))
log() { echo "$(date -Is) $*"; }

# ── 0. 데이터 다운로드가 끝나길 기다린다(run-aihub-download.sh 가 남기는 압축 해제 표시) ──
wait_for() {  # $1 표시 파일
  local i=0
  until [ -f "$1" ]; do
    if [ $((i % 30)) = 0 ]; then log "waiting for $1"; fi
    i=$((i + 1)); sleep 60
    if [ "$i" -gt 720 ]; then log "gave up waiting for $1 (12 h)"; return 1; fi
  done
  log "ready: $1"
}
wait_for "$AIHUB/123-kspon/.extracted/KsponSpeech_01"
wait_for "$AIHUB/585-noise/.extracted/TS_1.교통소음"
wait_for "$AIHUB/585-noise/.extracted/VS_1.교통소음"

# 평가 음성(KsponSpeech_eval, 536 MB)은 학습에 안 쓴 발화라 따로 받는다.
EVAL_DIR=$(find "$AIHUB/123-kspon" -maxdepth 3 -type d -name KsponSpeech_eval | head -1)
if [ -z "$EVAL_DIR" ]; then
  log "download KsponSpeech_eval"
  "$ROOT/tools/aihub/download-keys.sh" 123 "$AIHUB/123-kspon" 50216
  Z=$(find "$AIHUB/123-kspon" -maxdepth 3 -name 'KsponSpeech_eval.zip' | head -1)
  unzip -q -o "$Z" -d "$(dirname "$Z")/KsponSpeech_eval" || [ $? -le 1 ]
  EVAL_DIR="$(dirname "$Z")/KsponSpeech_eval"
fi

# ── 1. 48 kHz PCM 만들기 ──
SPEECH_SRC=$(find "$AIHUB/123-kspon" -maxdepth 3 -type d -name KsponSpeech_01 | head -1)
TS_SRC=$(find "$AIHUB/585-noise" -maxdepth 5 -type d -name 'TS_1.교통소음' | head -1)
VS_SRC=$(find "$AIHUB/585-noise" -maxdepth 5 -type d -name 'VS_1.교통소음' | head -1)
[ -f "$DATA/speech_48k.pcm" ] || { log "prep speech from $SPEECH_SRC"; "$PY" -I tools/prep_data.py speech "$SPEECH_SRC" "$DATA/speech_48k.pcm"; }
[ -f "$DATA/noise-train/fg.pcm" ] || { log "prep train noise from $TS_SRC"; "$PY" -I tools/prep_data.py noise "$TS_SRC" "$DATA/noise-train"; }
[ -f "$DATA/noise-eval/fg.pcm" ] || { log "prep eval noise from $VS_SRC"; "$PY" -I tools/prep_data.py noise "$VS_SRC" "$DATA/noise-eval" --all; }

# ── 2. 특징 추출: dump_features 를 JOBS 개로 나눠 돌린다(시드가 pid 라 프로세스마다 다르다) ──
[ -x build/default/dump_features ] || tools/build.sh default > /dev/null
FEAT="$WORK/features.f32"
if [ ! -f "$FEAT" ]; then
  PER=$(( (COUNT + JOBS - 1) / JOBS ))
  log "dump_features: $JOBS x $PER sequences -> $FEAT"
  # 이전 실행이 띄운 dump_features 가 아직 돌고 있으면 끝날 때까지 기다린다(러너만 다시 띄운 경우).
  while pgrep -f "dump_features .*$FEAT.part" > /dev/null; do log "waiting for running dump_features"; sleep 300; done
  pids=()
  for i in $(seq 1 "$JOBS"); do
    part="$FEAT.part$i"
    if [ -f "$part" ] && [ "$(stat -c %s "$part")" = $((PER * SEQ_BYTES)) ]; then continue; fi
    build/default/dump_features "$DATA/speech_48k.pcm" "$DATA/noise-train/bg.pcm" "$DATA/noise-train/fg.pcm" \
      "$part" "$PER" > "$TMP/dump_features.$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  # 하나로 잇는다. 조각을 붙이는 대로 지워서 디스크를 두 배로 쓰지 않는다.
  mv "$FEAT.part1" "$FEAT.partial"
  for i in $(seq 2 "$JOBS"); do cat "$FEAT.part$i" >> "$FEAT.partial"; rm "$FEAT.part$i"; done
  mv "$FEAT.partial" "$FEAT"
  log "features: $(( $(stat -c %s "$FEAT") / SEQ_BYTES )) sequences"
fi

# ── 3. 파인튜닝 (GPU 선점 확인 후) ──
CKPT="$WORK/train/checkpoints/rnnoise_$EPOCHS.pth"
if [ ! -f "$CKPT" ]; then
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$busy" != 0 ]; then log "GPU busy ($busy processes) — not starting training"; false; fi
  rm -rf "$WORK/train"
  log "train: epochs $EPOCHS batch $BATCH lr $LR lr-decay $LR_DECAY init $(basename "$INIT")"
  (cd "$RN/torch/rnnoise" && "$PY" train_rnnoise.py "$FEAT" "$WORK/train" \
      --initial-checkpoint "$INIT" --epochs "$EPOCHS" --batch-size "$BATCH" --lr "$LR" --lr-decay "$LR_DECAY") \
    2>&1 | tr '\r' '\n' | awk '/training epoch|batch\/s/ { if (++n % 200 == 0 || /training epoch/) print; next } { print }'
fi

# ── 4. 양자화·빌드 ──
if [ ! -f build/repro/librnnoise.so.0.4.1 ]; then
  log "dump weights + build"
  (cd "$RN/torch/rnnoise" && "$PY" dump_rnnoise_weights.py --quantize "$CKPT" "$WORK/rnnoise_c")
  tools/build.sh repro "$WORK/rnnoise_c"
fi

# ── 5. 평가: 교통 소음 속 VAD 강건성 — 다른 VAD / RNNoise 사전학습(파인튜닝 시작점) / RNNoise 파인튜닝 ──
if [ ! -f build/up_Ga_12/librnnoise.so.0.4.1 ]; then
  (cd "$RN/torch/rnnoise" && "$PY" dump_rnnoise_weights.py --quantize "$INIT" "$WORK/rnnoise_c_init")
  tools/build.sh up_Ga_12 "$WORK/rnnoise_c_init"
fi
mkdir -p results
log "eval"
"$PY" -I tools/eval_vad.py --speech "$EVAL_DIR" --noise "$DATA/noise-eval" \
  --model "RNNoise 사전학습=rnnoise:build/up_Ga_12/librnnoise.so.0.4.1" \
  --model "RNNoise 파인튜닝=rnnoise:build/repro/librnnoise.so.0.4.1" \
  --model "Silero VAD=silero" \
  --model "FireRedVAD=firered" \
  --model "WebRTC VAD=webrtc" \
  --n 300 --out results/vad_compare.md

log "done"; touch "$TMP/train.done"
