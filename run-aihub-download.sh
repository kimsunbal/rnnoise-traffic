#!/usr/bin/env bash
# 발표 자료(인공지능 종합 설계, RNNoise 교통 소음 파인튜닝)에서 쓴 AI Hub 원본 데이터를 받아 푼다.
#
#   음성: 123 「한국어 음성」(KsponSpeech) 중 KsponSpeech_01 (14 GB zip, 약 200시간)
#         발표 자료의 "193:03:15, 22GB, 16kHz/16bit headerless PCM" 이 파트 하나 분량이다.
#   소음: 585 「도시 소리 데이터」 중 교통소음 (원천 TS_1 23 GB + VS_1 3 GB, 라벨 TL_1·VL_1)
#         자동차·이륜차 주행음, 항공기·기차 소음, 경적, 사이렌이 모두 교통소음 묶음에 들어 있다.
#
# 목적지: $AIHUB_DATA_ROOT (기본 /mnt/data/aihub) 아래 123-kspon, 585-noise.
# 두 목적지는 서로 다른 폴더라 병렬로 받는다(서버가 연결당 속도를 제한해서 합산 속도가 오른다).
# 키마다 <dest>/.done/<key>, 압축 해제마다 <dest>/.extracted/<이름> 을 남겨 재실행하면 이어서 한다.
# 필요: 저장소 루트 .env 의 AIHUB_API_KEY, 그리고 aihub.or.kr 에서 두 데이터셋 이용 신청 승인.
#
#   TMP="$(git rev-parse --show-toplevel)/tmp" && mkdir -p "$TMP"
#   nohup setsid ./run-aihub-download.sh >> "$TMP/run-aihub-download.out" 2>&1 < /dev/null &
#
# 하나만 받으려면 인자로 123 또는 585 를 준다. 로그·표시 이름에 그 번호가 붙는다(동시에 돌려도 섞이지 않게).
#   nohup setsid ./run-aihub-download.sh 123 >> "$TMP/run-aihub-download-123.out" 2>&1 < /dev/null &
set -uo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
TMP="$ROOT/tmp"; mkdir -p "$TMP"
DATA="${AIHUB_DATA_ROOT:-/mnt/data/aihub}"
ONLY="${1:-all}"
case "$ONLY" in all) MARK=aihub-download ;; 123|585) MARK="aihub-download-$ONLY" ;; *) echo "arg must be 123 or 585" >&2; exit 1 ;; esac
rm -f "$TMP/$MARK.done" "$TMP/$MARK.failed"

extract_all() {  # $1 = 목적지 폴더. 받은 zip 을 zip 이름 폴더에 푼다. zip 원본은 남긴다.
  local D="$1" Z STEM RC
  mkdir -p "$D/.extracted"
  find "$D" -maxdepth 6 -name '*.zip' -type f | while IFS= read -r Z; do
    STEM="$(basename "$Z" .zip)"
    [ -f "$D/.extracted/$STEM" ] && continue
    echo "$(date -Is) extract $Z"
    unzip -q -o "$Z" -d "$(dirname "$Z")/$STEM"; RC=$?
    # unzip 은 경고만 있어도 1 로 끝난다(절대경로 등). 1 까지는 성공으로 본다.
    if [ "$RC" -le 1 ]; then
      echo "$(date -Is) $(find "$(dirname "$Z")/$STEM" -type f | wc -l) files" > "$D/.extracted/$STEM"
      echo "$(date -Is) extracted $STEM"
    else
      echo "$(date -Is) extract FAILED $Z rc=$RC" >&2; return 1
    fi
  done
}

job() {  # $1 데이터셋 키, $2 목적지 폴더 이름, 나머지 = 파일 키
  local DS="$1" DEST="$DATA/$2"; shift 2
  "$ROOT/tools/aihub/download-keys.sh" "$DS" "$DEST" "$@" && extract_all "$DEST"
}

echo "start $(date -Is) [$ONLY] -> $DATA (free $(df -h --output=avail "$DATA" | tail -1))"
PIDS=()
[ "$ONLY" != 585 ] && { job 123 123-kspon 50211 & PIDS+=($!); }
[ "$ONLY" != 123 ] && { job 585 585-noise 55308 55314 55317 55311 & PIDS+=($!); }   # 라벨 → 검증 원천 → 학습 원천 순
FAIL=0
for P in "${PIDS[@]}"; do wait "$P" || FAIL=1; done
echo "end $(date -Is) fail=$FAIL"
if [ "$FAIL" = 0 ]; then touch "$TMP/$MARK.done"; else touch "$TMP/$MARK.failed"; fi
exit $FAIL
