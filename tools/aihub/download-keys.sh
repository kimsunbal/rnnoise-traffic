#!/usr/bin/env bash
# AI Hub 파일을 키 하나씩 받아 목적지에 푼다. 키마다 <dest>/.done/<key> 표시를 남겨 재실행 시 건너뛴다.
#
#   tools/aihub/download-keys.sh <datasetkey> <dest_dir> <filekey> [<filekey> ...]
#
# aihubshell 은 요청한 키 전체를 download.tar 하나로 받은 뒤 풀고 .partN 조각을 합친다.
# 여러 키를 한 번에 넘기면 tar 하나가 수십~수백 GB 가 되어 중간에 끊기면 처음부터라, 키 단위로 나눠 호출한다.
# 필요: 저장소 루트 .env 의 AIHUB_API_KEY (aihub.or.kr 마이페이지에서 발급, 내국인 계정만)
# 병렬: 목적지 폴더가 다르면 동시에 실행해도 안전하다(폴더별 .lock). 예) run-aihub-568.sh 2 와 run-aihub-537.sh 1 을 동시에.
set -uo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
set -a; [ -f "$ROOT/.env" ] && . "$ROOT/.env"; set +a
if [ -z "${AIHUB_API_KEY:-}" ]; then echo "AIHUB_API_KEY is not set in $ROOT/.env" >&2; exit 1; fi
DATASET="$1"; DEST="$2"; shift 2
mkdir -p "$DEST/.done"; cd "$DEST"
# 같은 목적지 폴더에서는 한 번에 하나만 받는다(aihubshell 이 cwd 의 download.tar 를 공유하므로).
# 다른 폴더(568 vs 537)는 병렬로 받아도 되고, 서버가 연결당 속도를 제한해서 실제로 합산 속도가 오른다.
exec 9>".lock"
if ! flock -n 9; then echo "$(date -Is) waiting for lock on $DEST (another downloader is active)"; flock 9; fi
FAIL=0
for KEY in "$@"; do
  if [ -f ".done/$KEY" ]; then echo "skip $KEY (done)"; continue; fi
  echo "== $(date -Is) dataset $DATASET key $KEY -> $PWD"
  # 이전 시도의 download.tar 가 남아 있으면 aihubshell 이 백업 이름으로 옮기므로 먼저 지운다 (curl -C - 는 tar 단위 이어받기라 키가 다르면 의미 없음).
  [ -f download.tar ] && [ ! -f ".inflight-$KEY" ] && rm -f download.tar
  touch ".inflight-$KEY"
  bash "$ROOT/tools/aihub/aihubshell" -mode d -datasetkey "$DATASET" -filekey "$KEY" -aihubapikey "$AIHUB_API_KEY"
  # aihubshell 의 종료 코드는 믿을 수 없다(실패해도 0). 성공 판정: 이 키 시작 이후 새 zip 이 생겼고, 조각(.partN)과 download.tar 가 남지 않았을 때.
  NEW_ZIP=$(find . -newer ".inflight-$KEY" -name '*.zip' -not -path './.done/*' | head -1)
  if [ -n "$NEW_ZIP" ] && [ ! -f download.tar ] && [ -z "$(find . -name '*.part[0-9]*' | head -1)" ]; then
    echo "   got: $NEW_ZIP ($(du -h "$NEW_ZIP" | cut -f1))"
    rm -f ".inflight-$KEY"; date -Is > ".done/$KEY"; echo "== done $KEY"
  else
    echo "== FAILED $KEY" >&2; FAIL=1
  fi
done
rm -f download_*.tar 2>/dev/null
echo "== $(date -Is) finished dataset $DATASET fail=$FAIL"; du -sh "$DEST"
exit $FAIL
