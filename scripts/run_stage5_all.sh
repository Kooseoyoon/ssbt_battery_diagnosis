#!/usr/bin/env bash
# Stage 5 본 실행: 방법 5 × 팩 크기 4 × 반복 20 = 400실행 (결정 40·44)
# 반복 번호 순으로 돌린다 → 중간에 멈춰도 앞 반복들은 모든 방법·팩 크기가 갖춰져 있다.
# 이미 끝난 실행(npz)은 건너뛰므로 끊기면 같은 명령으로 다시 시작하면 된다.
#
#   bash scripts/run_stage5_all.sh dff     # DFF만 (A^(s) 병렬, 코어 많이 씀)
#   bash scripts/run_stage5_all.sh others  # Uniform·Uncertainty·Random·Round-robin
set -u
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain --untracked-files=no src configs)" ]; then
  echo "src/ 또는 configs/에 커밋 안 된 변경이 있다. 커밋한 뒤 돌려야 메타데이터의 commit이 맞다." >&2
  exit 1
fi

GROUP=${1:?dff 또는 others}
REPS=${REPS:-$(seq 0 19)}
PACKS="4 8 12 16"
mkdir -p logs

for r in $REPS; do
  if [ "$GROUP" = dff ]; then
    python src/stage5_adaptive_diagnosis.py --method dff --pack-size $PACKS --reps "$r" \
      --warm-random-starts 2 --workers "${WORKERS:-16}" >> logs/stage5_dff.log 2>&1
  else
    python src/stage5_adaptive_diagnosis.py --method uniform uncertainty random roundrobin \
      --pack-size $PACKS --reps "$r" --warm-random-starts 2 >> logs/stage5_others.log 2>&1
  fi
  echo "$(date '+%m/%d %H:%M') 반복 $r 끝 ($GROUP)" >> logs/stage5_progress.log
done
