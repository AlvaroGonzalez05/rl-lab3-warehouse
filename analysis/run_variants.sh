#!/bin/bash
# usage: run_variants.sh JOBS_FILE [PARALLEL]
# each line of JOBS_FILE: ENV SEED TAG [extra train_reward.py args]. Steps: 150k env 1, 300k envs 2-3 unless --steps is given.
P=${2:-10}
mkdir -p results/reward_rl/logs
grep -v '^#' "$1" | grep -v '^$' | xargs -P "$P" -L 1 bash -c '
  E=$0; S=$1; T=$2; shift 2
  STEPS=$([ "$E" = 1 ] && echo 150000 || echo 300000)
  uv run python train_reward.py --env $E --cfg final --features d4 --seed $S --steps $STEPS --keep_best --tag $T "$@" \
    > results/reward_rl/logs/env${E}_final_d4_${T}_s${S}.log 2>&1
  tail -1 results/reward_rl/logs/env${E}_final_d4_${T}_s${S}.log'
