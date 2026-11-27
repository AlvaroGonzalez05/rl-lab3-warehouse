#!/bin/bash
# usage: sweep.sh ENV STEPS "cfg1 cfg2 ..." "seed1 seed2"
E=$1; S=$2; CFGS=$3; SEEDS=$4
for c in $CFGS; do for s in $SEEDS; do echo "$c $s"; done; done | \
  xargs -P 2 -L 1 bash -c 'uv run python train_reward.py --env '$E' --cfg $0 --seed $1 --steps '$S' > results/reward_rl/logs/env'$E'_$0_s$1.log 2>&1; tail -1 results/reward_rl/logs/env'$E'_$0_s$1.log'
