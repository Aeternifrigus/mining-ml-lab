#!/bin/sh
# Tune the rule, then train three PPO seeds. Logs go to results/v2/.
cd "$(dirname "$0")/.."
python scripts/tune_rule.py > results/v2/tune.log 2>&1
for s in 0 1 2; do
  python scripts/train_ppo_v2.py --seed $s > results/v2/train_s$s.log 2>&1
done
echo finished > results/v2/DONE
