# Adaptive drilling final metric definition

This analysis clarification was made after some validation-only PPO scores were observed but before any final mine was opened. It does not change policy selection, the success threshold, the baselines, or the seed ranges.

For each paired bootstrap resample, calculate mean relative lift as `(mean(RL profit) - mean(reference profit)) / abs(mean(reference profit))`. Calculate median relative lift as `(median(RL profit) - median(reference profit)) / abs(median(reference profit))`. Report both paired absolute profit differences as well. If a resampled reference mean or median is within 1 currency unit of zero, mark that draw undefined and redraw it. The loss fraction is the proportion of paired final mines where RL profit is strictly below tuned-rule profit. Use 20000 valid paired resamples and seed 20261205, as already registered.
