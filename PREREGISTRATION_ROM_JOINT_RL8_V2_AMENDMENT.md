# Execution amendment for ROM joint RL8 V2

Before any V2 checkpoint was saved and before final seeds were opened, the first training invocation completed the frozen-rule validation batch and began seed 0 imitation, then stopped at validation update 0. The fallback shield passed a `PublicJointPolicy` wrapper to `BlendRule`, which expects a `ReportingState`. The error was in the new runner, not in the simulator or the preregistered method.

The runner is corrected to call the frozen `BlendRule` directly on the already constructed public state. The same training, validation and final ranges, training procedure, checkpoint selection, shield probability threshold, opponents and success gate remain fixed. The incomplete invocation produced no checkpoint and no PPO update. It will be restarted from the beginning with the same preregistered seeds. The failed invocation is disclosed in the final report.
