# Data collection execution amendment

The first tuning-data collection invocation stopped before any dataset or model checkpoint was written. `SnapshotPolicy` treated the initially empty snapshot list as false and therefore did not record the first window. The worker failed when it attempted to stack the empty snapshot collection. No validation or final seeds were opened.

The collector now tests whether collection was requested, rather than whether the list already contains rows. It will restart the same tuning seed range from the beginning. During the pre-restart code review, the training manifest episode count was also changed to be captured before releasing the in-memory tuning dataset. The training method, data splits, features, model, hyperparameters, forecast gate, integrations, and success criteria are unchanged. The failed invocation and this repair will be included in the report.
