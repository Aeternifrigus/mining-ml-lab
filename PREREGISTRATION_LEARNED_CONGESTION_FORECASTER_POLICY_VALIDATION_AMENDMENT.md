# Policy validation execution amendment

This amendment was written after the forecast accuracy validation data had been seen and before rerunning policy validation. It does not change hypotheses, thresholds, action spaces, training data, validation seeds, selected settings, or final seeds.

## Disclosed implementation defect

The first policy validation attempt failed before completing because `public_features` returns one feature vector for a single simulator state, while `predict` preserves the input rank. The policy adapters indexed the prediction with `[0]` as if it were always a batch, reducing the one-dimensional forecast vector to a scalar. The first routing decision then failed when it attempted to reshape the queue forecast. This run produced no completed policy comparison or selection, and no final seeds were opened.

## Fixed procedure

The adapters will flatten the prediction to its defined 160-output vector, without selecting a batch element. The output layout, model weights, forecaster inputs, forecast horizons, action spaces, planner and rule thresholds, validation seed range, and selection rule remain unchanged. The same 720 validation mines will be rerun for the four policy configurations. This is a validation implementation repair, not a change to the forecast accuracy gate or policy-selection criteria. Final evaluation remains locked until the repaired validation completes and the selected artifacts are committed.
