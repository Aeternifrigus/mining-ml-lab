# Route ETA endpoint clarification

This clarification is committed before the first simulation run. A route event label is the elapsed time until a truck from shovel `f` reaches the destination queue, plus the same fixed two-minute receiving allowance used by the deterministic planner projection. It is not dump completion time. This keeps the supervised target endpoint aligned with the planner ETA while retaining the realized route arrival as the event label. No seed range, feature, model, metric, gate, policy, or success threshold changes.
