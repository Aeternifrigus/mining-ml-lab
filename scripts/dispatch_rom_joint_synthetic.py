"""Run tuning and the preregistered joint ROM opportunity gate."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from statistics import mean

import numpy as np

from dispatch_rom_confirm import bootstrap
from dispatch_rom_routing_v2 import ROOT, differences, outcome
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.rom_joint_synthetic import RegimeSim, RegimeWorld, controller
from tune_dispatch_v3 import make_policy


OUT = ROOT / "results" / "rom_joint_synthetic"
CONDITIONS = (False, True)
GRID = {
    "weighted": [()],
    "rule": list(product((10, 20), (10, 25))),
    "joint": list(product((25, 45), (10, 25))),
}


def episode(task):
    name, severe, mine, setting, params = task
    policy = controller(make_policy("weighted", params), name, setting)
    row = outcome(RegimeSim(RegimeWorld(mine, severe)), policy, name, setting, severe)
    assert abs(row["rom_deposited"] - row["rom_terminal"] - row["reclaimed_tonnes"]) < 1e-5
    return row


def stage(pool, name, tasks, fingerprint):
    path = OUT / (name + "_checkpoint.jsonl")
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == fingerprint
            rows = [json.loads(line) for line in stream]
    with path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(episode, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0 or len(rows) == len(tasks):
                print(name, len(rows), "/", len(tasks), flush=True)
    return rows


def compare(rows, severe, reference):
    pairs = differences(rows, 6, severe, "joint", reference)
    ref = np.asarray([p["reference"] for p in pairs])
    delta = np.asarray([p["delta"] for p in pairs])
    relative = bootstrap(delta / abs(ref)) if np.all(ref != 0) else None
    checks = dict(nonzero_reference=relative is not None)
    if severe:
        for key in ("mean", "median"):
            checks[key + "_over_2pct"] = relative is not None and relative[key] > .02
            checks[key + "_lower_above_zero"] = relative is not None and relative[key + "_ci"][0] > 0
    else:
        checks["mean_at_least_minus_1pct"] = relative is not None and relative["mean"] >= -.01
    return dict(severe=severe, reference=reference, relative=relative, currency=bootstrap(delta),
                checks=checks, passed=all(checks.values()), loss_share=float(np.mean(delta < 0)),
                worst=sorted(pairs, key=lambda p: (p["delta"], p["seed"]))[:5],
                zero_reference=[p["seed"] for p in pairs if p["reference"] == 0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "gate.json").exists():
        raise RuntimeError("The fixed development gate already ran")
    params, _ = selected_parameters(6, "weighted")
    files = ("docs/experiments/PREREGISTRATION_ROM_JOINT_SYNTHETIC.md", "scripts/dispatch_rom_joint_synthetic.py",
             "src/minerl/rom_joint_synthetic.py", "src/minerl/dispatch_v3.py",
             "src/minerl/dispatch_rom_control.py", "src/minerl/dispatch_rom_confirm.py",
             "scripts/dispatch_rom_routing_v2.py", "scripts/dispatch_rom_confirm.py",
             "scripts/tune_dispatch_v3.py", "scripts/evaluate_dispatch_v3_validation.py")
    config = dict(weighted=params, numpy=np.__version__,
                  files={file: sha256((ROOT / file).read_bytes()).hexdigest() for file in files})
    atomic_json(OUT / "config.json", config)
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with ProcessPoolExecutor(max_workers=8) as pool:
        tuning = stage(pool, "tuning", [
            (name, severe, seed, setting, params)
            for name in GRID for setting in GRID[name]
            for severe, seed in product(CONDITIONS, range(9400, 9408))
        ], fingerprint)
        scores = {
            name: [mean(row["profit"] for row in tuning if row["policy"] == name
                        and tuple(row["setting"]) == setting) for setting in settings]
            for name, settings in GRID.items()
        }
        selected = {name: settings[max(range(len(settings)), key=scores[name].__getitem__)]
                    for name, settings in GRID.items()}
        selected["routing"] = selected["joint"]
        best = max(("weighted", "rule"), key=lambda name: max(scores[name]))
        atomic_json(OUT / "selected.json", dict(settings=selected, scores=scores, best=best))
        rows = stage(pool, "gate", [
            (name, severe, seed, setting, params)
            for (name, setting), severe in product(selected.items(), CONDITIONS)
            for seed in (range(9560, 9620) if severe else range(9500, 9560))
        ], fingerprint)
    comparisons = [compare(rows, severe, reference)
                   for severe, reference in product(CONDITIONS, ("routing", best))]
    passed = all(row["passed"] for row in comparisons)
    atomic_json(OUT / "gate.json", dict(comparisons=comparisons, passed=passed, rows=rows))
    print("Joint ROM opportunity gate", passed, flush=True)


if __name__ == "__main__":
    main()
