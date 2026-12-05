"""Run the frozen Phase 6 replication or the separate eight-shovel gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from statistics import mean
import subprocess

import numpy as np

import dispatch_rl_fair_test as fair
from dispatch_rom_confirm import bootstrap
from dispatch_rom_routing_v2 import AccountingSim, ROOT, differences, episode
from evaluate_dispatch_v3_validation import atomic_json, selected_parameters
from minerl.dispatch_v3 import DispatchV3World, IdlePolicy


OUT = ROOT / "results" / "dispatch_phase6"
CONDITIONS = (False, True)
GRID = [(), *product((10, 30), (5, 15))]
FROZEN_COMMIT = "5612517"
GIT_FILES = ("docs/experiments/PREREGISTRATION_PHASE6.md", "scripts/dispatch_phase6.py", "scripts/report_dispatch_phase6.py")


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def git_blob(revision, file):
    return subprocess.check_output(["git", "show", f"{revision}:{file}"], cwd=ROOT)


def config():
    files = (*GIT_FILES, "scripts/dispatch_rl_fair_test.py", "scripts/dispatch_rom_routing_v2.py",
             "src/minerl/dispatch_v3.py", "src/minerl/dispatch_rom_control.py",
             "src/minerl/dispatch_rom_confirm.py", "src/minerl/dispatch_rom_routing_v2.py",
             "scripts/tune_dispatch_v3.py", "scripts/evaluate_dispatch_v3_validation.py",
             "scripts/dispatch_rom_rl_exploratory.py", "scripts/dispatch_rom_confirm.py")
    for path in GIT_FILES:
        if git_blob("HEAD", path) != (ROOT / path).read_bytes():
            raise ValueError(f"Freeze Phase 6 analysis before opening any splits: {path}")
    return dict(files={file: sha(ROOT / file) for file in files}, numpy=np.__version__,
                torch=fair.torch.__version__)


def verify_frozen():
    path = fair.OUT / "manifest.json"
    frozen = git_blob(FROZEN_COMMIT, str(path.relative_to(ROOT)))
    assert frozen == path.read_bytes()
    manifest = json.loads(frozen)
    for file, digest in manifest["config"]["files"].items():
        assert sha(ROOT / file) == digest, file
    for p in manifest["policies"]:
        chosen = p["sizes"]["6"]
        path = fair.OUT / chosen["path"]
        assert git_blob(FROZEN_COMMIT, str(path.relative_to(ROOT))) == path.read_bytes()
        assert sha(path) == chosen["sha256"]
    assert [p["sizes"]["6"]["fallback"] for p in manifest["policies"]] == [False, False, True]
    return manifest


def run_stage(pool, worker, name, tasks, fingerprint):
    path = OUT / (name + "_checkpoint.jsonl")
    rows = []
    if path.exists():
        with path.open() as stream:
            assert json.loads(stream.readline()) == fingerprint
            rows = [json.loads(line) for line in stream]
    with path.open("a", buffering=1) as stream:
        if stream.tell() == 0:
            stream.write(json.dumps(fingerprint) + "\n")
        for row in pool.map(worker, tasks[len(rows):]):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 40 == 0 or len(rows) == len(tasks):
                print(name, len(rows), "/", len(tasks), flush=True)
    return rows


def signature(config):
    return sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def a_episode(args):
    name, stress, mine, manifest = args
    if name == "idle":
        row = AccountingSim(DispatchV3World(mine, 6), stress).run(IdlePolicy())
        return dict(row, policy=name, stress=stress)
    if name == "weighted":
        row = episode((name, 6, stress, mine, (), manifest["config"]["params"]))
        return dict(row, policy=name)
    return fair.episode_final((name, 6, stress, mine, manifest))


def paired(rows, size, stress, candidate, reference, threshold):
    pairs = differences(rows, size, stress, candidate, reference)
    ref = np.asarray([p["reference"] for p in pairs])
    delta = np.asarray([p["delta"] for p in pairs])
    ratio = bootstrap(delta / abs(ref)) if np.all(ref != 0) else None
    checks = {"nonzero_reference": ratio is not None}
    for key in ("mean", "median"):
        checks[key + "_over_threshold"] = ratio is not None and ratio[key] > threshold
        checks[key + "_lower_above_zero"] = ratio is not None and ratio[key + "_ci"][0] > 0
    return dict(stress=stress, candidate=candidate, reference=reference, relative=ratio,
                currency=bootstrap(delta), checks=checks, passed=all(checks.values()),
                loss_share=float(np.mean(delta < 0)),
                zero_reference=[p["seed"] for p in pairs if p["reference"] == 0],
                worst=sorted(pairs, key=lambda p: (p["delta"], p["seed"]))[:5])


def latency_ms(rows):
    calls = sum(r.get("routing_calls", 0) for r in rows)
    return sum(r.get("routing_ns", 0) for r in rows) / calls / 1e6 if calls else None


def strata(rows, stress):
    rule = [r for r in rows if r["policy"] == "rule" and r["stress"] == stress]
    rule.sort(key=lambda r: (r["mean_shovel_queue"], r["seed"]))
    entries = []
    for difficulty, subset in zip(("Low", "Middle", "High"), (rule[:67], rule[67:134], rule[134:])):
        ids = {r["seed"] for r in subset}
        selected = [r for r in rows if r["seed"] in ids]
        for name in ("ppo0", "ppo1", "ppo2", "planner", "weighted"):
            pairs = differences(selected, 6, stress, name, "rule")
            ratios = [(p["delta"] / abs(p["reference"])) for p in pairs if p["reference"] != 0]
            complete = len(ratios) == len(pairs)
            entries.append(dict(stress=stress, difficulty=difficulty, policy=name, mines=len(pairs),
                                rule_queue_min=subset[0]["mean_shovel_queue"],
                                rule_queue_max=subset[-1]["mean_shovel_queue"],
                                relative_mean=mean(ratios) if complete else None,
                                relative_median=float(np.median(ratios)) if complete else None,
                                mean_currency=mean(p["delta"] for p in pairs),
                                loss_share=mean(p["delta"] < 0 for p in pairs)))
    return entries


def replicate(frozen):
    if (OUT / "replication.json").exists():
        raise RuntimeError("The one-time six-shovel final split is already complete")
    manifest = verify_frozen()
    inputs = dict(config=frozen, manifest=manifest, commit=FROZEN_COMMIT)
    atomic_json(OUT / "replication_inputs.json", inputs)
    tasks = [(name, stress, mine, manifest)
             for name, stress in product(("rule", "weighted", "planner", "idle", "ppo0", "ppo1"), CONDITIONS)
             for mine in (range(8600, 8800) if stress else range(8400, 8600))]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = run_stage(pool, a_episode, "replication", tasks, signature(inputs))
    rows += [dict(r, policy="ppo2", fallback=True) for r in rows if r["policy"] == "rule"]
    records = []
    for stress, seed in product(CONDITIONS, range(3)):
        def group(name):
            return [r for r in rows if r["stress"] == stress and r["policy"] == name]

        name = f"ppo{seed}"
        result = paired(rows, 6, stress, name, "rule", .02)
        ours, rule, planner = map(group, (name, "rule", "planner"))
        gain = mean(r["profit"] for r in planner) - mean(r["profit"] for r in rule)
        captured = result["currency"]["mean"] / gain if gain > 0 else None
        timing = latency_ms(ours) / latency_ms(planner)
        a_checks = dict(result["checks"], loss_share_under_40pct=result["loss_share"] < .4)
        b_checks = dict(positive_planner_gain=gain > 0,
                        captured_at_least_60pct=captured is not None and captured >= .60,
                        latency_under_10pct=timing < .10)
        records.append(dict(result, seed=seed, fallback=seed == 2, capture=captured, planner_gain=gain,
                            latency_ms=latency_ms(ours), planner_ms=latency_ms(planner),
                            latency_ratio=timing, a_checks=a_checks, b_checks=b_checks,
                            tier_a=all(a_checks.values()), tier_b=all(b_checks.values())))
    winners = {tier: [seed for seed in (0, 1)
                      if all(row[tier] for row in records if row["seed"] == seed)]
               for tier in ("tier_a", "tier_b")}
    atomic_json(OUT / "replication.json", dict(rows=rows, records=records, passing=winners,
                success={tier: len(seeds) == 2 for tier, seeds in winners.items()},
                strata=[row for stress in CONDITIONS for row in strata(rows, stress)]))


def b_episode(args):
    name, stress, mine, setting, params = args
    actual = "rule" if name == "forecast" else name
    row = episode((actual, 8, stress, mine, setting, params))
    return dict(row, policy=name)


def gate(frozen):
    if (OUT / "gate.json").exists():
        raise RuntimeError("The eight-shovel validation gate is already complete")
    params = {"8": selected_parameters(8, "weighted")[0]}
    inputs = dict(config=frozen, params=params)
    atomic_json(OUT / "gate_inputs.json", inputs)
    with ProcessPoolExecutor(max_workers=8) as pool:
        tasks = [("forecast" if setting else "weighted", stress, mine, setting, params)
                 for setting, stress, mine in product(GRID, CONDITIONS, range(8800, 8806))]
        tuning = run_stage(pool, b_episode, "gate_tuning", tasks, signature(inputs))
        scores = [mean(r["profit"] for r in tuning if tuple(r["setting"]) == setting)
                  for setting in GRID]
        setting = GRID[max(range(1, len(GRID)), key=scores.__getitem__)]
        winner = "forecast" if scores[GRID.index(setting)] > scores[0] else "weighted"
        selected = dict(forecast=list(setting), best=winner, scores=scores)
        atomic_json(OUT / "gate_selected.json", selected)
        tasks = [(name, stress, mine, options, params)
                 for (name, options), stress in product((("weighted", ()), ("forecast", setting),
                                                        ("planner", (30,))), CONDITIONS)
                 for mine in (range(9000, 9100) if stress else range(8900, 9000))]
        rows = run_stage(pool, b_episode, "gate_validation", tasks, signature(dict(inputs, selected=selected)))
    comparisons = [paired(rows, 8, stress, name, reference, .03)
                   for stress, name, reference in product(CONDITIONS, ("forecast", "planner"),
                                                          dict.fromkeys(("weighted", winner)))]
    passed = [name for name in ("forecast", "planner") if all(
        r["passed"] for r in comparisons if r["candidate"] == name and r["reference"] == winner)]
    atomic_json(OUT / "gate.json", dict(rows=rows, selected=selected, comparisons=comparisons,
                                        passing=passed, success=bool(passed)))
    print("Eight-shovel gate passing candidates", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replicate", "gate"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = config()
    (replicate if args.stage == "replicate" else gate)(frozen)
