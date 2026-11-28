"""Resume the frozen validation stage after JSON scalar serialization repair."""
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess

import numpy as np

import learned_congestion_forecaster as study


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    out = study.OUT
    config = json.loads((out / "config.json").read_text())
    manifest = json.loads((out / "training_manifest.json").read_text())
    params, settings = study.frozen_inputs()
    expected = dict(sizes=list(study.SIZES), conditions=list(study.CONDITIONS),
                    tuning=[study.TUNE_SEEDS.start, study.TUNE_SEEDS.stop - 1],
                    validation=[study.VALIDATION_SEEDS.start, study.VALIDATION_SEEDS.stop - 1],
                    final=[study.FINAL_SEEDS.start, study.FINAL_SEEDS.stop - 1], params=params,
                    settings=settings, torch=study.torch.__version__, numpy=study.np.__version__,
                    files=study.config_hashes())
    stored_files = config.get("files", {})
    expected_files = expected["files"]
    prior_runner = subprocess.run(
        ["git", "show", "b71a999:scripts/learned_congestion_forecaster.py"],
        check=True, capture_output=True,
    ).stdout
    prior_runner_hash = study.sha256(prior_runner).hexdigest()
    files_match = {
        key: value for key, value in stored_files.items()
        if key != "scripts/learned_congestion_forecaster.py"
    } == {
        key: value for key, value in expected_files.items()
        if key != "scripts/learned_congestion_forecaster.py"
    }
    runner_match = stored_files.get("scripts/learned_congestion_forecaster.py") == prior_runner_hash
    current_config = {key: value for key, value in config.items() if key != "files"}
    expected_config = {key: value for key, value in expected.items() if key != "files"}
    if (current_config != expected_config or not files_match or not runner_match
            or manifest["config"] != config):
        raise ValueError("Frozen training configuration mismatch")
    for model in manifest["models"]:
        path = out / model["path"]
        if study.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
            raise ValueError(f"Frozen forecaster hash mismatch for {path.name}")
    with ProcessPoolExecutor(max_workers=8) as pool:
        validation = study.run_collection(pool, study.VALIDATION_SEEDS, params, settings)
    gate = jsonable(study.accuracy_gate(validation))
    study.atomic_json(out / "forecast_gate.json", gate)
    print("Forecast accuracy gate", gate["passed"], gate["pooled"], flush=True)
    if not gate["passed"]:
        return
    validation_profits = [dict(size=r["size"], stress=r["stress"], seed=r["seed"], profit=r["profit"])
                          for r in validation]
    selection = study.policy_validation(validation_profits, params, settings)
    study.atomic_json(out / "selection.json", dict(config=config, selection=jsonable(selection)))


if __name__ == "__main__":
    main()
