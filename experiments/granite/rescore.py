"""Replace the two local response streams and rescore all three with the same models."""
import argparse
import gc
import json
from pathlib import Path

from routing.models import Scorer
from utils.actions import parse
from utils.examples import rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--output", default="runs/replay.jsonl")
    parser.add_argument("--dev", default="runs/agent_micro_trial/evaluations.jsonl")
    a = parser.parse_args()
    dev = {
        r["source_index"]: r["prompt"] for r in rows("data/granite/agent_trial_dev.jsonl")
    }
    outputs = [
        r for r in rows(a.dev) if r["split"] == "development" and r["update"] == 0
    ]
    if len(outputs) != len(dev) or {r["source_index"] for r in outputs} != dev.keys():
        raise ValueError("Incomplete baseline development set")
    calibration_path = Path(a.output).with_suffix(".calibration.json")
    if Path(a.output).exists() or calibration_path.exists():
        raise FileExistsError("Choose a fresh output path")
    samples = rows("data/granite/local_collection_inputs.jsonl")
    prompts = {s["sample_id"]: s["prompt"] for s in samples}
    records = [x for x in rows("data/granite/replay.jsonl") if x["model"] == "cloud"]
    for label in ("baseline", "adapted"):
        data = rows(f"runs/local_collection/{label}/responses.jsonl")
        if (
            len(data) != len(prompts)
            or {r["sample_id"] for r in data} != prompts.keys()
        ):
            raise ValueError(label)
        for r in data:
            action = r["llm_response"] if r["status"] == "ok" else None
            records.append(dict(model=label, sample_id=r["sample_id"], action=action))
    for key, path in [("quality", a.quality), ("routing", a.router)]:
        model = Scorer(path)
        if key == "quality":
            calibration = []
            for row in outputs:
                action = parse(row["response"])
                if action:
                    calibration.append(model(dev[row["source_index"]], action))
            if not calibration:
                raise ValueError("No parseable baseline development outputs")
        for r in records:
            r[key] = (
                model(prompts[r["sample_id"]], r["action"]) if r["action"] else None
            )
        del model
        gc.collect()
    calibration_path.write_text(json.dumps(sorted(calibration)))
    with open(a.output, "x", encoding="utf8") as stream:
        for r in records:
            print(json.dumps(r), file=stream)


if __name__ == "__main__":
    main()
