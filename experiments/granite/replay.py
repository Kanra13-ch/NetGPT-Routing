"""Replay three routing policies on paired steps. No network access required."""
import argparse
import json
from pathlib import Path

from experiments.granite.verifier import expected, score
from routing.policy import Policy, valid
from utils.examples import rows


def evaluate(samples, table, label, method, trace, threshold, calibration):
    policy = Policy(threshold, calibration)
    offloads = eligible = passed = usable = 0
    for sample, network in zip(samples, trace):
        key = sample["sample_id"]
        local = table[key, label]
        cloud = method != "edge" and not policy.accept(
            local["action"], local["routing"], network if method == "dynamic" else None
        )
        selected = table[key, "cloud"] if cloud else local
        action = selected["action"]
        offloads += cloud
        usable += valid(action)
        policy.observe(selected["quality"] if valid(action) else None)
        constraints = expected(sample["query"], sample["completed_steps"])
        if constraints:
            eligible += 1
            passed += int(
                score({"constraints": constraints}, json.dumps(action))["joint"]
            )
    return dict(
        model=label,
        policy=method,
        rows=len(samples),
        cloud=offloads,
        valid=usable,
        eligible=eligible,
        joint=passed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="data/granite/replay.jsonl")
    parser.add_argument("--calibration", default="data/granite/dev_scores.json")
    parser.add_argument("--threshold", type=float, default=2.5)
    args = parser.parse_args()
    samples = rows("data/granite/local_collection_inputs.jsonl")
    records = rows(args.table)
    table = {(x["sample_id"], x["model"]): x for x in records}
    labels = ("baseline", "adapted")
    keys = {(s["sample_id"], k) for s in samples for k in (*labels, "cloud")}
    if (
        table.keys() != keys
        or len(records) != len(keys)
        or len(keys) != 3 * len(samples)
    ):
        raise ValueError("Missing or duplicate model/sample pair")
    calibration = json.loads(Path(args.calibration).read_text())
    for regime, trace in json.loads(Path("data/granite/networks.json").read_text()).items():
        if len(trace) != len(samples):
            raise ValueError("Network trace length mismatch")
        for label in labels:
            for method in ("edge", "fixed", "dynamic"):
                result = evaluate(
                    samples, table, label, method, trace, args.threshold, calibration
                )
                print(json.dumps(dict(network=regime, **result)))


if __name__ == "__main__":
    main()
