"""Run one decision, a bounded MNIST job, or an offline evaluation."""
import argparse
import json
import os
from urllib.request import Request, urlopen

from routing.policy import Policy, valid
from utils.actions import parse
from utils.examples import prompt, rows


def cloud(row):
    body = {
        "model": os.environ["CLOUD_MODEL"],
        "messages": [
            {
                "role": "system",
                "content": 'Choose one tool. Return only {"name":"...", "args":{...}} as JSON.',
            },
            {"role": "user", "content": prompt(row)},
        ],
    }
    url = os.environ["CLOUD_URL"]
    if not url.startswith("https://"):
        raise ValueError("CLOUD_URL must use HTTPS")
    req = Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["CLOUD_API_KEY"],
        },
    )
    with urlopen(req, timeout=90) as stream:
        choice = json.load(stream)["choices"][0]
    return (
        parse(choice["message"]["content"])
        if choice["finish_reason"] == "stop"
        else None
    )


def held_out():
    def key(row):
        return " ".join(row.get("input", row)["query"].casefold().split())

    seen = {
        key(x) for x in json.load(open("data/main/sft_train.json", encoding="utf8"))
    }
    for name in ("ppo", "rm", "router"):
        seen.update(key(x) for x in rows(f"data/main/{name}_train.jsonl"))
    all_rows = rows("data/main/frozen_eval.jsonl")
    test = [r for r in all_rows if key(r) not in seen]
    print(
        json.dumps(
            dict(
                total=len(all_rows),
                excluded=len(all_rows) - len(test),
                eligible=len(test),
            )
        )
    )
    return test


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query")
    group.add_argument("--evaluate", action="store_true")
    parser.add_argument("--model", default="runs/policy")
    parser.add_argument("--reward", default="runs/router")
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument(
        "--execute", action="store_true", help="Run MNIST tools for up to 12 steps"
    )
    parser.add_argument("--steps", nargs="*", default=[])
    parser.add_argument("--network", nargs=3, type=float, metavar=("UP", "DOWN", "RTT"))
    parser.add_argument(
        "--calibration", help="JSON array of scores on separate development data"
    )
    args = parser.parse_args()
    if args.execute and (args.evaluate or args.steps):
        parser.error("Execution needs a fresh query")
    if args.network and not args.calibration:
        parser.error("Supply --calibration for dynamic routing")
    policy = Policy(
        args.threshold, json.load(open(args.calibration)) if args.calibration else []
    )
    from routing.models import Planner, Scorer

    planner = Planner(args.model)
    scorer = Scorer(args.reward)

    def decide(row):
        local = planner(row)
        raw = scorer(prompt(row), local) if valid(local) else None
        accepted = policy.accept(local, raw, args.network)
        action = local if accepted else cloud(row) if args.cloud else None
        route = "edge" if accepted else "cloud" if args.cloud else "deferred"
        if not valid(action):
            action = None
        cutoff = policy.cutoff(args.network)
        if args.network:
            policy.observe(
                raw if accepted else scorer(prompt(row), action) if action else None
            )
        return dict(
            route=route, score=raw, threshold=cutoff, action=action, proposal=local
        )

    if args.evaluate:
        data = held_out()[: args.limit]
        correct = accepted = exact = 0
        for row in data:
            result = decide(row)
            action = result["action"]
            accepted += result["route"] == "edge"
            correct += bool(
                action and action["name"] == row["reference_action"]["name"]
            )
            exact += action == row["reference_action"]
        print(
            json.dumps(
                dict(
                    evaluated=len(data),
                    edge=accepted,
                    tool_matches=correct,
                    exact_matches=exact,
                )
            )
        )
        return
    if args.execute:
        from routing.federated import Session

        session = Session()
    row = {"query": args.query, "completed_steps": args.steps}
    for _ in range(12 if args.execute else 1):
        result = decide(row)
        print(json.dumps(result))
        action = result["action"]
        if not args.execute or not action or action["name"] == "finish":
            break
        print(session.step(action["name"], action["args"]))
        row["completed_steps"].append(action["name"])


if __name__ == "__main__":
    main()
