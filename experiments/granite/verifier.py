"""Deterministic checks for step-level planning, not end-to-end FL execution."""
import math
import re

from utils.actions import AGG, REQUIRED, TRAIN, parse


def number(x):
    if isinstance(x, bool):
        return None
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def node_number(args, expected=None):
    x = args.get("node_count", args.get("nodes"))
    if isinstance(x, dict):
        x = x.get("count", x.get("node_count"))
    if isinstance(x, str) and x.lower().strip("<> ") in [
        "nodes",
        "initialized_nodes",
        "list_of_nodes",
    ]:
        return expected  # reference to nodes already initialized in the supplied state
    return number(x)


def expected(query, steps):
    # Only explicit number + participant nouns are eligible; discard ambiguity.
    noun = r"(?:nodes|clients|devices|hospitals|clinics|sensors|drones|banks|institutions|organizations|organisations|universities|schools|factories|vehicles|companies|clusters|communities|farms|cities|regions|stores|retailers|centers|centres|agencies|firms|laboratories|labs)\b"
    matches = list(
        re.finditer(
            r"\b(\d[\d,]*)\s+(?:(?:edge|mobile|research|regional|university|medical|financial|industrial|autonomous|participating|local|indigenous|international|rural|factory|farm|military)\s+){0,3}"
            + noun,
            query,
            re.I,
        )
    )
    counts = {int(m.group(1).replace(",", "")) for m in matches}
    if len(counts) != 1 or next(iter(counts)) <= 0:
        return None
    last = steps[-1] if steps else None
    if last is None:
        stage = "initialize"
        allowed = ["initialize_nodes"]
    elif last == "initialize_nodes":
        stage = "topology"
        allowed = ["simulate_topology"]
    elif last == "simulate_topology" or last in AGG:
        stage = "train"
        allowed = TRAIN[:]
    elif last in TRAIN:
        stage = "aggregate"
        allowed = AGG[:]
    else:
        return None
    q = query.lower()
    tags = [
        x
        for x, yes in [
            ("secure", "secure aggregation" in q),
            ("prox", "fedprox" in q),
            ("krum", "krum" in q),
            ("median", "median aggregation" in q),
        ]
        if yes
    ]
    if len(tags) > 1:
        return None
    if stage == "train":
        if tags == ["secure"]:
            allowed = ["train_local_models_secure_agg"]
        elif tags == ["prox"]:
            allowed = ["train_local_models_fedprox"]
    if stage == "aggregate":
        if tags == ["secure"] or last == "train_local_models_secure_agg":
            allowed = ["aggregate_global_model_secure_agg"]
        elif tags == ["krum"]:
            allowed = ["aggregate_global_model_krum"]
        elif tags == ["median"]:
            allowed = ["aggregate_global_model_median"]
    n = next(iter(counts))
    # Existing records vary between client counts and total nodes. The actual
    # initializer reserves node 0 for the server. Do not penalize that +1 convention.
    allowed_counts = (
        [n]
        if all(m.group(0).lower().endswith("nodes") for m in matches)
        else [n, n + 1]
    )
    return {
        "stage": stage,
        "allowed_tools": allowed,
        "node_count": n,
        "allowed_counts": allowed_counts,
    }


def score(row, text):
    a = parse(text)
    if a is None:
        return dict(
            reward=0.0, joint=0.0, phase=0.0, count=0.0, arguments=0.0, parseable=0.0
        )
    args = a["args"]
    name = a["name"]
    phase = name in row["constraints"]["allowed_tools"]
    count = (
        node_number(args, row["constraints"]["node_count"])
        in row["constraints"]["allowed_counts"]
    )
    required = REQUIRED.get(name, [])
    argok = bool(required) and all(k in args for k in required)
    for key in ["model_class", "dataset_name", "dataset"]:
        if key in required:
            argok = argok and isinstance(args.get(key), str) and bool(args[key].strip())
    for key in ["epochs", "batch_size", "num_selected"]:
        if key in required:
            n = number(args.get(key))
            argok = argok and n is not None and n > 0 and n.is_integer()
    if "learning_rate" in required:
        n = number(args.get("learning_rate"))
        argok = argok and n is not None and 0 < n <= 1
    if "mu" in required:
        n = number(args.get("mu"))
        argok = argok and n is not None and n >= 0
    for key in ["bandwidth_limits", "latencies", "local_models", "topology", "weights"]:
        if key in required:
            argok = (
                argok
                and args.get(key) is not None
                and args.get(key) not in ["", [], {}]
            )
    if name == "aggregate_global_model_krum" and argok:
        argok = number(args["num_selected"]) <= row["constraints"]["node_count"]
    # A wrong next-action phase gets no partial credit for plausible parameters.
    reward = (0.5 + 0.25 * count + 0.25 * argok) if phase else 0.0
    return dict(
        reward=float(reward),
        joint=float(phase and count and argok),
        phase=float(phase),
        count=float(count),
        arguments=float(argok),
        parseable=1.0,
    )
