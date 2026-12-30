"""Tool signatures and JSON parsing shared by both planners."""
import json
import re

TRAIN = [
    "train_local_models",
    "train_local_models_fedprox",
    "train_local_models_secure_agg",
]
AGG = [
    "aggregate_global_model",
    "aggregate_global_model_krum",
    "aggregate_global_model_median",
    "aggregate_global_model_secure_agg",
]
REQUIRED = {
    "initialize_nodes": ["node_count", "model_class", "dataset_name"],
    "simulate_topology": ["node_count", "bandwidth_limits", "latencies"],
    **{x: ["nodes", "dataset", "epochs", "batch_size", "learning_rate"] for x in TRAIN},
    **{x: ["local_models", "nodes", "dataset", "topology"] for x in AGG},
}
REQUIRED["train_local_models_fedprox"] += ["global_model", "mu"]
REQUIRED["aggregate_global_model"] += ["weights"]
REQUIRED["aggregate_global_model_krum"] += ["num_selected"]


def parse(text):
    if not isinstance(text, str):
        return None
    try:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        obj = json.loads(text)
        if not isinstance(obj, dict):
            return None
        action = obj.get("output", obj.get("action", obj))
        if (
            isinstance(action, dict)
            and isinstance(action.get("name"), str)
            and isinstance(action.get("args"), dict)
        ):
            return {"name": action["name"], "args": action["args"]}
    except (ValueError, TypeError):
        pass
    return None
