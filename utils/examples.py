"""Shared serialization for preference training, rollouts and routing."""
import json
from pathlib import Path

from .constants import AVAILABLE_TOOLS_TEXT, FIXED_INSTRUCTION


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prompt(row):
    history = ", ".join(row.get("completed_steps", []))
    return (
        f"Instruction: {FIXED_INSTRUCTION}\nQuery: {row['query']}\n"
        f"Completed Steps: {history}\nAvailable Tools:\n{AVAILABLE_TOOLS_TEXT}\nOutput:"
    )


def response(value, router=False):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if not isinstance(value, dict):
        return json.dumps(value)
    if "raw_text" in value:
        return value["raw_text"]
    action = value.get("action", value.get("output", value))
    if isinstance(action, dict) and "name" in action and "args" in action:
        action = {"name": action["name"], "args": action["args"]}
    if router:
        return json.dumps({"action": action, "thought": ""}, ensure_ascii=False)
    return json.dumps(
        {"thought": value.get("thought", ""), "output": action}, ensure_ascii=False
    )


def tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id in (None, tok.eos_token_id):
        tok.add_special_tokens({"pad_token": "<|routing_pad|>"})
    return tok


def resize(model, tok):
    if len(tok) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tok))
    model.config.pad_token_id = tok.pad_token_id
    return model


def sft_rows(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if path.name == "sft_indices.json":
        full = sft_rows(path.parents[1] / "main" / "sft_train.json")
        return [full[i] for i in data]
    return data
