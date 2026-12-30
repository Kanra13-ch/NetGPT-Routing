"""Greedy decoding on the fixed Granite inputs. Retain every failed answer."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from utils.actions import parse
from utils.examples import rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", choices=["baseline", "adapted"], required=True)
    parser.add_argument("--output", default="runs/local_collection")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    path = Path(a.model).resolve()
    inputs = Path("data/granite/local_collection_inputs.jsonl")
    samples = rows(inputs)[: a.limit]
    out = Path(a.output) / a.label
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = dict(
        model=str(path),
        device=device,
        inputs=hashlib.sha256(inputs.read_bytes()).hexdigest(),
        records=len(samples),
        tokens=512,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError("Run configuration changed. Choose a new output directory.")
    cfg.write_text(json.dumps(config, indent=2))
    target = out / "responses.jsonl"
    done = rows(target) if target.exists() else []
    if [r["sample_id"] for r in done] != [
        r["sample_id"] for r in samples[: len(done)]
    ] or len(done) > len(samples):
        raise ValueError("Existing records disagree with the frozen sample order")
    if len(done) == len(samples):
        return
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    with target.open(
        "a", encoding="utf8"
    ) as stream, torch.inference_mode(), torch.autocast(
        device, dtype=torch.bfloat16, enabled=device == "cuda"
    ):
        for sample in samples[len(done) :]:
            batch = tok(sample["prompt"], return_tensors="pt").to(device)
            n = batch.input_ids.shape[1]
            if n + 512 > model.config.max_position_embeddings:
                raise ValueError("Insufficient context length")
            ids = model.generate(
                **batch,
                max_new_tokens=512,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id
                if tok.pad_token_id is not None
                else tok.eos_token_id,
                eos_token_id=eos
            )[0, n:].tolist()
            text = tok.decode(ids, skip_special_tokens=True)
            action = parse(text) if ids and ids[-1] in eos else None
            record = dict(
                sample_id=sample["sample_id"],
                raw_content=text,
                llm_response=action,
                status="ok" if action else "invalid_output",
            )
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
