"""Supervise the response tokens of a next-tool planner."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from utils.examples import sft_rows


def texts(entry):
    prompt = (
        f"Instruction: {entry['instruction']}\n"
        f"Query: {entry['query']}\n"
        f"Completed Steps: {', '.join(entry.get('completed_steps', []))}\n"
        f"Available Tools:\n{chr(10).join(entry.get('available_tools', []))}\nOutput:"
    )
    target = json.dumps(
        {"thought": entry.get("thought", ""), "output": entry["output"]},
        ensure_ascii=False,
    )
    return prompt, target


def encode(entry, tokenizer, mode):
    prompt, target = texts(entry)
    if mode == "chat":
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
    else:
        prefix = tokenizer.encode(prompt, add_special_tokens=True)
    answer = tokenizer.encode(" " + target, add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer needs an EOS token")
    answer.append(tokenizer.eos_token_id)
    return {
        "input_ids": prefix + answer,
        "attention_mask": [1] * (len(prefix) + len(answer)),
        "labels": [-100] * len(prefix) + answer,
    }


class Collator:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, rows):
        import torch

        width = max(len(r["input_ids"]) for r in rows)
        return {
            key: torch.tensor(
                [r[key] + [value] * (width - len(r[key])) for r in rows],
                dtype=torch.long,
            )
            for key, value in [
                ("input_ids", self.pad),
                ("attention_mask", 0),
                ("labels", -100),
            ]
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--prompt-mode", choices=["legacy", "chat"], default="legacy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Positive value for a separate smoke-test run",
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume-from-checkpoint")
    p.add_argument("--fsdp", action="store_true")
    p.add_argument(
        "--mixed-bf16",
        action="store_true",
        help="BF16 compute with FP32 master parameters",
    )
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument(
        "--eval-limit",
        type=int,
        default=0,
        help="Smoke test only; 0 uses full validation",
    )
    p.add_argument(
        "--save-only-model",
        action="store_true",
        help="Diagnostic runs only: omit optimizer state",
    )
    args = p.parse_args()
    import torch
    import transformers
    from datasets import Dataset
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    out = Path(args.output)
    if (
        out.exists()
        and any(out.glob("checkpoint-*"))
        and not args.resume_from_checkpoint
    ):
        raise ValueError(
            "Existing checkpoints: use a new output path or explicitly resume"
        )
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    datasets, stats = {}, {}
    for split, file in [("train", args.train), ("validation", args.validation)]:
        path = Path(file)
        raw = sft_rows(path)
        encoded = [encode(r, tokenizer, args.prompt_mode) for r in raw]
        supervised = [sum(t != -100 for t in row["labels"]) for row in encoded]
        if not all(n > 1 for n in supervised):
            raise ValueError("Empty or EOS-only target detected")
        lengths = sorted(len(r["input_ids"]) for r in encoded)
        if not lengths:
            raise ValueError(f"Empty {split} dataset")
        stats[split] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "records": len(raw),
            "max_tokens": lengths[-1],
            "p95_tokens": lengths[int((len(lengths) - 1) * 0.95)],
            "over_limit": sum(n > args.max_length for n in lengths),
            "min_supervised_tokens": min(supervised),
        }
        datasets[split] = Dataset.from_list(encoded)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        report = {
            "arguments": vars(args),
            "data": stats,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "target": "thought + output(name,args)",
            "truncation": False,
            "effective_batch": args.batch_size
            * args.gradient_accumulation
            * int(os.environ.get("WORLD_SIZE", "1")),
        }
        (out / "sft_manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        samples = sft_rows(Path(args.train))[:3]
        (out / "training_examples.json").write_text(
            json.dumps(
                [
                    {
                        "prompt": texts(r)[0],
                        "target": texts(r)[1],
                        "decoded_supervised": tokenizer.decode(
                            [
                                t
                                for t in encode(r, tokenizer, args.prompt_mode)[
                                    "labels"
                                ]
                                if t != -100
                            ]
                        ),
                    }
                    for r in samples
                ],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if args.prepare_only:
        return
    if any(s["over_limit"] for s in stats.values()):
        raise ValueError(
            "Sequences exceed max-length. Increase the limit after reviewing sft_manifest.json; no samples were dropped or truncated."
        )
    fsdp_config = (
        {
            "version": 2,
            "transformer_layer_cls_to_wrap": {
                "granite": ["GraniteDecoderLayer"],
                "qwen2": ["Qwen2DecoderLayer"],
            }[AutoConfig.from_pretrained(args.model).model_type],
            "reshard_after_forward": True,
            "state_dict_type": "FULL_STATE_DICT",
            "activation_checkpointing": True,
            "cpu_ram_efficient_loading": True,
        }
        if args.fsdp
        else None
    )
    training = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.0,
        adam_epsilon=1e-6,
        max_grad_norm=0.0,
        optim="adamw_torch",
        bf16=args.precision == "bf16" or args.mixed_bf16,
        gradient_checkpointing=not args.fsdp,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fsdp="full_shard auto_wrap" if args.fsdp else None,
        fsdp_config=fsdp_config,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        disable_tqdm=True,
        save_total_limit=2,
        save_only_model=args.save_only_model,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=False,
        max_steps=args.max_steps,
        load_best_model_at_end=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if args.precision == "bf16" else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    class Monitor(TrainerCallback):
        def __init__(self):
            self.started = time.time()
            self.history = []

        def emit(self, state, phase):
            if not state.is_world_process_zero:
                return
            info = {
                "phase": phase,
                "step": state.global_step,
                "max_steps": state.max_steps,
                "epoch": state.epoch,
                "elapsed_seconds": time.time() - self.started,
                "updated_at": time.time(),
                "history": self.history,
                "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            }
            temp = out / "training_progress.tmp"
            temp.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
            temp.replace(out / "training_progress.json")

        def on_train_begin(self, args, state, control, **kwargs):
            self.emit(state, "training")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                self.history.append(dict(logs, step=state.global_step))
            self.emit(state, "training")

        def on_save(self, args, state, control, **kwargs):
            self.emit(state, "training")

        def on_epoch_end(self, args, state, control, **kwargs):
            self.emit(state, "evaluating")

        def on_evaluate(self, args, state, control, **kwargs):
            self.emit(state, "saving_checkpoint")

        def on_train_end(self, args, state, control, **kwargs):
            self.emit(state, "saving_final")

    class CheckedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if not torch.any(inputs["labels"] != -100):
                raise RuntimeError("All labels are masked")
            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, **kwargs
            )
            loss = result[0] if return_outputs else result
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite loss")
            return result

    if args.eval_limit:
        datasets["validation"] = datasets["validation"].select(
            range(min(args.eval_limit, len(datasets["validation"])))
        )
    monitor = Monitor()
    trainer = CheckedTrainer(
        model=model,
        args=training,
        processing_class=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=Collator(tokenizer.pad_token_id),
        callbacks=[monitor],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.accelerator.wait_for_everyone()
    if rank == 0:
        # The final epoch checkpoint already contains a complete HF model.
        # Reuse it, avoiding a redundant second FSDP full-state collective.
        checkpoint = out / f"checkpoint-{trainer.state.global_step}"
        if not (checkpoint / "config.json").exists():
            raise RuntimeError("Final checkpoint missing")
        final = out / "final"
        if final.is_symlink():
            final.unlink()
        final.symlink_to(checkpoint.name, target_is_directory=True)
        trainer.save_state()
    trainer.accelerator.wait_for_everyone()
    monitor.emit(trainer.state, "completed")


if __name__ == "__main__":
    main()
