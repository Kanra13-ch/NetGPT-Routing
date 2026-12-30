"""Fit a scalar score with the pairwise logistic loss."""
import argparse
from pathlib import Path

import torch
from torch.nn.functional import logsigmoid
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from utils.examples import prompt, resize, response, rows, tokenizer


class PairTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        scores = model(**inputs).logits.flatten().view(-1, 2)
        loss = -logsigmoid(scores[:, 0] - scores[:, 1]).mean()
        return (loss, {"logits": scores}) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="runs/reward")
    parser.add_argument("--split", choices=["rm", "router"], default="rm")
    parser.add_argument("--steps", type=int, default=-1)
    a = parser.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    set_seed(42)
    tok = tokenizer(a.model)
    model = resize(
        AutoModelForSequenceClassification.from_pretrained(
            a.model, num_labels=1, dtype=torch.float32
        ),
        tok,
    )

    def collate(batch):
        texts = [
            prompt(x["input"]) + " " + response(x[key], router=a.split == "router")
            for x in batch
            for key in ("chosen", "rejected")
        ]
        return tok(texts, padding=True, return_tensors="pt")

    args = TrainingArguments(
        output_dir=a.output,
        learning_rate=5e-7,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=a.steps,
        remove_unused_columns=False,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    trainer = PairTrainer(
        model=model,
        args=args,
        processing_class=tok,
        data_collator=collate,
        train_dataset=rows(f"data/main/{a.split}_train.jsonl"),
    )
    trainer.train()
    trainer.save_model(a.output)
    model.eval()
    with torch.no_grad():
        pairs = rows(f"data/main/{a.split}_test.jsonl")
        wins = 0
        for pair in pairs:
            chosen, rejected = model(
                **collate([pair]).to(model.device)
            ).logits.flatten()
            wins += int(chosen > rejected)
    print({"pairs": len(pairs), "preference_accuracy": wins / len(pairs)})


if __name__ == "__main__":
    main()
