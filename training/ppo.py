"""PPO on fresh samples with an independent critic and frozen reward model."""
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    set_seed,
)
from trl.experimental.ppo import PPOConfig, PPOTrainer

from utils.examples import prompt, resize, rows, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/sft/final")
    parser.add_argument("--reward", default="runs/reward")
    parser.add_argument("--output", default="runs/policy")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--tokens", type=int, default=256)
    a = parser.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    set_seed(42)
    tok = tokenizer(a.model)
    tok.padding_side = "left"
    if tok.get_vocab() != tokenizer(a.reward).get_vocab():
        raise ValueError("Use the same base tokenizer for policy and reward training")

    def policy():
        model = resize(
            AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32), tok
        )
        # The policy may have extra padded rows beyond the shared vocabulary.
        model.resize_token_embeddings(len(tok))
        model.config.use_cache = True
        return model

    def scorer():
        return AutoModelForSequenceClassification.from_pretrained(
            a.reward, dtype=torch.float32
        )

    data = Dataset.from_list(
        [
            {"input_ids": tok.encode(prompt(x))}
            for x in rows("data/main/ppo_train.jsonl")
        ]
    ).train_test_split(test_size=0.1, seed=42)
    args = PPOConfig(
        output_dir=a.output,
        num_ppo_epochs=3,
        num_train_epochs=1,
        total_episodes=a.episodes,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=3e-6,
        kl_coef=0.1,
        cliprange=0.2,
        vf_coef=0.1,
        gamma=1.0,
        lam=0.95,
        whiten_rewards=False,
        num_sample_generations=0,
        response_length=a.tokens,
        stop_token="eos",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    trainer = PPOTrainer(
        args=args,
        processing_class=tok,
        model=policy(),
        ref_model=policy().requires_grad_(False),
        reward_model=scorer().requires_grad_(False),
        value_model=scorer(),
        train_dataset=data["train"],
        eval_dataset=data["test"],
    )
    trainer.train()
    trainer.save_model(a.output)
    tok.save_pretrained(a.output)


if __name__ == "__main__":
    main()
