"""Bounded verifier-guided group-relative clipped policy optimization trial.

This changes the prior learned-RM PPO protocol; all selection is on fixed dev,
and confirmation compares the baseline with the selected candidate.
"""
import argparse
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

from experiments.granite.verifier import score
from training.sft import encode
from utils.examples import sft_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="runs/agent_micro_trial")
    p.add_argument("--max-updates", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-7)
    p.add_argument("--model", default="runs/granite/final")
    a = p.parse_args()
    if torch.cuda.device_count() < 3:
        p.error("Granite adaptation requires three visible CUDA devices")
    r = Path(__file__).resolve().parents[2]
    out = r / a.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise RuntimeError("Existing run; do not overwrite or implicitly resume")
    set_seed(42)
    torch.set_num_threads(4)
    rng = random.Random(42)
    started = time.time()
    state = {}
    history = []

    def emit(phase, **extra):
        state.update(
            phase=phase,
            elapsed_seconds=time.time() - started,
            updated_at=time.time(),
            **extra,
        )
        temp = out / "progress.tmp"
        temp.write_text(
            json.dumps(dict(state, history=history), ensure_ascii=False),
            encoding="utf-8",
        )
        temp.replace(out / "progress.json")

    def log(name, x):
        with (out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()

    def link(name, target):
        temp = out / (name + ".next")
        temp.symlink_to(Path(target).resolve(), target_is_directory=True)
        os.replace(temp, out / name)

    emit("loading", update=0, max_updates=a.max_updates, generated=0)
    try:
        read = lambda name: [
            json.loads(x)
            for x in (r / "data/granite" / name).read_text(encoding="utf-8").splitlines()
        ]
        train = read("agent_trial_train.jsonl")
        dev = read("agent_trial_dev.jsonl")
        confirm = read("agent_trial_confirm.jsonl")
        anchor = sft_rows(r / "data/granite/sft_indices.json")
        initial = Path(a.model)
        tok = AutoTokenizer.from_pretrained(initial, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        layers = AutoConfig.from_pretrained(initial).num_hidden_layers
        dm = {
            "model.embed_tokens": 0,
            "model.norm": 1,
            "lm_head": 1,
            **{f"model.layers.{i}": 0 if i < layers // 2 else 1 for i in range(layers)},
        }
        policy = AutoModelForCausalLM.from_pretrained(
            initial,
            dtype=torch.float32,
            device_map=dm,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        policy.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        policy.config.use_cache = False
        reference = (
            AutoModelForCausalLM.from_pretrained(
                initial,
                dtype=torch.bfloat16,
                device_map={"": 2},
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
        )
        params = list(policy.parameters())
        optim = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, foreach=False)
        manifest = {
            "arguments": vars(a),
            "initial_policy": str(initial.resolve()),
            "method": "group-relative clipped policy gradient; one pass per fresh rollout group; no learned critic or RM",
            "group_size": 4,
            "groups_per_update": 2,
            "max_candidate_groups": 32,
            "max_generated_training_responses": 128,
            "clip": 0.1,
            "kl_coef": 0.1,
            "anchor_weight": 0.1,
            "anchor_samples_per_update": 2,
            "reward": "0.5 next-action phase + 0.25 explicit participant count + 0.25 necessary argument checks; parameter credit gated by correct phase",
            "selection": "first dev joint improvement without phase or parseability loss, followed by one confirmation comparison",
            "metric_scope": "verifiable step-planning constraints, not end-to-end task success; thought is ignored",
            "gpu_ids": [0, 1, 2],
            "sources": [
                "https://arxiv.org/abs/2402.03300",
                "https://arxiv.org/abs/2503.14476",
            ],
            "dataset_manifest": json.loads(
                (r / "data/granite/agent_trial_manifest.json").read_text()
            ),
            "verifier_and_actions_sha256": hashlib.sha256(
                (r / "experiments/granite/verifier.py").read_bytes()
                + (r / "utils/actions.py").read_bytes()
            ).hexdigest(),
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        def amp():
            return torch.autocast("cuda", dtype=torch.bfloat16)

        def generate(row, sample):
            inp = tok(row["prompt"], return_tensors="pt").to("cuda:0")
            plen = inp.input_ids.shape[1]
            with torch.no_grad(), amp():
                ids = policy.generate(
                    **inp,
                    max_new_tokens=256,
                    do_sample=sample,
                    **(
                        {"temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {}
                    ),
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )[0]
            text = tok.decode(ids[plen:], skip_special_tokens=True)
            return ids.detach().cpu(), plen, text

        def logp(model, ids, plen, device):
            inp = ids[None, :].to(device)
            with amp():
                result = model(
                    inp, attention_mask=torch.ones_like(inp), use_cache=False
                )
            logits = result.logits[0, plen - 1 : -1]
            labels = inp[0, plen:].to(logits.device)
            return torch.cat(
                [
                    -F.cross_entropy(
                        logits[i : i + 32].float(), labels[i : i + 32], reduction="none"
                    )
                    for i in range(0, len(labels), 32)
                ]
            )

        def evaluate(rows, split, step):
            policy.eval()
            metrics = []
            emit(
                "evaluating",
                evaluation_split=split,
                evaluation_index=0,
                evaluation_total=len(rows),
            )
            for i, row in enumerate(rows):
                _, _, text = generate(row, False)
                m = score(row, text)
                metrics.append(m)
                log(
                    "evaluations.jsonl",
                    {
                        "split": split,
                        "update": step,
                        "source_index": row["source_index"],
                        "response": text,
                        **m,
                    },
                )
                emit("evaluating", evaluation_index=i + 1)
            return {
                k: sum(x[k] for x in metrics) / len(metrics) for k in metrics[0]
            } | {"n": len(metrics)}

        base_dev = evaluate(dev, "development", 0)
        base_confirm = evaluate(confirm, "confirmation_baseline", 0)
        baseline = {"dev": base_dev, "confirm": base_confirm}
        (out / "baseline.json").write_text(
            json.dumps(baseline, indent=2), encoding="utf-8"
        )
        emit("baseline_ready", baseline=baseline)
        link("best", initial)
        cursor = 0
        generated = 0
        chosen = None
        bad = 0
        for update in range(1, a.max_updates + 1):
            policy.eval()
            batch = []
            informative = 0
            while informative < 2 and cursor < min(32, len(train)):
                row = train[cursor]
                cursor += 1
                group = []
                emit("generating", update=update - 1, candidate_groups=cursor)
                for j in range(4):
                    ids, plen, text = generate(row, True)
                    m = score(row, text)
                    generated += 1
                    group.append(dict(ids=ids, plen=plen, metrics=m))
                    log(
                        "rollouts.jsonl",
                        {
                            "update": update,
                            "source_index": row["source_index"],
                            "candidate_group": cursor,
                            "response": text,
                            **m,
                        },
                    )
                    emit(
                        "generating",
                        generated=generated,
                        last_response=text,
                        last_checks=m,
                    )
                rewards = torch.tensor([x["metrics"]["reward"] for x in group])
                if rewards.max() - rewards.min() < 1e-6:
                    log(
                        "sampling.jsonl",
                        {
                            "group": cursor,
                            "used": False,
                            "reason": "equal_rewards",
                            "scores": rewards.tolist(),
                        },
                    )
                    continue
                advantages = (rewards - rewards.mean()) / rewards.std(
                    unbiased=False
                ).clamp_min(0.1)
                for item, adv in zip(group, advantages):
                    with torch.no_grad():
                        item["old"] = logp(
                            policy, item["ids"], item["plen"], "cuda:0"
                        ).detach()
                        item["ref"] = (
                            logp(reference, item["ids"], item["plen"], "cuda:2")
                            .detach()
                            .to(item["old"].device)
                        )
                    item["adv"] = adv.item()
                batch += group
                informative += 1
                log(
                    "sampling.jsonl",
                    {"group": cursor, "used": True, "scores": rewards.tolist()},
                )
            if informative < 2:
                emit(
                    "budget_exhausted",
                    reason="No further informative groups within predeclared sampling cap",
                )
                break
            policy.train()
            optim.zero_grad(set_to_none=True)
            emit("updating")
            tokens = sum(len(x["old"]) for x in batch)
            losses = []
            for x in batch:
                lp = logp(policy, x["ids"], x["plen"], "cuda:0")
                ratio = (lp - x["old"]).clamp(-10, 10).exp()
                surrogate = -torch.minimum(
                    ratio * x["adv"], ratio.clamp(0.9, 1.1) * x["adv"]
                )
                diff = (x["ref"] - lp).clamp(-10, 10)
                kl = diff.exp() - diff - 1
                loss = (surrogate + 0.1 * kl).sum() / tokens
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite policy loss")
                loss.backward()
                losses.append(loss.item())
            anchor_losses = []
            for row in rng.sample(anchor, 2):
                inputs = {
                    k: torch.tensor([v], device="cuda:0")
                    for k, v in encode(row, tok, "legacy").items()
                }
                with amp():
                    ce = policy(**inputs, use_cache=False).loss
                if not torch.isfinite(ce):
                    raise FloatingPointError("Nonfinite anchor")
                (0.1 * ce / 2).backward()
                anchor_losses.append(ce.item())
            grad = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            ).item()
            if not grad > 0:
                raise RuntimeError("Zero gradient")
            optim.step()
            optim.zero_grad(set_to_none=True)
            del batch
            emit("saving", update=update)
            checkpoint = out / f"checkpoint-{update}"
            policy.save_pretrained(checkpoint, max_shard_size="5GB")
            tok.save_pretrained(checkpoint)
            current = evaluate(dev, "development", update)
            gain = current["joint"] - base_dev["joint"]
            eligible = (
                gain > 0
                and current["parseable"] >= base_dev["parseable"]
                and current["phase"] >= base_dev["phase"]
            )
            record = {
                "update": update,
                "generated": generated,
                "dev": current,
                "dev_joint_gain": gain,
                "grad_norm": grad,
                "policy_loss": sum(losses),
                "anchor_loss": sum(anchor_losses) / 2,
                "selected": eligible,
            }
            history.append(record)
            log("metrics.jsonl", record)
            print(json.dumps(record), flush=True)
            emit("training", development=current)
            if eligible:
                chosen = checkpoint
                link("best", chosen)
                emit("candidate_selected", selected_update=update)
                break
            bad = bad + 1 if current["joint"] < base_dev["joint"] - 0.05 else 0
            if bad >= 2:
                emit(
                    "early_stopped",
                    reason="Two development regressions exceeding 5 percentage points",
                )
                break
        if chosen is not None:
            # Policy in memory is exactly the first eligible candidate; never tune on confirmation.
            confirmed = evaluate(
                confirm, "confirmation_selected", history[-1]["update"]
            )
            acceptable = (
                confirmed["joint"] >= base_confirm["joint"]
                and confirmed["parseable"] >= base_confirm["parseable"]
            )
            if acceptable:
                link("final", chosen)
            else:
                link("final", initial)
            report = {
                "candidate_update": history[-1]["update"],
                "development_baseline": base_dev,
                "development_candidate": history[-1]["dev"],
                "confirmation_baseline": base_confirm,
                "confirmation_candidate": confirmed,
                "candidate_retained": acceptable,
                "claim_scope": "point estimates on predefined verifiable planning subset; final 300-context test not evaluated",
                "final_model": str((out / "final").resolve()),
            }
        else:
            link("final", initial)
            report = {
                "candidate_retained": False,
                "reason": "No development improvement within the fixed budget",
                "baseline": baseline,
                "final_model": str(initial.resolve()),
                "claim_scope": "no demonstrated improvement",
            }
        (out / "result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        emit("completed", result=report)
    except BaseException as exc:
        emit("failed", error=str(exc))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
