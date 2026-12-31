# NetGPT-Routing

This repository contains the code and datasets for our paper [Optimizing NetGPT via Routing-Based Synergy and Reinforcement Learning](https://arxiv.org/abs/2511.22217), accepted for publication in *IEEE Transactions on Cognitive Communications and Networking* (TCCN, early accept).

Download the model checkpoints from [Hugging Face](https://huggingface.co/kanra13/NetGPT-Routing-Models).

## Try the router offline

From the repository root, run `python -m experiments.granite.replay` with Python 3.10 or newer. It uses only the standard library and makes no API calls.

The replay compares local, fixed-threshold and adaptive routing on 300 requests. It uses saved Granite and cloud outputs. The joint score checks the next action, participant count and arguments on eligible steps.

## Train a planner and router

Use Linux and run `python -m pip install -r requirements.txt` in a fresh environment. Training needs substantially more memory than inference. The example uses one Qwen-family checkpoint for both initializations to keep the PPO token IDs aligned. You can also use local model directories.

```bash
BASE=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
python -m training.sft --model "$BASE" --train data/main/sft_train.json \
  --validation data/main/sft_test.json --output runs/sft --max-length 1024
python -m training.reward --model "$BASE"
python -m training.ppo
python -m training.reward --model runs/reward --split router --output runs/router
python -m routing.run --query "Train an MLP on MNIST across five nodes."
python -m routing.run --evaluate --limit 20
```

Check the default threshold of 2.5 on development data after retraining.

Rejected proposals stay local as `deferred` unless you pass `--cloud`. This sends the task and history to the HTTPS chat completions endpoint configured with `CLOUD_URL`, `CLOUD_MODEL` and `CLOUD_API_KEY`. Use `--execute` for the MNIST example. Secure aggregation requires a separate backend.

## Extension experiment with Granite 4.2

Place the Granite 4.2 8B checkpoint in `weights/granite`.

```bash
torchrun --standalone --nproc_per_node=4 -m training.sft \
  --model weights/granite --train data/granite/sft_indices.json \
  --validation data/main/sft_test.json --output runs/granite --fsdp --mixed-bf16
python -m experiments.granite.adapt
python -m experiments.granite.generate --label baseline --model runs/granite/final
python -m experiments.granite.generate --label adapted --model runs/agent_micro_trial/final
python -m experiments.granite.rescore --quality runs/reward --router runs/router
python -m experiments.granite.replay --table runs/replay.jsonl --calibration runs/replay.calibration.json
```

The indices select 4,271 examples from the original SFT data. Adaptation uses a separate verifier with 128 training, 64 development and 32 confirmation examples. Replay calibrates on development scores and keeps invalid responses in the totals.

Weights and generated runs stay outside version control.
