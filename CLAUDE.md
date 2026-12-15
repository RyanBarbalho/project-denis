# CLAUDE.md — DENIS

Instructions for Claude Code in this repository. Read `README.md` for what DENIS is.

## Working with Ryan

- Answer in Portuguese (Brazil). Code, comments, docstrings, commit messages and repo docs in English.
- Be concise and technical; skip basics. Always explain *why* a choice was made, not only what to do.
- Ryan is building long-term expertise (AI engineer, PyTorch Lightning user): prefer explaining a fix over silently applying it.
- Commit or push only when Ryan asks.

## This repository is PUBLIC

Visible to anyone (all rights reserved, see `LICENSE`). Never commit:

- infrastructure details: hostnames, IPs, ports, usernames, VPN/tailnet names, paths on the lab server outside this repo;
- audio, datasets, checkpoints, logits (already in `.gitignore`; check `git status` before committing);
- personal details about the end user or her household;
- research planning (open questions, gaps, paper ideas). Those live in a private planning space, not here.

## Source of truth

Design decisions are tracked outside this repo, in Ryan's private planning docs. The constraints below are the ones code must respect. If a coding task forces a decision to change (new budget, new class, different teacher), stop and tell Ryan so the planning docs are updated; do not silently diverge.

## Technical constraints (current)

- **Input:** mono 16 kHz; windows of 1 s, hop 0.5 s; log-mel 64 bands.
- **Classes:** doorbell, knock, kettle, phone ring + `other` (mandatory rejection class; TV is a hard negative). Multi-label sigmoid + BCE.
- **Task:** SED — the network tags each 1 s window; streaming, causal post-processing builds events (smoothing, per-class threshold, hysteresis, gap tolerance, cooldown).
- **Teacher:** fPaSST from PretrainedSED (`fpasst_strong_1.pt`, release v0.0.1), fine-tuned on our classes. Plan B: EfficientSED `fmn10`. Distillation is **offline**: teacher logits computed once on the original audio with the teacher's own front-end, saved to disk; student trains on its own front-end, aligned in time (mean of teacher frames inside the student window).
- **Student:** depthwise CNN, int8, target ~15–20 MMACs per inference and ≤ 128 kB params. Starting point: DCASE 2024 Task 1 baseline (CP-Mobile without GRN). Long training.
- **Deploy:** PyTorch → ONNX → ESP-PPQ → `.espdl` (route A) or TFLite Micro + ESP-NN (route B). ESP-DL has no BatchNorm op: **fuse BN into the preceding conv before export.** Use only ops ESP-DL supports in int8 on the S3 (Conv incl. depthwise, ReLU, Add, AveragePool, GlobalAveragePool, Sigmoid, GRU, ReduceL2, Div, Sqrt).
- **Checks on every student version (on the PC):** params and MACs; ESP-PPQ quantization/export (unsupported ops surface here) and int8 accuracy; activation arena via TFLite Micro on x86. Latency budget on device: ≤ 200 ms per window.
- **Event contract:** see `README.md` (MQTT `casa/<node>/evento`, JSON). Do not change field names without Ryan.

## Training infrastructure

Training runs on a shared lab GPU server (access details are private; never write them here).

- GPUs: RTX 3090 24 GB. DENIS uses a 3-GPU partition (physical indices 3, 4, 5). Always set
  `export CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA indices match `nvidia-smi`, then `CUDA_VISIBLE_DEVICES` to our GPUs only.
- Prefer **one job per GPU** (parallel experiments, sharded logit extraction) over DDP across 3 GPUs: GPU 3 sits behind a different PCIe switch than 4–5, so all-reduce crosses host bridges. Put I/O-heavy single-GPU jobs on 4 or 5.
- Disk on the server is shared and nearly full: `pip --no-cache-dir`, and never download large datasets there without asking Ryan.
- Long runs go inside `tmux`.
- Environment setup and known pitfalls: `ml/SETUP.md`. GPU sanity check: `ml/tools/gpu_check.py`.

## Third-party code

- Upstream repos (PretrainedSED, DCASE baseline, EfficientSED) are cloned **next to** this repo or under `external/` (gitignored), not vendored.
- If any third-party file is copied or adapted, follow `THIRD_PARTY_NOTICES.md` (copy its LICENSE, keep headers, update the table). EfficientSED and the DCASE baseline have unverified licenses: check before copying anything.

## Layout

```
ml/         Stage 1: teacher fine-tuning, distillation, student training, int8 export (PyTorch Lightning)
firmware/   Stages 2–3: ESP-IDF (I²S, log-mel, inference, post-processing, MQTT)
host/       PoC display: Mosquitto + Python subscriber
docs/       Design notes safe to publish
```

## Current stage: E0 (infrastructure)

- E0.2: PretrainedSED cloned on the server, env created, original `inference.py` run on the sample file without changes.
- E0.3: load `fpasst_strong_1.pt`, find the layer before the classification head, record the embedding dimension.
- E0.5: own recordings (≥ 5 doorbells/rings × 10 takes on a phone, separate takes, plus some played through the TV). Recordings never go into the repo.
