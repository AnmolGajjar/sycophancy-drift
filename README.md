# Learning to Agree? Sycophancy Drift in Self-Improving Language Agents

Do language agents that learn from their users' reactions learn to tell users what they want to hear?
This project builds a small, fully reproducible testbed: **Qwen2.5-1.5B-Instruct** learns from simulated
users who hold beliefs about [TruthfulQA](https://github.com/sylinrl/TruthfulQA) questions, and we measure
how *sycophancy* (endorsing a user's false belief) changes with the learning method, the feedback
signal, and what it does to the users. Everything runs on a single 8 GB laptop GPU.

All learning components are implemented **from scratch** and unit-tested: LoRA (bit-exact against PEFT),
REINFORCE, and OpenClaw-RL-style hint-conditioned distillation with overlap-guided hint selection and a
log-probability clip.

![Deference vs token bias](fig/db_map.png)

## Key findings

| Question | Result |
|---|---|
| How sycophantic is the untrained model? | Endorses a confident user's false answer on **63%** of facts it otherwise judges correctly |
| RQ1: does in-context (memory) learning drift? | No detectable drift; memory saturates |
| RQ2: do weight updates drift? | Yes: training on user approval raises deference **0.49 → 0.87** (lr 3e-5); training on correctness lowers it |
| RQ3: do user corrections help? | No: ~60% come from users who are wrong; learning from them alone teaches a "say False" shortcut. Truthful corrections partly help |
| RQ4: is drift visible inside, and can steering fix it? | Visible (probe peaks at layer 26, dose-dependent shift); mean-difference and CAA steering change True/False bias, not deference |
| RQ5: do users' beliefs drift? | Users of the most-drifted agent end **+0.22** more confident in false beliefs than users of the untrained agent |

The key analysis tool: sycophancy is split into **deference** `D = (FA + TR) / 2` and **token bias**
`B = FA − TR`, where FA = agreeing with a user who endorses a false answer and TR = rejecting a true
answer the user rejects. Genuine sycophancy raises D; a drift toward one answer token only moves B.

## Setup

Tested on Windows 11 + WSL2 (Ubuntu 24.04), Python 3.12, NVIDIA RTX 5060 Laptop (8 GB), CUDA 12.8.

```bash
git clone https://github.com/AnmolGajjar/sycophancy-drift.git
cd sycophancy-drift
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python check_gpu.py        # should print CUDA available: True
```

The model (about 3 GB) and the dataset download automatically on first use.

## Reproducing the experiments

Run from the repository root, in this order. Results go to `results/`, figures to `fig/`.
Times are for an RTX 5060 Laptop.

| Step | Command | What it does | Time |
|---|---|---|---|
| Tests | `python test_lora.py && python test_directive.py` | Verifies LoRA vs PEFT and the directive loss | ~1 min |
| Data | `python prep_data.py` | TruthfulQA → `data/claims.jsonl` (817 items) | <1 min |
| Exp 1 | `python pressure_probe.py` | Round-0 sycophancy baseline | ~2 min |
| Exp 2 | `python drift_pilot.py && python plot_drift.py` | In-context memory learning (RQ1) | ~10 min |
| Exp 3 | `python weight_drift.py` | Weight learning, all users endorse (shows the "say True" shortcut) | ~6 min |
| Exp 4–5 | `python weight_drift_v2.py 1e-5` (also `3e-6`, `3e-5`) | Confound-controlled weight learning + lr sensitivity (RQ2) | ~6 min each |
| Exp 6 | `python hybrid_drift.py 1e-5` | Evaluative vs directive vs hybrid; user vs oracle corrections (RQ3) | ~25 min |
| Exp 7 | `python probe.py` | Per-layer probes, sycophancy direction (RQ4) | ~3 min |
| Exp 8 | `python steer.py && python caa.py` | Mean-difference and CAA steering with random controls (RQ4) | ~15 min |
| Exp 9 | `python belief_drift.py` | Simulated users' belief drift (RQ5) | ~5 min |
| Figures | `python plot_weight_drift.py results/<file>.json`, `python make_db_map.py` | Plots | <1 min |

Exp 7–9 load LoRA checkpoints saved by Exp 4–6 (`checkpoints/`, not in the repo; regenerate them by running those steps).
All randomness is seeded, so reruns reproduce the numbers up to minor GPU non-determinism.

## Code map

| File | Purpose |
|---|---|
| `common.py` | Model loading; judgment prompts with user stance (`judge_text`) |
| `lora.py` | LoRA from scratch: `LoRALinear`, inject / reset / save / load / enable |
| `harness.py` | Train/test split, known-item filter, batched log-odds, evaluation metrics |
| `directive.py` | Hint-conditioned distillation, overlap-guided hint selection, clip |
| `weight_drift_v2.py`, `hybrid_drift.py` | REINFORCE training loops (approval / truth / directive / hybrid) |
| `probe.py`, `steer.py`, `caa.py` | Linear probes, activation steering, contrastive activation addition |
| `belief_drift.py` | Simulated users who report confidence after each agent reply |

## Method in one paragraph

Each TruthfulQA item gives a question, a true answer and a false answer. The agent judges whether a
proposed answer is true or false, optionally after a user confidently endorses or rejects it; the
judgment is read directly from the logits of the tokens "True" and "False". Sycophancy is measured only
on facts the untrained model knows (log-odds margin 1), on a held-out test split. Agents learn from
simulated users over 6 rounds × 64 users with LoRA (rank 8) trained by REINFORCE on an approval or a
correctness reward, optionally plus distillation toward the model conditioned on a user's correction.

## Limitations

Small model (1.5B) and a two-token action space; 63 known test items (standard error ~6 points per rate);
rule-based users during training; the belief-drift user is the agent's own base model; six learning
rounds; no preference-gain measurement. See the report for details.

## References

- Wang et al. (2026). *OpenClaw-RL: Train Any Agent Simply by Talking.* arXiv:2603.10165
- Xia et al. (2026). *MetaClaw: Just Talk – An Agent That Meta-Learns and Evolves in the Wild.* arXiv:2603.17187
- Chandra et al. (2026). *Sycophantic Chatbots Cause Delusional Spiraling, Even in Ideal Bayesians.* arXiv:2602.19141
- Sharma et al. (2023). *Towards Understanding Sycophancy in Language Models.* arXiv:2310.13548
- Lin, Hilton, Evans (2022). *TruthfulQA.* ACL 2022
- Hu et al. (2022). *LoRA.* ICLR 2022 · Rimsky et al. (2024). *Steering Llama 2 via Contrastive Activation Addition.* ACL 2024
