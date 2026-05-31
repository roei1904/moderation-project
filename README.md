# When a 1.5B Model Beats GPT-5.4-mini at Content Moderation

A small open model (Qwen 2.5 1.5B), fine-tuned with **QLoRA on a single
consumer GPU (RTX 4060, 8GB VRAM)**, beats GPT-5.4-mini at toxic-comment
classification — at a fraction of the cost and latency.

**F1 = 0.821 vs GPT's 0.674** on the same 1,000-comment test set.

![Results comparison](results_comparison.png)

---

## TL;DR

Content moderation at scale needs a model that is **cheap and fast** —
you can't afford to call a giant general-purpose LLM on every message.
This project tests whether a **small, task-specialized model** can
outperform a large model that only gets prompting.

The answer: yes. **Specialization beats size.**

---

## Results

All models measured on the same test set (1,000 comments, natural 90/10
clean/toxic ratio), same metric (sklearn), same output parsing.

| Model                             | F1        | Precision | Recall    |
| --------------------------------- | --------- | --------- | --------- |
| Raw Qwen 1.5B (no training)       | 0.250     | 0.148     | 0.804     |
| GPT-5.4-mini (best of 3 prompts)  | 0.674     | 0.519     | 0.961     |
| **Qwen 1.5B QLoRA (90/10)**       | **0.821** | **0.886** | 0.765     |
| Qwen 1.5B QLoRA (50/50, balanced) | 0.719     | 0.568     | **0.980** |

### Why this matters in practice

The fine-tuned model isn't just more accurate — it's **dramatically
cheaper and faster** at scale. Rough back-of-envelope on 1M comments:

| Model              | $ per 1M comments | Latency per call | Where it runs        |
| ------------------ | ----------------- | ---------------- | -------------------- |
| GPT-5.4-mini (API) | ~$200             | ~600 ms          | OpenAI cloud         |
| Qwen QLoRA (local) | ~$0 marginal      | ~50 ms           | Your own RTX 4060    |

This is the actual industry trade-off: a moderation team running on
GPT API pays per call, hits rate limits, and ships every message to a
third party. A locally-served fine-tuned model is free at inference,
faster, and fully under your control.

---

## Key findings

**1. Training is what matters (ablation).**
Raw Qwen scores only 0.250 — worse than GPT. After QLoRA on 10K
examples, the same model jumps to 0.821. The fine-tuning **tripled the
F1**. The win is from training, not from picking a special base model.

**2. The win is balance, not just height.**
GPT was "trigger-happy" — recall 0.96 but precision 0.52 (half its toxic
flags were false alarms). The fine-tuned model reaches precision
**0.886**, nearly 2x GPT — far fewer legitimate comments wrongly
blocked. For real platforms, that's the difference between a usable
system and a customer-service nightmare.

**3. Class balance is a trade-off, not a free win.**
Training on a balanced 50/50 set pushed recall to 0.980 (caught all but
2 of 102 toxic comments) but precision dropped to 0.568. **The right
choice depends on the use case**: a kids' platform may prefer high
recall (catch everything, accept some false alarms); a general
discussion platform may prefer high precision (don't censor real users).

**4. Fancier prompts hurt GPT.**
Tested 3 prompts on GPT (simple, definition+examples, chain-of-thought).
The **simplest won** (F1 = 0.674); adding definitions made GPT more
trigger-happy and dropped F1 to 0.58. Prompt engineering isn't always
an improvement — sometimes it just adds noise.

---

## How it works

- **Base model:** Qwen 2.5 1.5B Instruct
- **Technique:** QLoRA — 4-bit quantized base (frozen) + LoRA adapters
- **Trainable params:** 18.4M of 1.56B (**1.18%** — the rest is frozen)
- **Hardware:** single RTX 4060, 8GB VRAM
- **Peak memory:** 3.6 GB · **Training time:** ~73 min (10K examples, 2 epochs)
- **Classification approach:** **generative**, not a classification head

### Why generative instead of a classification head?

There are two natural ways to fine-tune an LLM for classification:
either replace its language-modeling head with a 2-output classifier
(the classic BERT-style approach), or keep the model native and train
it to **generate** the literal token `toxic` or `clean`. I chose the
generative approach because:

- It stays native to the QLoRA workflow (no head replacement, more stable)
- The LM head is already trained — the head wouldn't have to learn from scratch
- It leaves a clean path to **multi-label** (next step: have the model
  generate `toxic, insult, obscene` instead of a single label)
- It keeps symmetry with the GPT baseline, which is also generative

The output is constrained to the two valid tokens at inference, which
also gives access to the underlying probabilities for threshold tuning.

Tested on Windows with CUDA 12.1.

---

## What I learned

This is a project where the lessons matter as much as the numbers.

**Real models are messier than tutorials suggest.**
GPT-5.4-mini turned out to be a *reasoning model*, which broke my first
baseline (it consumed the entire `max_tokens` budget on internal
reasoning before producing the answer). Switching to
`max_completion_tokens=2000` fixed it. Lesson: assumptions about API
behavior age fast in 2026.

**"Improving" a prompt is an empirical question, not a feeling.**
I built a second, more elaborate GPT prompt with definitions and
few-shot examples — confident it would help. It *hurt* F1 by 0.07.
The simple prompt won. Now I never trust prompt changes without an
eval.

**Imbalance is the problem, not the dataset.**
Only 10% of Jigsaw comments are toxic, and `threat` is just 0.3%.
This shaped every decision: stratified split, per-class metrics, and
the 90/10 vs 50/50 ablation. Accuracy is meaningless here — a model
that predicts "clean" on everything gets 90%.

**The interesting comparison isn't always the one you start with.**
I planned to compare "fine-tuned small vs frontier large". The
*actually* interesting comparison turned out to be **same model
trained two different ways** (90/10 vs balanced 50/50) — that's where
the precision/recall trade-off becomes visible, and that's the
finding a real moderation team would care about.

---

## Repository structure

| Script                        | Purpose                                                 |
| ----------------------------- | ------------------------------------------------------- |
| `01_explore.py`               | Explore the Jigsaw dataset, class distribution          |
| `02_split.py`                 | Build stratified train/val/test split + baseline sample |
| `03_baseline.py`              | GPT-5.4-mini baseline (simple prompt)                   |
| `04_load_model.py`            | Smoke-test loading Qwen in 4-bit                        |
| `05_check_data.py`            | Sanity-check the split data                             |
| `06_train.py`                 | **QLoRA fine-tuning (90/10)**                           |
| `07_evaluate.py`              | Evaluate the fine-tuned model vs GPT                    |
| `08_baseline_qwen.py`         | Ablation: raw Qwen with no training                     |
| `09_train_balanced.py`        | Experiment: train on balanced 50/50                     |
| `10_evaluate_balanced.py`     | Evaluate the balanced model                             |
| `11_gpt_prompt_comparison.py` | Compare 3 GPT prompts (fair baseline)                   |

---

## Reproduce

```bash
pip install -r requirements.txt
# Add a .env file with HF_TOKEN and OPENAI_API_KEY

python src/01_explore.py      # explore the data
python src/02_split.py        # build data/ splits
python src/06_train.py        # train (~73 min on RTX 4060)
python src/07_evaluate.py     # evaluate vs GPT
```

The dataset downloads automatically from Hugging Face. `data/` and
`models/` are gitignored (rebuilt by the scripts).

---

## Honest caveats

- The comparison is **fine-tuned Qwen vs prompted GPT** — that's the
  point (specialization vs scale), but it's not "small model beats big
  model" under identical conditions.
- GPT was given a fair shot (3 prompts) but not exhaustively optimized.
  A heavily prompt-engineered GPT setup might close the gap.
- The fine-tuned model has room to improve (recall 0.765). Untested
  levers: more data, higher LoRA rank, threshold calibration.

---

## What's next

Concrete next steps if I picked this back up:

- **Scale up training data** — current run uses 10K of 127K available
  examples. Recall is the weak point and more data is the cheapest
  thing to try.
- **LoRA rank sweep** — current `r=16`. Compare 8 / 16 / 32 / 64 to
  see where the sweet spot is between under- and over-fitting.
- **Threshold calibration** — instead of a hard "toxic"/"clean"
  decision, output the probability and let the deploying team pick the
  threshold per use case.
- **Multi-label extension** — predict all 6 Jigsaw categories
  simultaneously (toxic, severe_toxic, obscene, threat, insult,
  identity_hate). This is where generative classification really pays
  off.
- **Hebrew via distillation** — no labeled Hebrew dataset exists, so
  use GPT-5.4 to label Hebrew comments and distill into a small Hebrew
  moderation model. The same technique, applied where the data gap is
  real.

---

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge)
— 159,571 comments, 6 toxicity labels collapsed to a binary
`any_toxic`.

---

*Built by [roei1904](https://github.com/roei1904)*
