# Toxicity Moderation: Fine-tuned Qwen 1.5B vs GPT-5.4-mini

A small open model (Qwen 2.5 1.5B), fine-tuned with **QLoRA on a single
consumer GPU (RTX 4060, 8GB)**, beats GPT-5.4-mini at toxic-comment
classification — at a fraction of the cost and latency.

**F1 = 0.821 vs GPT's 0.674** on the same 1,000-comment test set.

![Results comparison](results_comparison.png)

---

## The idea

Content moderation at scale needs a model that is **cheap and fast** —
you can't afford to call a giant general-purpose LLM on every message.
This project tests whether a **small, task-specialized model** can
outperform a large model that only gets prompting.

The answer: yes. **Specialization beats size.**

---

## Results

All models measured on the same test set (1,000 comments, natural 90/10
clean/toxic ratio), same metric (sklearn), same output parsing.

| Model | F1 | Precision | Recall |
|-------|-----|-----------|--------|
| Raw Qwen 1.5B (no training) | 0.250 | 0.148 | 0.804 |
| GPT-5.4-mini (best of 3 prompts) | 0.674 | 0.519 | 0.961 |
| **Qwen 1.5B QLoRA (90/10)** | **0.821** | **0.886** | 0.765 |
| Qwen 1.5B QLoRA (50/50, balanced) | 0.719 | 0.568 | 0.980 |

---

## Key findings

**1. Training is what matters (ablation).**
Raw Qwen scores only 0.250 — worse than GPT. After QLoRA on 10K examples,
the same model jumps to 0.821. The fine-tuning tripled the F1.

**2. The win is balance, not just height.**
GPT was "trigger-happy" — recall 0.96 but precision 0.52 (half its toxic
flags were false alarms). Our model reaches precision 0.886, nearly 2x
GPT — far fewer legitimate comments wrongly blocked.

**3. Class balance is a trade-off, not a free win.**
Training on a balanced 50/50 set pushed recall to 0.980 (caught all but
2 of 102 toxic comments) but precision dropped to 0.568. The right choice
depends on the use case: a kids' platform may prefer high recall, a
general platform may prefer high precision.

**4. Fancier prompts hurt GPT.**
Tested 3 prompts (simple, definition, chain-of-thought). The simplest won
(0.674); adding definitions made GPT more trigger-happy. Prompt
engineering isn't always an improvement.

---

## How it works

- **Base model:** Qwen 2.5 1.5B Instruct
- **Technique:** QLoRA — 4-bit quantized base (frozen) + LoRA adapters
- **Trainable params:** 18.4M of 1.56B (**1.18%**)
- **Hardware:** single RTX 4060, 8GB VRAM
- **Peak memory:** 3.6GB · **Training time:** ~73 min (10K examples, 2 epochs)
- **Approach:** generative — the model outputs the word "toxic" or "clean",
  with loss computed only on that completion token

Tested on Windows with CUDA 12.1.

---

## Repository structure

| Script | Purpose |
|--------|---------|
| `01_explore.py` | Explore the Jigsaw dataset, class distribution |
| `02_split.py` | Build stratified train/val/test split + baseline sample |
| `03_baseline.py` | GPT-5.4-mini baseline (simple prompt) |
| `04_load_model.py` | Smoke-test loading Qwen in 4-bit |
| `05_check_data.py` | Sanity-check the split data |
| `06_train.py` | **QLoRA fine-tuning (90/10)** |
| `07_evaluate.py` | Evaluate the fine-tuned model vs GPT |
| `08_baseline_qwen.py` | Ablation: raw Qwen with no training |
| `09_train_balanced.py` | Experiment: train on balanced 50/50 |
| `10_evaluate_balanced.py` | Evaluate the balanced model |
| `11_gpt_prompt_comparison.py` | Compare 3 GPT prompts (fair baseline) |

---

## Reproduce

```bash
pip install -r requirements.txt
# Add a .env file with HF_TOKEN and OPENAI_API_KEY

python src/01_explore.py        # explore
python src/02_split.py          # build data/ splits
python src/06_train.py          # train (~73 min on RTX 4060)
python src/07_evaluate.py       # evaluate vs GPT
```

The dataset is downloaded automatically from Hugging Face; `data/` and
`models/` are gitignored (rebuilt by the scripts).

---

## Honest caveats

- The comparison is **fine-tuned Qwen vs prompted GPT** — that's the point
  (specialization vs scale), but it's not "small model beats big model"
  under identical conditions.
- GPT was given a fair shot (3 prompts) but not exhaustively optimized.
- The fine-tuned model has room to improve (recall 0.765); more data,
  different LoRA rank, or longer sequences are untested levers.

---

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge)
— 159,571 comments, 6 toxicity labels collapsed to a binary `any_toxic`.

---

*Built by [roei1904](https://github.com/roei1904)*