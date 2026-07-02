# Sentiment Analysis: BiLSTM vs BERT

Binary sentiment classification (positive / negative) on IMDb movie reviews. This project compares a **BiLSTM trained from scratch** against a **fine-tuned BERT** model, then measures and explains the performance gap that pretraining buys.

This is the second project in a 3-part NLP roadmap. Its goal is to demonstrate BERT fine-tuning, one of the most in-demand NLP skills and to show a clear, quantified improvement over a strong from-scratch baseline.

---

## Results

Both models evaluated once on the sealed 25,000-review test set.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| BiLSTM (from scratch) | 0.8537 | 0.8209 | 0.9048 | 0.8608 |
| **BERT (fine-tuned)** | **0.9360** | **0.9119** | **0.9653** | **0.9379** |

BERT outperforms the BiLSTM on **every metric**, by ~7.7 F1 points — achieved in a single 3-epoch run, versus six tuning experiments for the BiLSTM.

![Model comparison](plots/final_comparison.png)

---

## Why the gap exists

The difference is **architectural, not a tuning failure**:

- **Pretraining** — BERT already understood English before seeing a single review. The BiLSTM had to learn language from only 22,500 training examples.
- **Attention vs sequential memory** — BERT relates any two words directly, regardless of distance. The BiLSTM reads word by word, and its memory of early words fades over long reviews (the long-range dependency problem).
- **Scale** — 109M pretrained parameters vs the BiLSTM's 6.8M learned from scratch.

A qualitative analysis (Notebook 4) confirms this: the BiLSTM is most often fooled by reviews where scattered positive words hide an overall negative verdict — exactly the context-resolution problem attention solves.

---

## Dataset

- **IMDb Movie Reviews** — 50,000 reviews (25k train / 25k test), balanced 50/50.
- Loaded via HuggingFace `datasets` (`stanfordnlp/imdb`).

---

## Approach

**Notebook 1 — EDA & Preprocessing**
Explore the data, verify labels, analyze review length, clean HTML tags, and tokenize twice: a from-scratch word-level vocabulary for the BiLSTM, and BERT's WordPiece tokenizer.

**Notebook 2 — BiLSTM Training & Evaluation**
Build a 2-layer bidirectional LSTM from scratch. Run six controlled experiments (one hyperparameter at a time) with early stopping. Weight decay was the clear winner (val F1 0.8769).

**Notebook 3 — BERT Fine-tuning & Evaluation**
Attach a classification head to pretrained `bert-base-uncased` and fine-tune for 3 epochs with AdamW, warmup scheduling, and gradient clipping. No tuning needed — the first run beat every BiLSTM config.

**Notebook 4 — Comparison & Gradio Demo**
Side-by-side metrics, confusion matrices, misclassified-example analysis, and a live Gradio demo where both models predict on any input.

---

## Project Structure

```
├── 01_EDA.ipynb
├── 02_BiLSTM_Training_Evaluation.ipynb
├── 03_BERT_FineTuning_Evaluation.ipynb
├── 04_Comparison_Gradio_Demo.ipynb
├── data/
│   └── config.json
├── results/
│   ├── bilstm_results.json
│   ├── bert_results.json
│   └── model_comparison.csv
├── plots/
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

Notebooks were built on **Google Colab** and mount Google Drive to persist artifacts. To run locally, remove the `drive.mount()` cells and set your own path.

---

## Trained Models

Model weights (`.pt` files, ~1.3 GB total) are excluded from this repo due to size.

**Download them here:** `https://drive.google.com/drive/folders/1W9FZuWYzna2ufSxi38iy5OjLycEDFkXz?usp=sharing

---

## Limitations & Future Work

- Both models truncate very long reviews (only ~7% exceed the length cap).
- Sarcasm remains hard for both, the shared failure cases lean heavily on it.
- Future: try RoBERTa or DistilBERT, add explainability (attention visualization), and handle full-length reviews via chunking.

---

## Author

**Muhammed Attia** — [github.com/medattia](https://github.com/medattia)
M.Sc. Big Data & Data Science
