# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of the same product, return 10 candidate product IDs out of 50,000 (metric: Recall@10).
This repository reproduces our best Kaggle submission (public Recall@10 = **0.78275**).

Author: Hamza Skali (Korea University exchange student, Polytech Paris-Saclay).

## Final pipeline

```
5 reviews ──┬─> BM25 on expanded products (metadata + synthetic reviews + real training reviews) ─┐
            └─> E5-large bi-encoder (fine-tuned on real + synthetic queries, self-trained)        ├─> weighted RRF (1.0 / 0.6) ─> top-100
                + review vectors (score = cos(q, metadata) + 0.3 cos(q, reviews))                 ┘
top-30 ─> ELECTRA cross-encoder (ListNet, compressed input) ─> weighted RRF with the first stage (1.0 / 1.0) ─> 10 product IDs
```

Models (all with publicly documented training data and no Amazon data):
- [`intfloat/e5-large`](https://huggingface.co/intfloat/e5-large) (E5 v1, [paper](https://arxiv.org/abs/2212.03533))
- [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) (ELECTRA-base, [paper](https://arxiv.org/abs/2003.10555), fine-tuned on MS MARCO)
- GPT-4o mini, used only to generate synthetic reviews from **product metadata** (never review text), 978 API calls in total.

## Requirements

- One NVIDIA GPU with at least 24 GB of memory (we used an AWS SageMaker `ml.g6.xlarge`, NVIDIA L4), CUDA 12.
- Python 3.10 or later, then `pip install -r requirements.txt`.
- Internet access to download the public models from Hugging Face (and our trained models from Google Drive in inference mode).

## Data

Copy the provided dataset files into `data/` (they are not included in this repository):

```
data/catalog.json
data/train_gold.json
data/test_queries.json
```

## How to reproduce

### Option 1 — prediction only with our trained models (about 1 hour)

```bash
bash run.sh --inference          # or: python main.py --inference
```

This downloads our two trained models from Google Drive into `outputs/` and writes
`outputs/2026952043_final.csv`, the file submitted to Kaggle.

| Model | Download |
|---|---|
| E5-large after self-training (`e5_large_ssl`) | [e5_large_ssl.zip](https://drive.google.com/file/d/1SFGBvsmomHfdD_rJXOGquDJSpW5ji8Ch/view?usp=sharing) |
| ELECTRA cross-encoder (`ce_electra_ft`) | [ce_electra_ft.zip](https://drive.google.com/file/d/1A4aZIXGGqlxL-kMp1R0KdjhIw0Lc4Axs/view?usp=sharing) |

If the automatic download fails, download the two zip files manually and extract them into `outputs/`
(you should get `outputs/e5_large_ssl/` and `outputs/ce_electra_ft/`), then run the same command.

### Option 2 — full pipeline, training every model (about 7 hours)

```bash
bash run.sh                      # or: python main.py
```

Steps run by `main.py` (each one saves its result in `outputs/` and is skipped if the result already exists,
so an interrupted run can be restarted with the same command):

| # | Step | Output | Time (L4) |
|---|---|---|---|
| 1 | BM25 on product metadata (k1 = 2.0, b = 1.0): training top-50, validation and test top-1000 | `bm25_*.json` | 3 min |
| 2 | Fine-tune E5-large on 18,000 real queries (CachedMNRL, batch 128, 1 BM25 hard negative) | `e5_large_ft/` | 50 min |
| 3 | Dense top-30 of the training queries (negatives for the cross-encoder) | `e5_ft_train_top30.json` | 10 min |
| 4 | Fine-tune ELECTRA (ListNet, gold + 4 dense + 3 BM25 negatives, compressed input, 2 epochs) | `ce_electra_ft/` | 60 min |
| 5 | Train E5-large on 18,000 real + 29,973 synthetic queries | `e5_large_syn/` | 2 h |
| 6 | BM25 on expanded products | `bm25_syn_real_test_top1000.json` | 3 min |
| 7 | First stage with E5-syn, ELECTRA reranking, pseudo-labels (confidence ≥ 0.4 and agreement with the pipeline) | `pseudo_labels_test.json` | 1 h |
| 8 | Self-training: continue E5-syn one epoch (lr 1e-5) on real + 8,000 synthetic + pseudo-labeled test queries | `e5_large_ssl/` | 1 h 15 |
| 9 | Final prediction: E5-SSL + review vectors, fusion with expanded BM25, ELECTRA reranking, final fusion | `2026952043_final.csv` | 1 h |

Random seeds are fixed (Python, NumPy, PyTorch, seed 42). Option 1 reproduces our submission exactly;
retraining (option 2) can differ very slightly because of non-deterministic GPU operations.

## LLM usage (GPT-4o mini)

The synthetic reviews were generated once by `notebooks/11_synthetic_reviews.ipynb` and are **not** regenerated
by `main.py` (no API key is needed to reproduce the results). All files required for verification are in `outputs/llm/`:

| File | Content |
|---|---|
| `prompts.jsonl` | every prompt sent, written before each call (model, system message, prompt, product ids) |
| `outputs.jsonl` | every raw output with its status and token usage |
| `call_count.txt` | total number of API calls: 978 (limit: 1,000) |
| `synthetic_reviews.json` | parsed synthetic reviews, `{item_id: [5 reviews]}` for 29,973 products |

Prompts contain only catalog
