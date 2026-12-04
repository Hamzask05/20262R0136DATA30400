# DATA304 Final Project — Which Product Are These Reviews About?

**Task.** Each test instance contains five reviews of the same product. For each instance, we return the
10 most likely product IDs out of a catalog of 50,000 products. The metric is Recall@10.

**Result.** This repository reproduces our final Kaggle submission `2026952043_final.csv`: public Recall@10 = **0.78265**.

Author: Hamza Skali (student ID 2026952043), Korea University exchange student, MEng @ Université Paris-Saclay.

---

## 1. Quick start: reproduce the submission in 5 steps (about 1 hour)

This option uses our two trained models (downloaded automatically from Google Drive) and runs only the
prediction. It produces the file we submitted to Kaggle as our final submission.

**Step 1 — Clone the repository**

```bash
git clone https://github.com/Hamzask05/20262R0136DATA30400.git
cd 20262R0136DATA30400
```

**Step 2 — Add the dataset**

The dataset provided for the course is not included in this repository. Create a `data/` folder at the root
of the repository and copy the three provided files into it:

```
20262R0136DATA30400/
└── data/
    ├── catalog.json
    ├── train_gold.json
    └── test_queries.json
```

**Step 3 — Install the Python packages**

```bash
pip install -r requirements.txt
```

**Step 4 — Run the prediction**

```bash
python main.py --inference
```

What this command does, in order:
1. downloads our two trained models from Google Drive and unzips them into `outputs/` (about 1.6 GB);
2. builds BM25 on the expanded products and retrieves candidates for the 19,858 test queries;
3. encodes the catalog and the test queries with our E5 model and fuses the two candidate lists;
4. reranks the top-30 candidates of each query with our ELECTRA cross-encoder (the longest step, about 40 minutes);
5. writes the submission file.

**Step 5 — Get the result**

The submission file is written to:

```
outputs/2026952043_final.csv
```

It has one header line (`query_id,item_id_1,...,item_id_10`) and 19,858 rows, one per test query.

> The same steps can be run with `bash run.sh --inference`, which installs the packages and runs `main.py`.

---

## 2. Requirements

| | Prediction only (`--inference`) | Full pipeline (training) |
|---|---|---|
| GPU | NVIDIA GPU, 16 GB of memory or more | NVIDIA GPU, 24 GB of memory |
| Time | about 1 hour | about 7 hours |
| Disk space | about 5 GB | about 15 GB |

- We used an AWS SageMaker `ml.g6.xlarge` instance (1 NVIDIA L4, 24 GB), Python 3.10, CUDA 12.
- Internet access is needed to download the public models from Hugging Face and our models from Google Drive.
- All random seeds are fixed to 42 (Python, NumPy, PyTorch).

---

## 3. Full pipeline: train every model from scratch (about 7 hours)

```bash
python main.py
```

This command trains all models from the public checkpoints and then writes the same submission file.
No API key is needed: the synthetic reviews generated with GPT-4o mini are already in `outputs/llm/` (see Section 5).

Each step saves its result in `outputs/` and is **skipped if that result already exists**. If the run is
interrupted, run the same command again and it continues where it stopped. To recompute a step, delete its
output file or folder.

| # | Step | Output in `outputs/` | Time (L4) |
|---|---|---|---|
| 1 | BM25 on product metadata (k1 = 2.0, b = 1.0): candidates for training, validation and test queries | `bm25_*.json` | 3 min |
| 2 | Fine-tune E5-large on 18,000 training queries (listwise in-batch loss, batch 128, 1 BM25 hard negative per query) | `e5_large_ft/` | 50 min |
| 3 | Top-30 products of each training query with this model (negatives for the cross-encoder) | `e5_ft_train_top30.json` | 10 min |
| 4 | Fine-tune the ELECTRA cross-encoder (ListNet loss, gold product + 4 dense + 3 BM25 negatives, 2 epochs) | `ce_electra_ft/` | 60 min |
| 5 | Train E5-large on 18,000 real + 29,973 synthetic queries | `e5_large_syn/` | 2 h |
| 6 | BM25 on expanded products (metadata + synthetic reviews + real training reviews) | `bm25_syn_real_test_top1000.json` | 3 min |
| 7 | First stage and ELECTRA reranking with E5-syn, then pseudo-labels on the test queries (confidence ≥ 0.4 and agreement with the full pipeline) | `pseudo_labels_test.json` | 1 h |
| 8 | Self-training: continue training E5-syn for one epoch (learning rate 1e-5) on real + 8,000 synthetic + pseudo-labeled test queries | `e5_large_ssl/` | 1 h 15 |
| 9 | Final prediction (same as the quick start) | `2026952043_final.csv` | 1 h |

Some GPU operations in half precision (fp16) are not deterministic. As a result, a rerun of option 1
can change the order of a few candidates: in our own rerun, about 1% of the top-10 lists differed, with
a negligible effect on the score (0.78265 vs. 0.78275 for the original run). Retraining every model
(option 2) can give slightly larger differences.

---

## 4. Troubleshooting

**`Missing data/catalog.json`** — the dataset is not in the right place. The three files must be directly in
`data/` at the root of the repository (see Step 2).

**The Google Drive download fails** (for example "Too many users have viewed or downloaded this file").
Download the two zip files manually from the links below, put them in `outputs/` and unzip them there:

| Model | Link |
|---|---|
| E5-large after self-training | [e5_large_ssl.zip](https://drive.google.com/file/d/1SFGBvsmomHfdD_rJXOGquDJSpW5ji8Ch/view?usp=sharing) |
| ELECTRA cross-encoder | [ce_electra_ft.zip](https://drive.google.com/file/d/1A4aZIXGGqlxL-kMp1R0KdjhIw0Lc4Axs/view?usp=sharing) |

```bash
cd outputs
unzip e5_large_ssl.zip
unzip ce_electra_ft.zip
cd ..
python main.py --inference
```

After unzipping, the folders `outputs/e5_large_ssl/` and `outputs/ce_electra_ft/` must exist. The script then
skips the download.

**CUDA out of memory** — another process is using the GPU. Check with `nvidia-smi`, stop the other process,
then run the command again (finished steps are not recomputed).

---

## 5. Use of GPT-4o mini (LLM usage policy)

GPT-4o mini (the only permitted model) was used **once**, in `notebooks/11_synthetic_reviews.ipynb`, to write
five synthetic reviews for each of the 30,000 catalog products that have no training query.

- The prompts contain **only product metadata** (title, store, features, description). No review text,
  summary or rewritten review was ever sent to the API.
- Total: **978 API calls** (limit: 1,000), failed calls included.
- `main.py` does **not** call the API again: it reads the saved reviews.

All files needed for verification are in `outputs/llm/`:

| File | Content |
|---|---|
| `prompts.jsonl` | every prompt sent, one line per call, written before the call (call id, model, system message, prompt, product ids) |
| `outputs.jsonl` | every raw output, one line per call (status, output text, token usage) |
| `call_count.txt` | total number of API calls (978) and the model name |
| `synthetic_reviews.json` | the parsed reviews, `{item_id: [5 reviews]}`, for 29,973 products |

---

## 6. Method in short

```
5 reviews ──┬─> BM25 on expanded products ──────────────────────────────┐
            │   (metadata + synthetic reviews + real training reviews)  ├─> weighted RRF (1.0 / 0.6) ─> top-100
            └─> E5-large bi-encoder + review vectors ───────────────────┘
                (fine-tuned on real + synthetic queries, self-trained;
                 score = cos(q, metadata) + 0.3 · cos(q, reviews))

top-30 ─> ELECTRA cross-encoder (ListNet, compressed input) ─> weighted RRF with the first stage (1.0 / 1.0) ─> 10 product IDs
```

Models used (training data publicly documented, no Amazon data):
- [`intfloat/e5-large`](https://huggingface.co/intfloat/e5-large) — E5 v1 ([paper](https://arxiv.org/abs/2212.03533))
- [`cross-encoder/ms-marco-electra-base`](https://huggingface.co/cross-encoder/ms-marco-electra-base) — ELECTRA-base ([paper](https://arxiv.org/abs/2003.10555)) fine-tuned on MS MARCO
- GPT-4o mini — synthetic reviews from product metadata only (Section 5)

Details and results are in the report.

---

## 7. Repository structure

```
20262R0136DATA30400/
├── main.py              full pipeline: training (default) or prediction only (--inference)
├── run.sh               installs the requirements, then runs main.py with the same arguments
├── requirements.txt     Python packages
├── src/
│   ├── utils.py         seeds, text cleaning, product and query texts, Recall@k, validation split
│   └── bm25.py          BM25 with sparse matrices
├── outputs/llm/         GPT-4o mini prompts, outputs, call count and synthetic reviews
├── notebooks/           our experiments, in chronological order (Section 8)
└── data/                (not included) the provided dataset, to be added (Step 2)
```

---

## 8. Notebooks (experiment log)

The notebooks contain the experiments described in the report. **They are not needed to reproduce the
results**: `main.py` contains the complete final pipeline.

Notebooks 03 to 06 use BGE models. We later **discarded** these models because their training data could not
be verified; these notebooks are kept only as a record of our work and are not part of the final solution.

| Notebook | Content |
|---|---|
| 00 | dummy baseline (submission format) |
| 01 | data exploration |
| 02 | BM25 baseline and tuning of k1 and b |
| 03–06 | zero-shot dense models, first fine-tuning and cross-encoder experiments (BGE, discarded) |
| 07 | fine-tuning of E5-large |
| 08–10 | MiniLM and ELECTRA cross-encoders (ListNet) and Kaggle submissions |
| 11 | synthetic reviews with GPT-4o mini (metadata only) |
| 12 | E5 trained on real + synthetic queries |
| 13 | BM25 document expansion |
| 14 | review vectors in the dense retriever |
| 15–16 | pseudo-labels and self-training |
| 17 | ELECTRA reranking of the self-trained first stage (final submission) |
| 18 | ablation: self-training without pseudo-labels |
