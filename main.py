"""DATA304 final project (Korea University) -- "Which Product Are These Reviews About?"

Runs the whole pipeline that produced our best Kaggle submission.

    python main.py               # full pipeline: trains every model from the public checkpoints (~7 h on one L4 GPU)
    python main.py --inference   # downloads our two trained models and only runs the prediction (~1 h)

Every step saves its result in outputs/ and is skipped if that result already exists,
so an interrupted run can simply be restarted. Delete outputs/<file> to recompute a step.

No external LLM is called here: the synthetic reviews were generated once with GPT-4o mini
(notebooks/11_synthetic_reviews.ipynb) and are read from outputs/llm/synthetic_reviews.json.
"""

import argparse
import csv
import gc
import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import torch

from src.utils import set_seed, load_json, product_text, query_text, clean_text, make_val_split
from src.bm25 import fit_bm25, bm25_search

# ----------------------------------------------------------------------------- configuration
ROOT = Path(__file__).resolve().parent
DATA_DIR, OUT_DIR = ROOT / "data", ROOT / "outputs"
LLM_DIR = OUT_DIR / "llm"

STUDENT_ID = "2026952043"                     # Kaggle file name: <student id>_final.csv
GDRIVE_IDS = {                                # Google Drive file ids of our trained models (zip files)
    "e5_large_ssl": "1SFGBvsmomHfdD_rJXOGquDJSpW5ji8Ch",
    "ce_electra_ft": "1A4aZIXGGqlxL-kMp1R0KdjhIw0Lc4Axs",
}

SEED = 42
E5_BASE = "intfloat/e5-large"                 # E5 v1: training data documented, no Amazon data
CE_BASE = "cross-encoder/ms-marco-electra-base"   # ELECTRA-base (Wikipedia + BooksCorpus) + MS MARCO
Q_PREFIX, P_PREFIX = "query: ", "passage: "   # E5 input prefixes
REVIEW_TOK, PRODUCT_TOK = 50, 250             # compressed cross-encoder input
W_BM25 = 0.6                                  # BM25 weight in the first-stage fusion
BETA = 0.3                                    # weight of the review vectors in the dense score
DEPTH = 30                                    # number of candidates reranked by the cross-encoder
W_CE_FINAL = 1.0                              # cross-encoder weight in the final fusion
TAU = 0.4                                     # confidence threshold of the pseudo-labels
N_SYN_SSL = 8000                              # synthetic queries kept during self-training

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if os.path.isdir("/home/ec2-user/SageMaker"):   # keep the Hugging Face cache on the persistent disk
    os.environ.setdefault("HF_HOME", "/home/ec2-user/SageMaker/hf")


# ----------------------------------------------------------------------------- small helpers
def seed_everything():
    """Fix the seeds of Python, NumPy and PyTorch (as required by the assignment)."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    set_seed(SEED)


def log(msg):
    print(f"\n=== {msg}", flush=True)


def save_json(obj, name):
    with open(OUT_DIR / name, "w") as f:
        json.dump(obj, f)


def read_json(name):
    with open(OUT_DIR / name) as f:
        return json.load(f)


def exists(name):
    return (OUT_DIR / name).exists()


def free_gpu(*objs):
    """Release cached GPU memory (local variables are freed when each step returns)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def weighted_rrf(runs, weights, k=60, depth=300, topk=100):
    """Weighted reciprocal rank fusion of several {query_id: ranked ids} runs."""
    fused = {}
    for qid in runs[0]:
        scores = {}
        for run, w in zip(runs, weights):
            for rank, pid in enumerate(run[qid][:depth], start=1):
                scores[pid] = scores.get(pid, 0) + w / (k + rank)
        fused[qid] = sorted(scores, key=scores.get, reverse=True)[:topk]
    return fused


def write_submission(run, test_queries, path):
    """Kaggle format: query_id, item_id_1 ... item_id_10 (10 distinct ids per query)."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q in test_queries:
            top10 = run[q["query_id"]][:10]
            assert len(top10) == 10 and len(set(top10)) == 10, q["query_id"]
            writer.writerow([q["query_id"]] + top10)
    print("Saved", path)


# ----------------------------------------------------------------------------- data
def load_data():
    for name in ["catalog.json", "train_gold.json", "test_queries.json"]:
        assert (DATA_DIR / name).exists(), f"Missing data/{name}: copy the provided dataset into data/"
    D = {}
    D["catalog"] = load_json(DATA_DIR / "catalog.json")
    D["train"] = load_json(DATA_DIR / "train_gold.json")
    D["test"] = load_json(DATA_DIR / "test_queries.json")
    D["val"], D["train_part"], D["val_gold"] = make_val_split(D["train"], n_val=2000, seed=SEED)
    D["doc_ids"] = [p["item_id"] for p in D["catalog"]]
    D["doc_texts"] = [product_text(p) for p in D["catalog"]]
    D["id2text"] = dict(zip(D["doc_ids"], D["doc_texts"]))
    with open(LLM_DIR / "synthetic_reviews.json") as f:
        D["synthetic"] = json.load(f)          # {item_id: [5 reviews]}, generated from metadata only
    print(f"{len(D['catalog'])} products | {len(D['train'])} training queries | "
          f"{len(D['test'])} test queries | {len(D['synthetic'])} products with synthetic reviews")
    return D


# ----------------------------------------------------------------------------- BM25
def step_bm25_base(D):
    """BM25 on product metadata: train top-50 (hard negatives), validation and test top-1000."""
    if exists("bm25_train_top50.json") and exists("bm25_base_test_top1000.json"):
        return
    log("BM25 on product metadata")
    vec, W = fit_bm25(D["doc_texts"])                       # k1 = 2.0, b = 1.0
    tp = D["train_part"]
    save_json(dict(zip([q["query_id"] for q in tp],
                       bm25_search([query_text(q) for q in tp], vec, W, D["doc_ids"], topk=50))),
              "bm25_train_top50.json")
    save_json(dict(zip([q["query_id"] for q in D["val"]],
                       bm25_search([query_text(q) for q in D["val"]], vec, W, D["doc_ids"], topk=1000))),
              "bm25_val_top1000.json")
    save_json(dict(zip([q["query_id"] for q in D["test"]],
                       bm25_search([query_text(q) for q in D["test"]], vec, W, D["doc_ids"], topk=1000))),
              "bm25_base_test_top1000.json")
    free_gpu(vec, W)


def step_bm25_expanded(D):
    """BM25 on expanded products: metadata + synthetic reviews + real training reviews of the product."""
    if exists("bm25_syn_real_test_top1000.json"):
        return
    log("BM25 on expanded products")
    syn_text = {i: " ".join(clean_text(r) for r in revs) for i, revs in D["synthetic"].items()}
    real_text = {q["item_id"]: query_text(q) for q in D["train"]}
    docs = []
    for p in D["catalog"]:
        parts = [product_text(p)]
        if p["item_id"] in syn_text:
            parts.append(syn_text[p["item_id"]])
        if p["item_id"] in real_text:
            parts.append(real_text[p["item_id"]])
        docs.append(" ".join(parts))
    vec, W = fit_bm25(docs)
    run = dict(zip([q["query_id"] for q in D["test"]],
                   bm25_search([query_text(q) for q in D["test"]], vec, W, D["doc_ids"], topk=1000)))
    save_json(run, "bm25_syn_real_test_top1000.json")
    free_gpu(vec, W)


# ----------------------------------------------------------------------------- bi-encoder (E5)
def train_args(output_dir, lr):
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers.training_args import BatchSamplers
    return SentenceTransformerTrainingArguments(
        output_dir=str(OUT_DIR / output_dir), num_train_epochs=1,
        per_device_train_batch_size=128, learning_rate=lr, warmup_ratio=0.1, fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=25,
        save_strategy="no", report_to="none", seed=SEED)


def train_bi_encoder(start_from, train_ds, ckpt_dir, out_name, lr):
    """CachedMultipleNegativesRankingLoss (batch 128, mini-batch 16), one epoch."""
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    seed_everything()
    model = SentenceTransformer(start_from, device=DEVICE)
    model.max_seq_length = 512
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)
    SentenceTransformerTrainer(model=model, args=train_args(ckpt_dir, lr),
                               train_dataset=train_ds, loss=loss).train()
    model.save(str(OUT_DIR / out_name))
    free_gpu(model)


def load_bi_encoder(name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(OUT_DIR / name), device=DEVICE)
    model.max_seq_length = 512
    return model


def encode(model, texts):
    with torch.autocast("cuda", dtype=torch.float16):
        return model.encode(texts, batch_size=128, convert_to_tensor=True,
                            normalize_embeddings=True, show_progress_bar=True)


def step_e5_ft(D):
    """First fine-tuning of E5-large on the 18,000 real queries (one BM25 hard negative each)."""
    if (OUT_DIR / "e5_large_ft").exists():
        return
    log("Fine-tuning E5-large on real queries")
    from datasets import Dataset
    bm25_train = read_json("bm25_train_top50.json")
    rng = random.Random(SEED)
    anchors, positives, negatives = [], [], []
    for q in D["train_part"]:
        gold = q["item_id"]
        neg = rng.choice([pid for pid in bm25_train[q["query_id"]][:30] if pid != gold])
        anchors.append(Q_PREFIX + query_text(q))
        positives.append(P_PREFIX + D["id2text"][gold])
        negatives.append(P_PREFIX + D["id2text"][neg])
    ds = Dataset.from_dict({"anchor": anchors, "positive": positives, "negative": negatives})
    train_bi_encoder(E5_BASE, ds, "e5_large_ft_ckpt", "e5_large_ft", lr=2e-5)


def step_e5_ft_train_top30(D):
    """Top-30 products of the fine-tuned E5 for each training query: dense negatives for the cross-encoder."""
    if exists("e5_ft_train_top30.json"):
        return
    log("Dense candidates of the training queries (negatives for the cross-encoder)")
    model = load_bi_encoder("e5_large_ft")
    doc_embs = encode(model, [P_PREFIX + t for t in D["doc_texts"]])
    qv = encode(model, [Q_PREFIX + query_text(q) for q in D["train_part"]])
    top = torch.topk(qv @ doc_embs.T.to(qv.dtype), k=30, dim=1).indices.cpu().numpy()
    save_json({q["query_id"]: [D["doc_ids"][i] for i in row] for q, row in zip(D["train_part"], top)},
              "e5_ft_train_top30.json")
    free_gpu(model, doc_embs, qv)


def step_e5_syn(D):
    """E5-large trained from scratch on real + synthetic queries (synthetic = 5 reviews from metadata)."""
    if (OUT_DIR / "e5_large_syn").exists():
        return
    log("Training E5-large on real + synthetic queries")
    from datasets import Dataset
    bm25_train = read_json("bm25_train_top50.json")
    syn_ids = list(D["synthetic"])
    syn_texts = [" ".join(clean_text(r) for r in D["synthetic"][i]) for i in syn_ids]
    vec, W = fit_bm25(D["doc_texts"])
    bm25_syn = dict(zip(syn_ids, bm25_search(syn_texts, vec, W, D["doc_ids"], topk=30)))
    free_gpu(vec, W)

    rng = random.Random(SEED)
    rows = {"anchor": [], "positive": [], "negative": []}

    def add_triplet(qtext, gold, candidates):
        neg = rng.choice([p for p in candidates[:30] if p != gold])
        rows["anchor"].append(Q_PREFIX + qtext)
        rows["positive"].append(P_PREFIX + D["id2text"][gold])
        rows["negative"].append(P_PREFIX + D["id2text"][neg])

    for q in D["train_part"]:
        add_triplet(query_text(q), q["item_id"], bm25_train[q["query_id"]])
    for item_id, t in zip(syn_ids, syn_texts):
        add_triplet(t, item_id, bm25_syn[item_id])
    ds = Dataset.from_dict(rows).shuffle(seed=SEED)
    train_bi_encoder(E5_BASE, ds, "e5_syn_ckpt", "e5_large_syn", lr=2e-5)


def dense_with_reviews(D, model_name, run_name, emb_name=None):
    """Score = cos(q, metadata) + BETA * cos(q, reviews of the product); returns the test top-1000.

    Product-side reviews: the real reviews of the training query for training products,
    the synthetic reviews otherwise; products with neither keep their metadata vector.
    """
    if exists(run_name) and (emb_name is None or exists(emb_name)):
        return read_json(run_name)
    log(f"Dense retrieval with review vectors ({model_name})")
    model = load_bi_encoder(model_name)
    doc_embs = encode(model, [P_PREFIX + t for t in D["doc_texts"]])
    if emb_name:
        torch.save(doc_embs.cpu(), OUT_DIR / emb_name)
    real_text = {q["item_id"]: query_text(q) for q in D["train"]}
    syn_text = {i: " ".join(clean_text(r) for r in revs) for i, revs in D["synthetic"].items()}
    rev_texts = [real_text.get(i) or syn_text.get(i) or "" for i in D["doc_ids"]]
    rev_embs = encode(model, [Q_PREFIX + t for t in rev_texts]).clone()
    qt = encode(model, [Q_PREFIX + query_text(q) for q in D["test"]])
    mask = torch.tensor([bool(t) for t in rev_texts], device=rev_embs.device)
    rev_embs[~mask] = doc_embs[~mask].to(rev_embs.dtype)

    M, R = doc_embs.to(qt.dtype), rev_embs.to(qt.dtype)
    run = {}
    for s in range(0, len(D["test"]), 512):
        scores = qt[s:s + 512] @ M.T + BETA * (qt[s:s + 512] @ R.T)
        top = torch.topk(scores, k=1000, dim=1).indices.cpu().numpy()
        for q, row in zip(D["test"][s:s + 512], top):
            run[q["query_id"]] = [D["doc_ids"][i] for i in row]
    save_json(run, run_name)
    free_gpu(model, doc_embs, rev_embs, qt, M, R)
    return run


# ----------------------------------------------------------------------------- cross-encoder (ELECTRA)
class ShortTexts:
    """Compressed cross-encoder input: 5 reviews x 50 tokens joined with ' | ' + 250 product tokens."""

    def __init__(self, D):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(CE_BASE)
        self.product = dict(zip(D["doc_ids"], self.cut(D["doc_texts"], PRODUCT_TOK)))
        self.query = {}

    def cut(self, texts, n):
        ids = self.tok(texts, add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
        return self.tok.batch_decode(ids)

    def add_queries(self, queries):
        flat = [clean_text(r["text"]) for q in queries for r in q["reviews"]]
        cut, i = self.cut(flat, REVIEW_TOK), 0
        for q in queries:
            n = len(q["reviews"])
            self.query[q["query_id"]] = " | ".join(cut[i:i + n])
            i += n


def step_train_electra(D):
    """ELECTRA cross-encoder, ListNet with a one-hot target: gold + 4 dense + 3 BM25 negatives per query."""
    if (OUT_DIR / "ce_electra_ft").exists():
        return
    log("Fine-tuning the ELECTRA cross-encoder")
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import ListNetLoss
    dense_train = read_json("e5_ft_train_top30.json")
    bm25_train = read_json("bm25_train_top50.json")
    st = ShortTexts(D)
    st.add_queries(D["train_part"])

    rng = random.Random(SEED)
    rows = {"query": [], "docs": [], "labels": []}
    for q in D["train_part"]:
        gold, qid = q["item_id"], q["query_id"]
        negs = rng.sample([p for p in dense_train[qid] if p != gold], 4)
        negs += rng.sample([p for p in bm25_train[qid][:30] if p != gold and p not in negs], 3)
        rows["query"].append(st.query[qid])
        rows["docs"].append([st.product[p] for p in [gold] + negs])
        rows["labels"].append([20.0] + [0.0] * len(negs))     # label 20: one-hot target after ListNet's softmax
    ds = Dataset.from_dict(rows).shuffle(seed=SEED)

    seed_everything()
    ce = CrossEncoder(CE_BASE, num_labels=1, max_length=512, device=DEVICE)
    args = CrossEncoderTrainingArguments(
        output_dir=str(OUT_DIR / "ce_electra_ckpt"), num_train_epochs=2,
        per_device_train_batch_size=8, learning_rate=2e-5, warmup_ratio=0.1, fp16=True,
        logging_steps=100, save_strategy="no", report_to="none", seed=SEED)
    CrossEncoderTrainer(model=ce, args=args, train_dataset=ds, loss=ListNetLoss(ce)).train()
    ce.save(str(OUT_DIR / "ce_electra_ft"))
    free_gpu(ce)


def rerank(D, first, run_name):
    """Rescore the top-DEPTH candidates of each test query with the fine-tuned ELECTRA."""
    if exists(run_name):
        return read_json(run_name)
    log(f"ELECTRA reranking of the top-{DEPTH} ({run_name})")
    from sentence_transformers.cross_encoder import CrossEncoder
    st = ShortTexts(D)
    st.add_queries(D["test"])
    ce = CrossEncoder(str(OUT_DIR / "ce_electra_ft"), num_labels=1, max_length=512, device=DEVICE)
    pairs = [(st.query[q["query_id"]], st.product[pid]) for q in D["test"] for pid in first[q["query_id"]][:DEPTH]]
    with torch.autocast("cuda", dtype=torch.float16):
        scores = ce.predict(pairs, batch_size=64, show_progress_bar=True)
    run, j = {}, 0
    for q in D["test"]:
        cands = first[q["query_id"]][:DEPTH]
        s = scores[j:j + len(cands)]
        j += len(cands)
        run[q["query_id"]] = [cands[k] for k in np.argsort(-s)] + first[q["query_id"]][DEPTH:]
    save_json(run, run_name)
    free_gpu(ce)
    return run


# ----------------------------------------------------------------------------- self-training
def step_pseudo_labels(D):
    """Confident test predictions of E5-syn (max softmax >= TAU over the top-100), kept only if the
    top-1 product agrees with the full pipeline (E5-syn first stage + ELECTRA, final weight 0.5)."""
    if exists("pseudo_labels_test.json"):
        return read_json("pseudo_labels_test.json")
    bm25x = read_json("bm25_syn_real_test_top1000.json")
    dense = dense_with_reviews(D, "e5_large_syn", "e5_syn_rev0.3_test_top1000.json", "e5_large_syn_doc_embs.pt")
    first = weighted_rrf([dense, bm25x], [1.0, W_BM25])
    save_json(first, "first_stage_syn_test_top100.json")
    electra = rerank(D, first, "ce_electra_syn_test_run.json")
    final = weighted_rrf([first, electra], [1.0, 0.5])

    log("Pseudo-labels on the test queries")
    model = load_bi_encoder("e5_large_syn")
    doc_embs = torch.load(OUT_DIR / "e5_large_syn_doc_embs.pt").to(DEVICE)
    qv = encode(model, [Q_PREFIX + query_text(q) for q in D["test"]])
    pseudo = []
    for s in range(0, len(D["test"]), 512):
        sims = qv[s:s + 512] @ doc_embs.T.to(qv.dtype)
        val_k, idx = torch.topk(sims.float(), k=100, dim=1)
        probs = torch.softmax(20.0 * val_k, dim=1)[:, 0].cpu().numpy()     # scale 20 = training scale
        for q, row, p in zip(D["test"][s:s + 512], idx.cpu().numpy(), probs):
            top1 = D["doc_ids"][row[0]]
            if p >= TAU and final[q["query_id"]][0] == top1:
                pseudo.append({"query_id": q["query_id"], "item_id": top1, "confidence": float(p)})
    save_json(pseudo, "pseudo_labels_test.json")
    print(f"{len(pseudo)} pseudo-labels ({len(pseudo) / len(D['test']):.1%} of the test queries)")
    free_gpu(model, doc_embs, qv)
    return pseudo


def step_self_training(D):
    """Continue training E5-syn one epoch (lr 1e-5) on real + 8,000 synthetic + pseudo-labeled test queries."""
    if (OUT_DIR / "e5_large_ssl").exists():
        return
    pseudo = step_pseudo_labels(D)
    log("Self-training of E5")
    from datasets import Dataset
    bm25_train = read_json("bm25_train_top50.json")
    bm25_base_test = read_json("bm25_base_test_top1000.json")
    test_by_id = {q["query_id"]: q for q in D["test"]}

    rng = random.Random(SEED)
    syn_ids = rng.sample(sorted(D["synthetic"]), N_SYN_SSL)
    syn_texts = [" ".join(clean_text(r) for r in D["synthetic"][i]) for i in syn_ids]
    vec, W = fit_bm25(D["doc_texts"])
    bm25_syn = dict(zip(syn_ids, bm25_search(syn_texts, vec, W, D["doc_ids"], topk=30)))
    free_gpu(vec, W)

    rows = {"anchor": [], "positive": [], "negative": []}

    def add_triplet(qtext, gold, candidates):
        neg = rng.choice([p for p in candidates[:30] if p != gold])
        rows["anchor"].append(Q_PREFIX + qtext)
        rows["positive"].append(P_PREFIX + D["id2text"][gold])
        rows["negative"].append(P_PREFIX + D["id2text"][neg])

    for q in D["train_part"]:
        add_triplet(query_text(q), q["item_id"], bm25_train[q["query_id"]])
    for item_id, t in zip(syn_ids, syn_texts):
        add_triplet(t, item_id, bm25_syn[item_id])
    for p in pseudo:
        add_triplet(query_text(test_by_id[p["query_id"]]), p["item_id"], bm25_base_test[p["query_id"]])
    ds = Dataset.from_dict(rows).shuffle(seed=SEED)
    print(len(ds), "triplets")
    train_bi_encoder(str(OUT_DIR / "e5_large_syn"), ds, "e5_ssl_ckpt", "e5_large_ssl", lr=1e-5)


# ----------------------------------------------------------------------------- download (inference mode)
def download_models():
    import gdown
    for name, file_id in GDRIVE_IDS.items():
        if (OUT_DIR / name).exists():
            continue
        log(f"Downloading {name} from Google Drive")
        zip_path = OUT_DIR / f"{name}.zip"
        gdown.download(id=file_id, output=str(zip_path), quiet=False)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(OUT_DIR)                # the zip contains the folder <name>/
        zip_path.unlink()
        assert (OUT_DIR / name).exists(), f"{name} not found after extraction"


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inference", action="store_true",
                        help="download our trained models instead of training them")
    args = parser.parse_args()

    seed_everything()
    OUT_DIR.mkdir(exist_ok=True)
    D = load_data()

    if args.inference:
        download_models()
    else:
        step_bm25_base(D)
        step_e5_ft(D)
        step_e5_ft_train_top30(D)
        step_train_electra(D)
        step_e5_syn(D)
        step_bm25_expanded(D)
        step_self_training(D)

    # Final prediction: E5-SSL (+ review vectors) and expanded BM25 -> RRF -> ELECTRA -> RRF
    step_bm25_expanded(D)
    bm25x = read_json("bm25_syn_real_test_top1000.json")
    dense = dense_with_reviews(D, "e5_large_ssl", "e5_ssl_rev0.3_test_top1000.json")
    first = weighted_rrf([dense, bm25x], [1.0, W_BM25])
    save_json(first, "first_stage_ssl_test_top100.json")
    electra = rerank(D, first, "ce_electra_ssl_test_run.json")
    final = weighted_rrf([first, electra], [1.0, W_CE_FINAL])
    write_submission(final, D["test"], OUT_DIR / f"{STUDENT_ID}_final.csv")


if __name__ == "__main__":
    main()
