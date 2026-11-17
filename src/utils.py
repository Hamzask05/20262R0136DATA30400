import json
import random
import re
import html

import numpy as np


def set_seed(seed=42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # torch not installed (e.g. BM25-only environment)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clean_text(text):
    """Remove the noise found during data exploration (Q5)."""
    if not text:
        return ""
    text = html.unescape(text)                                   # 1. decode HTML entities (&quot; -> ")
    text = re.sub(r"\[\[VIDEOID:[^\]]*\]\]", " ", text)     # 2. remove [[VIDEOID:...]] placeholders
    text = re.sub(r"<br\s*/?>"," ", text)                  # 3. replace <br />, <br/>, <br> with a space
    text = re.sub(r"\s+", " ", text)                        # 4. collapse multiple spaces / newlines
    return text.strip()                                       # 5. remove leading/trailing spaces


def product_text(p):
    """Concatenate the non-empty catalog fields into one product text."""
    parts = [p.get("title"), p.get("store"), p.get("features"), p.get("description")]
    return clean_text(" ".join(x for x in parts if x))


def query_text(q):
    """Concatenate the 5 cleaned reviews of a query into one text."""
    return " ".join(clean_text(r['text']) for r in q["reviews"])


def recall_at_k(run, gold, k=10):
    """
    run  : dict {query_id: [item_id_1, item_id_2, ...]}  ranked predictions
    gold : dict {query_id: true_item_id}
    Returns the fraction of queries whose true item is in the top-k.
    """
    hits = [1 if gold[qid] in run[qid][:k] else 0 for qid in gold]
    return sum(hits) / len(hits)



def make_val_split(train, n_val=2000, seed=42):
    """Same shuffled split in every notebook: (val, train_part, val_gold)."""
    rng = random.Random(seed)
    train_shuffled = train.copy()
    rng.shuffle(train_shuffled)
    val = train_shuffled[:n_val]
    train_part = train_shuffled[n_val:]
    val_gold = {q["query_id"]: q["item_id"] for q in val}
    return val, train_part, val_gold