"""BM25 retrieval with sparse matrices (moved from notebook 02_bm25.ipynb)."""

import re

import nltk
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

nltk.download("stopwords", quiet=True)   # needed once on a new machine
from nltk.corpus import stopwords

EN_STOP = set(stopwords.words("english"))


def tokenize(text):
    # lowercase, keep alphanumeric tokens, remove stopwords
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in EN_STOP]


def build_bm25_matrix(tf_matrix, k1=2.0, b=1.0):
    """Return a sparse matrix W where W[d, t] = BM25 contribution of word t in product d."""
    tf = tf_matrix.tocsr().astype(np.float32)
    N = tf.shape[0]                                       # number of products

    # df: in how many products does each word appear?
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1)

    # |d|: length of each product (total number of tokens), and the average length
    doc_len = np.asarray(tf.sum(axis=1)).ravel()
    avgdl = doc_len.mean()

    # Length normalization term of each product: k1 * (1 - b + b * |d| / avgdl)
    norm = k1 * (1 - b + b * doc_len / avgdl)

    # Apply the formula to every nonzero (product, word) entry at once
    rows = np.repeat(np.arange(N), np.diff(tf.indptr))   # product index of each nonzero entry
    tf_vals = tf.data                                     # tf value of each nonzero entry
    weights = tf_vals * (k1 + 1) / (tf_vals + norm[rows]) * idf[tf.indices]

    return sp.csr_matrix((weights, tf.indices, tf.indptr), shape=tf.shape)


def fit_bm25(doc_texts, k1=2.0, b=1.0):
    """Learn the vocabulary on the products and return (vectorizer, BM25 matrix)."""
    vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    tf_matrix = vectorizer.fit_transform(doc_texts)
    return vectorizer, build_bm25_matrix(tf_matrix, k1=k1, b=b)


def bm25_search(query_texts, vectorizer, W, doc_ids, topk=1000, batch_size=500):
    """Return, for each query, the list of the top-k product ids (best first)."""
    # Count the words of each query, using the vocabulary learned on the products
    Q = vectorizer.transform(query_texts)    # [n_queries, V]
    WT = W.T.tocsr()                         # [V, N_docs]

    results = []
    for start in tqdm(range(0, Q.shape[0], batch_size)):
        Q_batch = Q[start:start + batch_size]
        scores = (Q_batch @ WT).toarray()    # [batch, N_docs] dense scores

        # Top-k indices per query, without sorting all 50,000 scores
        top = np.argpartition(-scores, topk, axis=1)[:, :topk]
        for i in range(scores.shape[0]):
            idx = top[i][np.argsort(-scores[i, top[i]])]   # sort the k candidates, best first
            results.append([doc_ids[j] for j in idx])
    return results
