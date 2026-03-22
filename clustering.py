"""
clustering.py — Complaint topic modeling on negative reviews

Primary  : LDA (gensim) — interpretable keyword topics
Fallback : KMeans on TF-IDF (sklearn) — when < MIN_FOR_LDA negatives

Auto-labels each cluster via keyword overlap heuristics.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional

import config
from utils import logger

# ── Stopwords (English + app-review noise) ────────────────
_STOP = {
    "the","a","an","is","it","in","on","at","to","of","and","or","but",
    "for","with","this","that","was","are","be","been","has","have","had",
    "not","no","so","if","as","by","from","up","do","its","my","me","we",
    "i","he","she","they","you","your","our","its","which","when","how",
    "what","who","will","would","could","should","may","just","also","more",
    "most","some","any","all","than","now","here","there","about","after",
    "before","still","too","get","got","can","use","used","even","like",
    "much","well","very","bit","lot","time","good","great","love","bad",
    "ok","okay","app","apps","update","version","phone","android","play",
    "store","google","device","please","thank","thanks","star","stars",
    "rate","rating","review","download","downloaded","using","since",
}

# ── Auto-label heuristics ─────────────────────────────────
_HEURISTICS: list[tuple[set, str]] = [
    ({"crash","crashes","crashing","crashed","freeze","frozen","stuck","hang","force","close","kill","restart","reboot"},
     "App crashes & freezes"),
    ({"slow","lag","lagging","laggy","loading","load","speed","performance","heavy","drain","battery","cpu","memory"},
     "Performance & speed issues"),
    ({"login","signin","sign","account","password","otp","verify","verification","log","auth","access","locked","email","logout"},
     "Login & account issues"),
    ({"payment","pay","paid","charge","money","refund","transaction","purchase","subscription","price","cost","expensive","billing","wallet"},
     "Payment & billing problems"),
    ({"ad","ads","advertisement","popup","pop","banner","intrusive","watch","video","spam","annoying","commercial"},
     "Excessive ads"),
    ({"ui","interface","design","layout","button","screen","display","dark","mode","theme","font","ugly","outdated","confusing","navigation"},
     "UI & design complaints"),
    ({"bug","glitch","error","issue","problem","broken","fix","feature","missing","lose","lost","data","sync","save"},
     "Bugs & broken features"),
    ({"notification","notify","spam","alert","ping","buzz","sound","silent","disturb"},
     "Notification spam"),
    ({"internet","network","wifi","connection","offline","sync","server","down","timeout","connect","502","503"},
     "Connectivity & server issues"),
    ({"support","customer","help","response","reply","contact","team","service","useless","ignore","rude"},
     "Poor customer support"),
    ({"update","new","version","latest","after","since","before","broke","working","used","was"},
     "Broken after update"),
]


def _auto_label(keywords: list[str]) -> str:
    kw = set(keywords)
    best, best_n = "Other complaints", 0
    for hint, label in _HEURISTICS:
        n = len(kw & hint)
        if n > best_n:
            best_n, best = n, label
    return best


# ── Data class ─────────────────────────────────────────────

@dataclass
class ClusterTopic:
    cluster_id:  int
    label:       str
    count:       int
    percentage:  float
    keywords:    list[str]
    examples:    list[str]
    method:      str = "lda"


# ── Preprocessing ──────────────────────────────────────────

def _tokenise(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    out = []
    for t in tokens:
        if len(t) < 3 or t in _STOP or t.isdigit():
            continue
        # Light lemmatisation
        if t.endswith("ing") and len(t) > 6:   t = t[:-3]
        elif t.endswith("ness") and len(t) > 6: t = t[:-4]
        elif t.endswith("ies") and len(t) > 5:  t = t[:-3] + "y"
        elif t.endswith("ed") and len(t) > 5:   t = t[:-2]
        out.append(t)
    return out or ["unknown"]


# ── LDA ────────────────────────────────────────────────────

def _lda(texts: list[str], token_lists: list[list[str]], k: int) -> list[ClusterTopic]:
    try:
        from gensim import corpora
        from gensim.models import LdaModel

        dic    = corpora.Dictionary(token_lists)
        dic.filter_extremes(no_below=2, no_above=0.9, keep_n=5000)
        corpus = [dic.doc2bow(t) for t in token_lists]

        lda = LdaModel(corpus, num_topics=k, id2word=dic,
                       passes=config.LDA_PASSES, iterations=50,
                       random_state=42, alpha="auto")

        assignments = [
            max(lda.get_document_topics(bow, minimum_probability=0.0), key=lambda x: x[1])[0]
            for bow in corpus
        ]

        total    = len(texts)
        clusters = []
        seen: dict[str, int] = {}

        for tid in range(k):
            kws   = [w for w, _ in lda.show_topic(tid, topn=10)]
            label = _auto_label(kws)

            idx   = [i for i, a in enumerate(assignments) if a == tid]
            if not idx:
                continue

            # De-duplicate labels
            if label in seen:
                seen[label] += 1
                label = f"{label} ({seen[label]})"
            else:
                seen[label] = 1

            clusters.append(ClusterTopic(
                cluster_id  = tid,
                label       = label,
                count       = len(idx),
                percentage  = round(len(idx) / total * 100, 1),
                keywords    = kws[:8],
                examples    = [texts[i][:200] for i in idx[:config.MAX_EXAMPLES]],
                method      = "lda",
            ))

        clusters.sort(key=lambda c: c.count, reverse=True)
        logger.info(f"LDA: {len(clusters)} clusters from {total} reviews")
        return clusters

    except Exception as e:
        logger.warning(f"LDA failed ({e}), falling back to KMeans")
        return []


# ── KMeans fallback ────────────────────────────────────────

def _kmeans(texts: list[str], k: int) -> list[ClusterTopic]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans

    vec   = TfidfVectorizer(max_features=3000, stop_words="english",
                             min_df=2, ngram_range=(1, 2))
    X     = vec.fit_transform(texts)
    k     = min(k, len(texts) // 3, 10)
    km    = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbls  = km.fit_predict(X)

    feat  = vec.get_feature_names_out()
    total = len(texts)
    clusters = []

    for cid in range(k):
        top_kws = [feat[i] for i in km.cluster_centers_[cid].argsort()[::-1][:10]]
        idx     = [i for i, l in enumerate(lbls) if l == cid]
        clusters.append(ClusterTopic(
            cluster_id  = cid,
            label       = _auto_label(top_kws),
            count       = len(idx),
            percentage  = round(len(idx) / total * 100, 1),
            keywords    = top_kws[:8],
            examples    = [texts[i][:200] for i in idx[:config.MAX_EXAMPLES]],
            method      = "kmeans",
        ))

    clusters.sort(key=lambda c: c.count, reverse=True)
    logger.info(f"KMeans: {len(clusters)} clusters from {total} reviews")
    return clusters


# ── Main entry point ───────────────────────────────────────

def cluster_complaints(
    reviews:           list,
    sentiment_results: list,
) -> list[ClusterTopic]:
    """
    Filter negative reviews, cluster into complaint topics.
    Returns up to 8 ClusterTopic objects sorted by size.
    """
    result_map = {r.review_id: r for r in sentiment_results}

    neg_texts = [
        rev.text.strip()
        for rev in reviews
        if (
            (result_map.get(rev.review_id) and result_map[rev.review_id].label == "negative")
            or rev.rating <= 2
        )
        and rev.text
        and len(rev.text.strip()) > 10
    ]

    if len(neg_texts) < 5:
        logger.warning("Too few negative reviews to cluster.")
        return []

    logger.info(f"Clustering {len(neg_texts)} negative reviews…")

    token_lists = [_tokenise(t) for t in neg_texts]
    k = min(config.NUM_TOPICS, max(3, len(neg_texts) // 10))

    clusters = []
    if len(neg_texts) >= config.MIN_FOR_LDA:
        clusters = _lda(neg_texts, token_lists, k)

    if not clusters:
        clusters = _kmeans(neg_texts, k)

    return clusters[:8]
