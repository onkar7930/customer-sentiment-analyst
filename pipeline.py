
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

STOP = set("""a an the and or but if then else when while for with without to from into onto of in on at by as is are was were be been being this that these those there here it's its
i you he she we they them our your my mine ours yours their theirs me him her it it’s dont don't didn't did not wont won't would wouldn't cant can't cannot should shouldn't could couldn't
about above across after again against all almost alone along already also although always among around because before behind below beneath beside besides between beyond both came can come comes
each either enough few fewer first five four getting give given gives go goes going good had has have having how however just keep kept know known knows last least less made make makes many
might more most much must near need needs never next nine no not nothing now often one only other others our out over own per put rather really said same say says see seen seven several since six so some someone something sometime sometimes still such ten than that that's their them then there there's these they they're thing think third this those though three through till time too under until up upon us use used uses using very via want wants was way we were what what's when where which while who whom whose why will would yet you your you're""".split())

POS = set("""love fast helpful clean great amazing clear easy super good excellent quick""".split())
NEG = set("""crash crashing freezes slow confusing locked confusingly spam noisy irrelevant expensive high costly buggy problem issue fail failing failed broken wait waiting delayed delay""".split())

def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    tokens = [t for t in s.split() if t not in STOP and len(t) > 2]
    return " ".join(tokens)

def sentiment_score(norm: str) -> float:
    toks = norm.split()
    pos = sum(1 for t in toks if t in POS)
    neg = sum(1 for t in toks if t in NEG)
    score = pos - neg
    if len(toks) > 0:
        score = score / (len(toks) ** 0.5)
    return float(score)

def sentiment_label(x: float) -> str:
    if x > 0.3:
        return "pos"
    if x < -0.3:
        return "neg"
    return "neu"

def auto_k(n_rows: int) -> int:
    import math
    return int(min(14, max(6, math.sqrt(n_rows/20))))

def analyze_feedback(df: pd.DataFrame, k: int|None=None):
    assert "text" in df.columns, "CSV must contain a 'text' column."
    data = df.copy()
    data["text"] = data["text"].astype(str).fillna("").str.strip()
    data = data[data["text"].str.len() > 0].copy()
    data["norm_text"] = data["text"].map(normalize_text)
    data["sentiment_score"] = data["norm_text"].map(sentiment_score)
    data["sentiment"] = data["sentiment_score"].map(sentiment_label)

    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=5000, min_df=3)
    X = vectorizer.fit_transform(data["norm_text"])

    if k is None:
        k = auto_k(len(data))

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    data["cluster_id"] = labels

    # name clusters
    terms = np.array(vectorizer.get_feature_names_out())
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]

    def format_theme(words):
        picks = []
        for w in words:
            if re.fullmatch(r"\d+", w): 
                continue
            if len(w) < 3:
                continue
            if w in STOP:
                continue
            picks.append(w)
            if len(picks) == 3:
                break
        return " / ".join(picks) if picks else "misc"

    cluster_names = {}
    for i in range(k):
        top_terms = terms[order_centroids[i, :30]]
        cluster_names[i] = format_theme(top_terms)

    data["theme_name"] = data["cluster_id"].map(cluster_names)

    summary = (
        data.groupby(["cluster_id", "theme_name"], as_index=False)
            .agg(volume=("text", "count"),
                 sentiment_avg=("sentiment_score", "mean"))
            .sort_values("volume", ascending=False)
            .reset_index(drop=True)
    )

    # add example quotes
    examples = {}
    for cid in range(k):
        samp = data[data["cluster_id"] == cid]["text"].head(3).tolist()
        examples[cid] = samp
    summary["example_quotes"] = summary["cluster_id"].map(lambda cid: examples.get(cid, []))

    return summary, data
