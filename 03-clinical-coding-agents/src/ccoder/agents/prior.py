"""Classifier prior (optional): note-level top-k codes with a probability. Two implementations.

- LexicalPrior: no training. Matches each sentence against the ICD-10-CM index (BM25) and turns the best
  score into a pseudo-probability with a logistic curve. Works offline on any note; weak but cheap.
- TfidfPrior: TF-IDF + one-vs-rest logistic regression over the most frequent codes, trained on the MIMIC-IV
  train split (`python -m evals.train_prior`). This is the standard baseline in the MIMIC coding literature.

Either one is only a *prior*: the Supervisor fast-tracks a code only when it is also grounded in a finding,
and the Coverage check uses it to ask "did we miss anything the prior was sure about?".
"""
from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import Dict, List, Sequence

from ..icd import ICD10CM, norm
from ..schema import PriorCode

SENT = re.compile(r"(?<=[.;:\n])\s+")


class LexicalPrior:
    name = "lexical-index"

    def __init__(self, icd: ICD10CM, mid: float = 18.0, scale: float = 4.0, k: int = 15):
        self.icd, self.mid, self.scale, self.k = icd, mid, scale, k

    def predict(self, text: str) -> List[PriorCode]:
        best: Dict[str, PriorCode] = {}
        for sent in SENT.split(text):
            if len(sent.split()) < 2:
                continue
            for code, score, matched in self.icd.search(sent[:300], k=2):
                if not self.icd.is_billable(code)[0]:
                    continue
                p = 1 / (1 + math.exp(-(score - self.mid) / self.scale))
                if code not in best or p > best[code].prob:
                    best[code] = PriorCode(code, round(p, 3), matched)
        return sorted(best.values(), key=lambda x: -x.prob)[: self.k]


class TfidfPrior:
    name = "tfidf-logreg"

    def __init__(self, model_path: Path, k: int = 15):
        with open(model_path, "rb") as f:
            self.vec, self.clf, self.codes = pickle.load(f)
        self.k = k

    @staticmethod
    def train(texts: Sequence[str], labels: Sequence[Sequence[str]], top_n: int, out: Path, n_jobs: int = -1) -> List[str]:
        from collections import Counter

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.preprocessing import MultiLabelBinarizer

        freq = Counter(norm(c) for ls in labels for c in set(ls))
        codes = [c for c, _ in freq.most_common(top_n)]
        mlb = MultiLabelBinarizer(classes=codes)
        y = mlb.fit_transform([[norm(c) for c in ls if norm(c) in set(codes)] for ls in labels])
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
        X = vec.fit_transform(texts)
        clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4.0, class_weight="balanced"), n_jobs=n_jobs)
        clf.fit(X, y)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            pickle.dump((vec, clf, codes), f)
        return codes

    def predict(self, text: str) -> List[PriorCode]:
        probs = self.clf.predict_proba(self.vec.transform([text]))[0]
        top = sorted(range(len(probs)), key=lambda i: -probs[i])[: self.k]
        return [PriorCode(self.codes[i], round(float(probs[i]), 3), "tfidf") for i in top]
