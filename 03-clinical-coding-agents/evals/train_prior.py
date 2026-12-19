"""Train the TF-IDF + logistic-regression prior on the MIMIC-IV train split (needs credentialed access).

  python -m evals.train_prior --top 50      # writes data/processed/tfidf_prior.pkl (git-ignored)

Then run evals with --prior tfidf. The prior only gates the cascade and the coverage check; it never
finalizes a code on its own.
"""
import argparse
from pathlib import Path

from ccoder.agents.prior import TfidfPrior
from ccoder.mimic import iter_discharge

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    texts, labels = [], []
    for it in iter_discharge("train", limit=a.limit):
        texts.append(it["note"].text)
        labels.append(it["gold"])
    codes = TfidfPrior.train(texts, labels, a.top, ROOT / "data/processed/tfidf_prior.pkl")
    print(f"trained on {len(texts)} admissions, {len(codes)} codes")


if __name__ == "__main__":
    main()
