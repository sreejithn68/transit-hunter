"""
train_judge.py — (re)train the Judge and publish it only if it does better.

    python -m pipeline.train_judge                # uses results/*/all_signals.csv.gz,
                                                  # training/*.csv.gz, feedback/verdicts.csv

1. Collect every analysed signal that has the raw check numbers (f_* columns).
2. Label the ones whose answer is known:
     planet   = TOI dispositioned CP/KP by the TESS follow-up working group, or a
                confirmed planet in the NASA Exoplanet Archive, at the same period;
     impostor = TOI dispositioned FP (false positive) or FA (false alarm);
     plus your own verdicts from the app (feedback/verdicts.csv), which win.
   Undecided TOIs (PC/APC) and everything else stay unlabelled.
3. Split by STAR, fixed forever by a hash of the TIC ID: 1 in 4 stars is the
   test set, never trained on. (Splitting by signal would let a star's other
   signals leak the answer.)
4. Train gradient-boosted trees on the rest.
5. Score the new model AND the currently published one on today's test set.
   Publish the new one only if it ranks better (average precision), or if
   nothing is published yet. Always log the attempt in models/history.csv.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judge  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
NASA_TAP = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
            "select+tic_id,pl_orbper+from+pscomppars+where+tic_id+is+not+null")
RATIOS = (1.0, 2.0, 0.5)          # same period, or off by a factor of two
TOL = 0.01
MIN_PER_CLASS = 40                # don't publish a model trained on less
IMPROVE_BY = 0.002                # average-precision margin needed to replace


def is_test(tic) -> bool:
    return zlib.crc32(str(int(tic)).encode()) % 4 == 0


def load_signals(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False)
        if "f_n_fail" not in d:            # produced before the Judge existed
            continue
        d = d[(d.get("status", "ok") == "ok") & d.period.notna() & d.f_n_fail.notna()]
        frames.append(d.assign(source=os.path.relpath(p, ROOT)))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d["pkey"] = d.period.round(3)
    # the same signal seen in several runs: keep the newest analysis
    return d.sort_values("sector").drop_duplicates(["tic", "pkey"], keep="last")


def load_answers() -> pd.DataFrame:
    """tic, period, label (1 planet / 0 impostor), why."""
    import requests
    parts = []
    toi = pd.read_csv(io.StringIO(requests.get(TOI_URL, timeout=300).text), low_memory=False)
    disp = toi["TFOPWG Disposition"].fillna("")
    lab = disp.map({"CP": 1, "KP": 1, "FP": 0, "FA": 0})
    keep = lab.notna()
    parts.append(pd.DataFrame({"tic": toi.loc[keep, "TIC ID"].astype(int),
                               "period": pd.to_numeric(toi.loc[keep, "Period (days)"], errors="coerce"),
                               "label": lab[keep].astype(int),
                               "why": "TOI " + disp[keep]}))
    try:
        n = pd.read_csv(io.StringIO(requests.get(NASA_TAP, timeout=300).text))
        tic = n.tic_id.astype(str).str.extract(r"(\d+)")[0].astype(float)
        parts.append(pd.DataFrame({"tic": tic, "period": n.pl_orbper, "label": 1,
                                   "why": "NASA confirmed"}).dropna())
    except Exception as e:                  # TOI labels alone are enough
        print(f"NASA archive unavailable ({e}); using TOI labels only")
    a = pd.concat(parts, ignore_index=True).dropna(subset=["period"])
    a["tic"] = a.tic.astype(int)
    return a


def attach_labels(sig: pd.DataFrame, ans: pd.DataFrame) -> pd.DataFrame:
    m = sig.reset_index().merge(ans, on="tic", suffixes=("", "_known"))
    r = m.period / m.period_known
    m = m[np.any([np.abs(r / k - 1) < TOL for k in RATIOS], axis=0)]
    # a signal matching both a planet and an impostor on the same star: ambiguous
    g = m.groupby("index").label.agg(["min", "max"])
    ok = g.index[g["min"] == g["max"]]
    lab = m[m["index"].isin(ok)].drop_duplicates("index").set_index("index")
    out = sig.copy()
    out["label"] = lab.label
    out["why"] = lab.why
    return out


def add_feedback(sig: pd.DataFrame, path: str) -> pd.DataFrame:
    """App verdicts: rows carry their own model inputs; they override catalogue labels."""
    if not os.path.exists(path):
        return sig
    fb = pd.read_csv(path)
    fb = fb[fb.verdict.isin(["planet", "impostor"]) & fb.tic.notna()].copy()
    fb["tic"] = fb.tic.astype(int)
    if fb.empty:
        return sig
    fb["label"] = (fb.verdict == "planet").astype(int)
    fb["why"] = "your verdict"
    fb["pkey"] = fb.period.round(3)
    fb = fb.sort_values("given_at").drop_duplicates(["tic", "pkey"], keep="last")
    sig = sig[~sig.set_index(["tic", "pkey"]).index.isin(fb.set_index(["tic", "pkey"]).index)]
    return pd.concat([sig, fb], ignore_index=True)


def metrics(y, p, hand=None) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {"n": int(len(y)), "planets": int(y.sum()),
           "roc_auc": float(roc_auc_score(y, p)), "avg_precision": float(average_precision_score(y, p))}
    pred = p >= 0.5
    tp = int((pred & (y == 1)).sum())
    out["precision_at_50"] = tp / max(int(pred.sum()), 1)
    out["recall_at_50"] = tp / max(int(y.sum()), 1)
    if hand is not None:                     # the hand-set rules, for comparison
        tp = int((hand & (y == 1)).sum())
        out["rules_precision"] = tp / max(int(hand.sum()), 1)
        out["rules_recall"] = tp / max(int(y.sum()), 1)
    return out


def train(X: pd.DataFrame, y: np.ndarray, seed: int = 0):
    m = judge.Model(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, class_weight="balanced", early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=30, random_state=seed)
    return m.fit(X, y)


def importances(model, X, y, seed=0) -> list[tuple[str, float]]:
    from sklearn.inspection import permutation_importance
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _Wrap(ClassifierMixin, BaseEstimator):     # sklearn wants an estimator
        classes_ = np.array([0, 1])

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return model.predict_proba(pd.DataFrame(X, columns=cols))

    cols = list(X.columns)
    r = permutation_importance(_Wrap(), X, y, scoring="average_precision", n_repeats=5,
                               random_state=seed)
    imp = sorted(zip(X.columns, r.importances_mean), key=lambda t: -t[1])
    return [(judge.LABELS.get(c, c), round(float(v), 4)) for c, v in imp if v > 0][:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", nargs="*", help="signal tables (default: results/*/all_signals"
                                                 ".csv.gz and training/*.csv.gz)")
    ap.add_argument("--feedback", default=os.path.join(ROOT, "feedback", "verdicts.csv"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--answers", help="pre-downloaded answers CSV (tic,period,label,why)")
    ap.add_argument("--write-targets", metavar="CSV",
                    help="just write the TIC IDs of every settled TOI (for the one-off "
                         "training-set search) and exit")
    a = ap.parse_args()
    if a.write_targets:
        ans = load_answers()
        ans[ans.why.str.startswith("TOI")][["tic"]].drop_duplicates().to_csv(a.write_targets, index=False)
        print(f"{ans[ans.why.str.startswith('TOI')].tic.nunique()} settled TOI stars")
        return

    paths = a.signals or (sorted(glob.glob(os.path.join(ROOT, "results", "s*", "all_signals.csv.gz")))
                          + sorted(glob.glob(os.path.join(ROOT, "training", "*.csv.gz"))))
    sig = load_signals(paths)
    if sig.empty:
        print("no signals with check numbers yet — nothing to learn from")
        return
    ans = pd.read_csv(a.answers) if a.answers else load_answers()
    sig = add_feedback(attach_labels(sig, ans), a.feedback)
    lab = sig[sig.label.notna()].copy()
    lab["label"] = lab.label.astype(int)
    lab["test"] = lab.tic.map(is_test)
    tr, te = lab[~lab.test], lab[lab.test]
    counts = {"train_planets": int(tr.label.sum()), "train_impostors": int((tr.label == 0).sum()),
              "test_planets": int(te.label.sum()), "test_impostors": int((te.label == 0).sum())}
    print(f"{len(sig)} signals, {len(lab)} labelled: {counts}")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(a.models, exist_ok=True)
    hist_path = os.path.join(a.models, "history.csv")

    def log(decision, new=None, old=None):
        row = {"at": now, "decision": decision, **counts,
               "new_avg_precision": new and round(new["avg_precision"], 4),
               "new_roc_auc": new and round(new["roc_auc"], 4),
               "old_avg_precision": old and round(old["avg_precision"], 4)}
        h = pd.read_csv(hist_path) if os.path.exists(hist_path) else pd.DataFrame()
        pd.concat([h, pd.DataFrame([row])], ignore_index=True).to_csv(hist_path, index=False)
        print(json.dumps(row, indent=2))

    if min(counts.values()) < MIN_PER_CLASS:
        log(f"not enough labelled examples yet (need {MIN_PER_CLASS} of each, in train and test)")
        return

    Xtr, Xte = judge.matrix(tr), judge.matrix(te)
    model = train(Xtr, tr.label.values)
    hand = (te.vetting == "planet-like").values if "vetting" in te else None
    new = metrics(te.label.values, model.predict_proba(Xte)[:, 1], hand)

    current = judge.load(os.path.join(a.models, "judge.joblib"))
    old = None
    if current is not None:
        try:
            old = metrics(te.label.values, current.score(te))
        except Exception as e:
            print(f"published model unusable ({e}); replacing it")
    if old is not None and new["avg_precision"] < old["avg_precision"] + IMPROVE_BY:
        log("kept the published model (new one was not better on unseen stars)", new, old)
        return

    import joblib
    joblib.dump(model, os.path.join(a.models, "judge.joblib"))
    import sklearn
    report = {"trained_at": now, "sklearn": sklearn.__version__, "inputs": list(judge.INPUTS),
              "n_train": int(len(tr)), "n_test": int(len(te)), **counts,
              "test": new, "replaced": old,
              "top_inputs": importances(model, Xte, te.label.values),
              "label_sources": lab.why.value_counts().to_dict()}
    with open(os.path.join(a.models, "judge_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    log("published new model", new, old)


if __name__ == "__main__":
    main()
