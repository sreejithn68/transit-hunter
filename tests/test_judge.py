"""The Judge: features are recorded, the split is stable, and a model is only
published when it beats the current one on unseen stars."""
import json

import numpy as np
import pandas as pd

import judge
from detection import search
from pipeline import train_judge
from synthetic import make_lightcurve
from vetting import FEATURES, Star, vet


def test_vet_records_features():
    t, f = make_lightcurve(baseline=27, seed=9, period=3.5, depth=2e-3, duration=0.12)
    out = search(t, f, max_planets=1)
    s = out.signals[0]
    rep = vet(*out.isolated(0), s, Star(radius=1.0, mass=1.0), others=out.signals)
    assert set(FEATURES) <= set(rep.features)
    assert rep.features["odd_even_sigma"] < 3
    assert 0 < rep.features["rp_rjup"] < 1
    row = judge.inputs_from(s, rep, Star(radius=1.0, mass=1.0))
    X = judge.matrix([row])
    assert list(X.columns) == list(judge.INPUTS)
    assert X.notna().sum(axis=1).iloc[0] > 15


def test_split_is_by_star_and_stable():
    tics = range(1000, 3000)
    flags = [train_judge.is_test(t) for t in tics]
    assert 0.2 < np.mean(flags) < 0.3
    assert flags == [train_judge.is_test(t) for t in tics]      # same every week


def _fake_signals(n, seed, informative=True):
    """Synthetic labelled table: impostors have big odd/even differences and V-shapes."""
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 2, n)
    noise = rng.normal(size=n)
    d = pd.DataFrame({
        "tic": rng.choice(np.arange(10_000, 10_000 + 5 * n), n, replace=False),
        "sector": 100, "status": "ok", "period": rng.uniform(1, 30, n),
        "snr": rng.uniform(8, 30, n), "vetting": np.where(lab == 1, "planet-like", "suspicious"),
        "f_odd_even_sigma": (np.where(lab == 1, 0.5, 4.0) if informative else 2.0) + noise,
        "f_ingress_frac": np.where(lab == 1, 0.2, 0.5) + 0.1 * noise if informative else 0.3,
        "f_n_fail": 0, "f_n_warn": 0,
    })
    ans = pd.DataFrame({"tic": d.tic, "period": d.period, "label": lab, "why": "TOI test"})
    return d, ans


def _run(tmp_path, d, ans, models):
    sig, a = tmp_path / "sig.csv.gz", tmp_path / "ans.csv"
    d.to_csv(sig, index=False)
    ans.to_csv(a, index=False)
    import sys
    argv = sys.argv
    sys.argv = ["train_judge", "--signals", str(sig), "--answers", str(a),
                "--models", str(models), "--feedback", str(tmp_path / "none.csv")]
    try:
        train_judge.main()
    finally:
        sys.argv = argv
    return pd.read_csv(models / "history.csv")


def test_publishes_only_when_better(tmp_path):
    models = tmp_path / "models"
    d, ans = _fake_signals(800, 1)
    h = _run(tmp_path, d, ans, models)
    assert h.decision.iloc[-1] == "published new model"
    rep = json.loads((models / "judge_report.json").read_text())
    assert rep["test"]["roc_auc"] > 0.9
    j = judge.load(str(models / "judge.joblib"))
    assert j is not None and j.score(d.head(5)).shape == (5,)

    # Same data again: no improvement, so the published model is kept.
    h = _run(tmp_path, d, ans, models)
    assert h.decision.iloc[-1].startswith("kept")


def test_refuses_with_too_few_examples(tmp_path):
    d, ans = _fake_signals(60, 2)
    h = _run(tmp_path, d, ans, tmp_path / "m")
    assert h.decision.iloc[-1].startswith("not enough")
    assert not (tmp_path / "m" / "judge.joblib").exists()


def test_feedback_overrides_catalogue(tmp_path):
    d, ans = _fake_signals(50, 3)
    labelled = train_judge.attach_labels(d.assign(pkey=d.period.round(3)), ans)
    t0, p0 = int(d.tic.iloc[0]), float(d.period.iloc[0])
    fb = pd.DataFrame([{"tic": t0, "period": p0, "verdict": "impostor",
                        "given_at": "2026-12-01T00:00:00Z"}])
    path = tmp_path / "v.csv"
    fb.to_csv(path, index=False)
    out = train_judge.add_feedback(labelled, str(path))
    row = out[(out.tic == t0) & (out.period.round(3) == round(p0, 3))]
    assert len(row) == 1 and row.label.iloc[0] == 0 and row.why.iloc[0] == "your verdict"
