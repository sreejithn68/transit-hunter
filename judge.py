"""
judge.py — the learned "how planet-like is this?" score (v6 Judge).

The vetting checks in vetting.py use hand-set thresholds. The Judge instead
LEARNS how much each measured number matters, from past signals whose true
nature is known: TESS candidates that follow-up observers have since confirmed
as planets (TFOPWG CP/KP, or listed as confirmed planets) or proven false
(FP/FA), plus verdicts given in the app.

Model: gradient-boosted decision trees (scikit-learn HistGradientBoosting).
It handles missing numbers (a check that couldn't run) natively.

Ground rules:
  * The score is shown NEXT TO the checks. It never overrides a failed check.
  * It is only published if, on stars it never trained on, it ranks planets
    above impostors better than the model it would replace
    (pipeline/train_judge.py).
  * It learns what TESS follow-up could tell apart. Impostors only exposed by
    spectroscopy look like planets to it too.

This module is pure (no Streamlit): load the model and score rows.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vetting import FEATURES as CHECK_FEATURES

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "judge.joblib")
REPORT_PATH = os.path.join(HERE, "models", "judge_report.json")

# Signal and star numbers, then the raw check numbers (columns f_<name>).
SIGNAL_INPUTS = ("period", "duration_h", "depth_ppm", "snr", "sde", "n_transits",
                 "radius_earth", "star_radius", "teff", "logg", "tmag", "n_sectors")
INPUTS = SIGNAL_INPUTS + tuple(f"f_{k}" for k in CHECK_FEATURES)

# Plain-English names for the report / app.
LABELS = {
    "period": "orbit length", "duration_h": "dip duration", "depth_ppm": "dip depth",
    "snr": "signal strength (SNR)", "sde": "periodogram peak (SDE)",
    "n_transits": "number of dips", "radius_earth": "implied size",
    "star_radius": "star size", "teff": "star temperature", "logg": "star gravity",
    "tmag": "star brightness", "n_sectors": "sectors of data",
    "f_odd_even_sigma": "odd/even difference (σ)", "f_odd_even_rel": "odd/even difference (%)",
    "f_secondary_snr": "dip half an orbit later (σ)",
    "f_secondary_ratio": "dip half an orbit later (size)",
    "f_harmonic_dll": "transit vs. stellar wave", "f_half_depth_ratio": "signal at half the period",
    "f_ingress_frac": "V-shape (ingress fraction)", "f_rp_rjup": "size in Jupiters",
    "f_duration_ratio": "duration vs. longest possible", "f_twin_ratio": "matching second dip",
    "f_orbit_offset": "distance from TESS orbit period", "f_gap_frac": "dips beside data gaps",
    "f_centroid_offset": "image shift (source offset)", "f_centroid_sigma": "image shift (σ)",
    "f_contamination": "light from neighbours", "f_n_fail": "checks failed",
    "f_n_warn": "checks warned",
}


def inputs_from(signal, report, star=None, tmag=None, n_sectors=None) -> dict:
    """Model inputs for one signal analysed in the app (same columns the
    sector pipeline writes)."""
    star = star or getattr(report, "star", None)
    row = {"period": signal.period, "duration_h": signal.duration * 24,
           "depth_ppm": signal.depth_ppm, "snr": signal.snr, "sde": signal.sde,
           "n_transits": signal.n_transits, "radius_earth": report.radius_earth,
           "star_radius": getattr(star, "radius", None), "teff": getattr(star, "teff", None),
           "logg": getattr(star, "logg", None), "tmag": tmag, "n_sectors": n_sectors}
    row.update({f"f_{k}": v for k, v in report.features.items()})
    return row


def matrix(rows) -> pd.DataFrame:
    """Rows (DataFrame or list of dicts) → numeric model matrix, columns INPUTS."""
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    out = pd.DataFrame(index=df.index)
    for c in INPUTS:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return out.astype(float)


class Model:
    """Gradient-boosted trees that ignore input columns with nothing to learn
    from (all missing, or one value everywhere — e.g. no centroid data yet)."""

    def __init__(self, **params):
        self.params = params

    def fit(self, X: pd.DataFrame, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.columns_ = [c for c in X.columns if X[c].nunique(dropna=True) >= 2]
        self.trees_ = HistGradientBoostingClassifier(**self.params).fit(X[self.columns_], y)
        return self

    def predict_proba(self, X: pd.DataFrame):
        return self.trees_.predict_proba(X[self.columns_])


@dataclass
class Judge:
    model: object
    report: dict

    def score(self, rows) -> np.ndarray:
        """Probability-like 0–1 'planet-like' score for each row."""
        X = matrix(rows)
        return self.model.predict_proba(X)[:, 1]

    @property
    def summary(self) -> str:
        t = self.report.get("test", {})
        return (f"trained {self.report.get('trained_at', '?')[:10]} on "
                f"{self.report.get('n_train', '?')} labelled signals; on "
                f"{self.report.get('n_test', '?')} held-out signals it ranks a random planet "
                f"above a random impostor {t.get('roc_auc', float('nan')) * 100:.0f}% of the time")


def load(path: str = MODEL_PATH) -> Judge | None:
    """The published model, or None if there isn't one (or it can't be loaded,
    e.g. a scikit-learn version mismatch — the app then simply hides the score)."""
    if not os.path.exists(path):
        return None
    try:
        import joblib
        model = joblib.load(path)
        report = {}
        rp = os.path.join(os.path.dirname(path), "judge_report.json")
        if os.path.exists(rp):
            with open(rp) as f:
                report = json.load(f)
        return Judge(model, report)
    except Exception:
        return None


def describe(score: float) -> str:
    if score >= 0.8:
        return "looks like the confirmed planets it learned from"
    if score >= 0.5:
        return "leans planet, but resembles some impostors"
    if score >= 0.2:
        return "leans impostor"
    return "looks like the proven impostors it learned from"
