"""
rescore.py — re-analyse a sector's candidates with the current code: fresh
detection + vetting for each candidate's star, then the Judge's score, then
`clean`, summary.json and the digest are refreshed.

Use it for sectors searched before the Judge existed, or after the checks
change. Novelty and live-lookup columns are kept (rerun pipeline.recheck for
those).

    python -m pipeline.rescore results/s107 --index index.csv.gz

A candidate whose signal is not re-found (period within 1%) keeps its old
numbers, gets no Judge score, and is listed as not re-found.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import judge  # noqa: E402
from pipeline.recheck import refresh  # noqa: E402
from pipeline.run_sector import analyse_star  # noqa: E402

# Everything one analysis produces about a signal: refreshed together, so the
# Judge never sees numbers from two different analyses.
FRESH = ("t0", "duration_h", "depth_ppm", "snr", "sde", "n_transits", "radius_earth",
         "star_radius", "teff", "logg", "tmag", "contamination", "n_sectors", "flags",
         "strength", "vetting") + tuple(k for k in judge.INPUTS if k.startswith("f_"))


def best_match(fresh: pd.DataFrame, tic: int, period: float, t0: float | None):
    """The fresh signal on this star closest in period (within 1%); ties broken
    by transit-time phase agreement."""
    f = fresh[fresh.tic == tic]
    if f.empty:
        return None
    rel = np.abs(f.period / period - 1)
    f = f[rel < 0.01].assign(rel=rel[rel < 0.01])
    if f.empty:
        return None
    if t0 is not None and np.isfinite(t0):
        ph = ((f.t0 - t0) / period) % 1.0
        f = f.assign(phase=np.minimum(ph, 1 - ph)).sort_values(["phase", "rel"])
    else:
        f = f.sort_values("rel")
    return f.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--index", required=True)
    ap.add_argument("--max-sectors", type=int, default=6)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    with open(os.path.join(a.folder, "summary.json")) as f:
        sector = int(json.load(f)["sector"])
    c = pd.read_csv(os.path.join(a.folder, "candidates.csv"))
    j = judge.load()
    if c.empty or j is None:
        print("nothing to do (no candidates or no published Judge)")
        return
    ix = pd.read_csv(a.index)
    ix = ix[ix.tic.isin(c.tic) & (ix.sector <= sector)]

    def urls_for(tic):
        g = ix[ix.tic == tic].sort_values("sector")
        prior = g[(g.sector < sector) & (g.sector >= sector - 14)].tail(a.max_sectors - 1)
        return list(prior.url) + list(g[g.sector == sector].url)

    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(analyse_star, int(t), urls_for(int(t)), sector): int(t)
                for t in sorted(set(c.tic))}
        for fut in as_completed(futs):
            try:
                rows.extend(fut.result())
            except Exception as e:                 # one bad star must not lose the rest
                print(f"TIC {futs[fut]}: {type(e).__name__}: {e}"[:200])
    fresh = pd.DataFrame(rows)
    if len(fresh) and "status" in fresh:
        fresh = fresh[fresh.status == "ok"]

    for k in FRESH:
        if k not in c:
            c[k] = np.nan
    c["flags"] = c["flags"].astype(object)
    if "judge_score" not in c:
        c.insert(c.columns.get_loc("novelty"), "judge_score", np.nan)
    c["judge_score"] = np.nan
    refound = pd.Series(False, index=c.index)
    for i, r in c.iterrows():
        m = best_match(fresh, int(r.tic), float(r.period), r.get("t0"))
        if m is None:
            continue
        refound[i] = True
        c.at[i, "period"] = m.period
        for k in FRESH:
            c.at[i, k] = m.get(k, np.nan)
    if refound.any():
        c.loc[refound, "judge_score"] = j.score(c[refound]).round(3)
    c["refound"] = refound

    print(f"sector {sector}: {int(refound.sum())}/{len(c)} candidates re-found and scored")
    missing = c.loc[~refound, "tic"].astype(int).tolist()
    if missing:
        print("not re-found (old numbers kept, no score):", missing)
    refresh(a.folder, c)


if __name__ == "__main__":
    main()
