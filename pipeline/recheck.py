"""
recheck.py — rerun the live SIMBAD / Gaia DR3 / VSX lookups for a sector's
candidates whose lookups failed or never ran, then refresh `clean`,
summary.json and the digest's warning line.

    python -m pipeline.recheck results/s107
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.novelty import Novelty, deep_checks  # noqa: E402

SERVICES = ("SIMBAD", "Gaia DR3", "VSX")


def _split(v) -> list[str]:
    return [x for x in str(v).split(" | ") if x] if pd.notna(v) else []


def main(folder: str):
    path = os.path.join(folder, "candidates.csv")
    c = pd.read_csv(path)
    if c.empty:
        print("no candidates")
        return
    # rows needing work: a lookup that failed, or (first recheck) every row,
    # since the merge step only looks up the first MAX_DEEP candidates
    if "deep_checked" in c:
        todo = [i for i in c.index
                if any(u.split(" (")[0] in SERVICES for u in _split(c.at[i, "unchecked"]))]
    else:
        todo = list(c.index)
    print(f"rechecking {len(todo)} candidate(s)")

    def run(i):
        nov = Novelty(status=c.at[i, "novelty"])
        prev = [b for b in _split(c.at[i, "binary_flags"])
                if not b.startswith(("SIMBAD", "Gaia DR3", "VSX"))]
        deep_checks(nov, float(c.at[i, "ra"]), float(c.at[i, "dec"]))
        other = [u for u in _split(c.at[i, "unchecked"]) if u.split(" (")[0] not in SERVICES]
        return i, prev + nov.flags, other + nov.unchecked

    with ThreadPoolExecutor(4) as ex:
        for i, flags, unc in ex.map(run, todo):
            c.at[i, "binary_flags"] = " | ".join(flags)
            c.at[i, "unchecked"] = " | ".join(unc)
    c["deep_checked"] = True
    warned = c["flags"].fillna("").astype(str).str.contains("warn:")
    c["clean"] = (c.binary_flags.fillna("") == "") & ~warned
    c = c.sort_values(["clean", "novelty", "snr"], ascending=[False, False, False])
    c.to_csv(path, index=False)

    sp = os.path.join(folder, "summary.json")
    s = json.load(open(sp))
    s["clean_candidates"] = int(c.clean.sum())
    json.dump(s, open(sp, "w"), indent=2)

    n_unc = int((c.unchecked.fillna("") != "").sum())
    dp = os.path.join(folder, "digest.md")
    if os.path.exists(dp):
        lines = [l for l in open(dp).read().splitlines()
                 if not l.startswith("⚠️ Live lookups") and not l.startswith("All live lookups")]
        note = (f"⚠️ Live lookups still unanswered for {n_unc} candidate(s) — recheck before trusting 'clean'."
                if n_unc else "All live lookups (SIMBAD, Gaia DR3, VSX) answered for every candidate.")
        out, done = [], False
        for l in lines:
            if l.startswith("# "):
                l = f"# 🪐 Sector {s['sector']}: {s['clean_candidates']} clean candidate(s)"
            if l.startswith("Searched "):
                l = l.split("**")[0] + f"**{s['clean_candidates']} clean**."
                out += [l, note]
                done = True
                continue
            out.append(l)
        open(dp, "w").write("\n".join(out) + "\n")
    print(json.dumps(s, indent=2), f"\nstill unchecked: {n_unc}")


if __name__ == "__main__":
    main(sys.argv[1])
