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
from pipeline.merge_and_notify import lead_lines, mark_clean  # noqa: E402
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
    refresh(folder, c)


def refresh(folder: str, c: pd.DataFrame) -> pd.DataFrame:
    """After candidates change: recompute `clean`, re-sort, and rewrite
    candidates.csv, summary.json's clean count and the digest (header, lookup
    note and top-candidate lines). Used by recheck and rescore."""
    c = mark_clean(c)
    c.to_csv(os.path.join(folder, "candidates.csv"), index=False)

    sp = os.path.join(folder, "summary.json")
    with open(sp) as f:
        s = json.load(f)
    s["clean_candidates"] = int(c.clean.sum())
    with open(sp, "w") as f:
        json.dump(s, f, indent=2)

    n_unc = int((c.unchecked.fillna("") != "").sum())
    note = (f"⚠️ Live lookups still unanswered for {n_unc} candidate(s) — recheck before "
            "trusting 'clean'." if n_unc else
            "All live lookups (SIMBAD, Gaia DR3, VSX) answered for every candidate.")
    head = (f"Searched {s['stars_searched']:,} stars ({s['stars_failed']} failed). "
            f"{s['strong_planet_like']} strong planet-like signals; "
            f"{s['not_in_any_catalog']} not in any catalog; **{s['clean_candidates']} clean**.")
    if s.get("catalogs_unavailable"):
        head += (f"\n⚠️ Catalogs unavailable: {', '.join(s['catalogs_unavailable'])} — treat "
                 "novelty as unconfirmed.")
    with open(os.path.join(folder, "digest.md"), "w") as f:
        f.write(f"# 🪐 Sector {s['sector']}: {s['clean_candidates']} clean candidate(s)\n\n"
                f"{head}\n{note}\n\n" + "\n".join(lead_lines(c)) +
                "\n\nLeads, not discoveries — review before reporting.\n")
    print(json.dumps(s, indent=2), f"\nstill unchecked: {n_unc}")
    return c

if __name__ == "__main__":
    main(sys.argv[1])
