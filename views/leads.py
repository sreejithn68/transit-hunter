"""Leads — what the automated TESS sector pipeline found (the app's home page)."""

import glob
import json
import os
import urllib.parse

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@st.cache_data(ttl=600, show_spinner=False)
def load():
    summaries, cands = [], []
    for d in glob.glob(os.path.join(ROOT, "results", "s*")):
        name = os.path.basename(d)[1:]
        sp, cp = os.path.join(d, "summary.json"), os.path.join(d, "candidates.csv")
        if not name.isdigit() or not os.path.exists(sp):
            continue
        with open(sp) as f:
            s = json.load(f)
        s["searched_at"] = pd.Timestamp(os.path.getmtime(sp), unit="s").strftime("%d %b %Y")
        summaries.append(s)
        if os.path.exists(cp) and os.path.getsize(cp) > 5:
            c = pd.read_csv(cp)
            if len(c):
                cands.append(c.assign(sector=int(name)))
    summ = pd.DataFrame(summaries).sort_values("sector", ascending=False) if summaries else pd.DataFrame()
    c = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
    if len(c):
        # the same star + period turning up in more than one sector's search
        c["pkey"] = c.period.round(2)
        c["seen_in"] = c.groupby(["tic", "pkey"]).sector.transform("nunique")
    return summ, c


def judge_status():
    p = os.path.join(ROOT, "models", "judge_report.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


# Old links (digest, earlier versions) point at /?target=… — send them to the checker.
if st.query_params.get("target"):
    st.switch_page("views/check.py", query_params=dict(st.query_params))

st.title("🪐 Transit Hunter — leads")
st.markdown(
    "Every week a robot searches each new TESS sector: about 10,000 stars, each with up to "
    "a year of data. It keeps signals that are **strong**, **pass every false-positive "
    "check**, and are **not in any catalogue** (TOIs, community TOIs, NASA pipeline alerts, "
    "confirmed planets, exoplanet.eu), then asks SIMBAD, Gaia and VSX whether the star is a "
    "known binary or variable. These are **leads, not discoveries** — open one to inspect it.")

summ, c = load()
if summ.empty:
    st.info("No sectors searched yet. The pipeline runs every Monday (or on demand from GitHub Actions).")
    st.stop()

# --- Status strip -------------------------------------------------------------
latest = summ.iloc[0]
jr = judge_status()
m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest sector", f"{int(latest.sector)}", help=f"searched {latest.searched_at}")
m2.metric("Stars searched (all sectors)", f"{int(summ.stars_searched.sum()):,}")
m3.metric("Clean leads (all sectors)", int(summ.clean_candidates.sum()))
m4.metric("Judge", f"{jr['test']['roc_auc'] * 100:.0f}% ranking accuracy" if jr else "training…",
          help="How often the learned score ranks a real planet above an impostor, on stars it "
               "never trained on. See 'The Judge' page." if jr else
               "The first model is being trained from NASA's settled cases.")

if c.empty:
    st.info("No uncatalogued leads yet.")
    st.stop()

# --- Filters -----------------------------------------------------------------
has_judge = "judge_score" in c and c.judge_score.notna().any()
f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1])
with f1:
    sectors = st.multiselect("Sectors", sorted(c.sector.unique(), reverse=True),
                             default=sorted(c.sector.unique(), reverse=True))
with f2:
    clean_only = st.toggle("Clean only", value=True,
                           help="No binary/variable evidence and no vetting warnings.")
with f3:
    max_size = st.number_input("Max size (Earth radii, 0 = any)", 0.0, 50.0, 0.0, 1.0)
with f4:
    min_judge = st.slider("Min Judge score", 0, 100, 0, 5, disabled=not has_judge,
                          help=None if has_judge else "Appears once the Judge is trained.")

v = c[c.sector.isin(sectors)]
if clean_only:
    v = v[v.clean.astype(bool)]
if max_size:
    v = v[v.radius_earth.isna() | (v.radius_earth <= max_size)]
if has_judge and min_judge:
    v = v[v.judge_score.fillna(0) * 100 >= min_judge]

sort_cols = (["judge_score"] if has_judge else []) + ["seen_in", "snr"]
v = v.sort_values(sort_cols, ascending=False).drop_duplicates(["tic", "pkey"])
st.caption(f"**{len(v)}** lead(s) shown of {c.drop_duplicates(['tic', 'pkey']).shape[0]} uncatalogued. "
           "★ = the same signal found again in another sector's search (a good sign).")


def why(r):
    if r.binary_flags and isinstance(r.binary_flags, str):
        return r.binary_flags
    flags = str(r.flags) if pd.notna(r.flags) else ""
    w = [x.split(":", 1)[1].split(" [")[0] for x in flags.split("; ") if x.startswith("warn:")]
    return ", ".join(w)


v = v.assign(
    star=v.seen_in.map(lambda n: "★" if n > 1 else ""),
    notes=v.apply(why, axis=1),
    inspect=[ "check?" + urllib.parse.urlencode({"target": f"TIC {int(t)}", "period": f"{p:.5f}",
                                                  "auto": 1})
              for t, p in zip(v.tic, v.period)])
cols = ["star", "tic", "sector", "period", "depth_ppm", "radius_earth", "snr", "n_transits",
        "judge_score", "tmag", "teff", "notes", "unchecked", "inspect", "exofop"]
st.dataframe(
    v[[x for x in cols if x in v]], width="stretch", hide_index=True,
    column_config={
        "star": st.column_config.TextColumn("", width="small"),
        "tic": st.column_config.NumberColumn("TIC", format="%d"),
        "sector": st.column_config.NumberColumn("Sector", format="%d"),
        "period": st.column_config.NumberColumn("Period (d)", format="%.3f"),
        "depth_ppm": st.column_config.NumberColumn("Depth (ppm)", format="%.0f"),
        "radius_earth": st.column_config.NumberColumn("Size (R⊕)", format="%.1f"),
        "snr": st.column_config.NumberColumn("SNR", format="%.1f"),
        "n_transits": st.column_config.NumberColumn("Transits", format="%d"),
        "judge_score": st.column_config.ProgressColumn(
            "Judge", help="Learned planet-like score, beside the checks (never overrides them)",
            min_value=0, max_value=1, format="percent"),
        "tmag": st.column_config.NumberColumn("Brightness (Tmag)", format="%.1f",
                                              help="Smaller = brighter star = easier follow-up"),
        "teff": st.column_config.NumberColumn("Star temp (K)", format="%.0f"),
        "notes": "Warnings / binary evidence",
        "unchecked": "Not checked",
        "inspect": st.column_config.LinkColumn("Inspect", display_text="open"),
        "exofop": st.column_config.LinkColumn("ExoFOP", display_text="open"),
    })

# --- Per-sector record --------------------------------------------------------
with st.expander("Every sector searched"):
    st.dataframe(
        summ[["sector", "searched_at", "stars_searched", "stars_failed", "strong_planet_like",
              "not_in_any_catalog", "clean_candidates"]],
        hide_index=True, width="stretch",
        column_config={"sector": "Sector", "searched_at": "Searched",
                       "stars_searched": "Stars", "stars_failed": "Failed",
                       "strong_planet_like": "Strong & planet-like",
                       "not_in_any_catalog": "Not in any catalogue",
                       "clean_candidates": "Clean"})
    bad = summ[summ.catalogs_unavailable.map(lambda x: bool(x))] if "catalogs_unavailable" in summ else []
    for r in getattr(bad, "itertuples", lambda: [])():
        st.warning(f"Sector {r.sector}: catalogues unavailable during the run "
                   f"({', '.join(r.catalogs_unavailable)}) — novelty unconfirmed.")

st.divider()
st.markdown(
    "**Before reporting anything:** open the lead (folded plots, checks, Judge), search the "
    "TIC on [ExoFOP](https://exofop.ipac.caltech.edu/tess/), "
    "[SIMBAD](https://simbad.cds.unistra.fr) and [NASA ADS](https://ui.adsabs.harvard.edu) "
    "(published papers), then take it to "
    "[Planet Hunters TESS](https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess) "
    "or submit a community TOI on ExoFOP.")
