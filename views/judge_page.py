"""The Judge — how the learned planet-vs-impostor score is doing."""

import json
import os

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")

st.title("🧑‍⚖️ The Judge")
st.markdown(
    "A second opinion on every signal, **learned** rather than hand-written. Each vetting "
    "check records the number behind its pass/warn/fail (29 numbers per signal). The Judge "
    "studies past TESS signals whose answer is known — confirmed planets vs. proven "
    "impostors from NASA's follow-up team, plus your own verdicts — and works out how much "
    "each number matters. It retrains every Monday and a new version is only published if "
    "it does better on stars it has **never seen**. Its score sits beside the checks and "
    "never overrides a failed one.")

rp = os.path.join(MODELS, "judge_report.json")
hp = os.path.join(MODELS, "history.csv")
if not os.path.exists(rp):
    st.info("No model published yet — the first one is being trained from ~2,800 settled "
            "TOIs (GitHub Actions → 'Judge training set').")
    if os.path.exists(hp):
        st.dataframe(pd.read_csv(hp), hide_index=True, width="stretch")
    st.stop()

with open(rp) as f:
    r = json.load(f)
t = r["test"]

st.subheader("How good is it?")
st.caption(f"Graded on {r['n_test']:,} signals from stars it never trained on "
           f"({r['test_planets']} planets, {r['test_impostors']} impostors). "
           f"Trained {r['trained_at'][:10]} on {r['n_train']:,} signals.")
a, b, c = st.columns(3)
a.metric("Ranking accuracy", f"{t['roc_auc'] * 100:.0f}%",
         help="Pick one real planet and one impostor at random: how often the planet gets the "
              "higher score. 50% = coin toss, 100% = perfect. (Jargon: ROC AUC.)")
b.metric("Planets kept (score ≥ 50%)", f"{t['recall_at_50'] * 100:.0f}%",
         help="Of the real planets, how many score 50% or more. (Jargon: recall.)")
c.metric("Right when it says planet", f"{t['precision_at_50'] * 100:.0f}%",
         help="Of the signals scoring 50% or more, how many really are planets. (Jargon: precision.)")

if "rules_recall" in t:
    st.markdown("**Compared with the hand-set rules** (verdict *planet-like*) on the same unseen stars:")
    st.table(pd.DataFrame({
        "": ["Planets kept", "Right when it says planet"],
        "Hand-set rules": [f"{t['rules_recall'] * 100:.0f}%", f"{t['rules_precision'] * 100:.0f}%"],
        "Judge (≥ 50%)": [f"{t['recall_at_50'] * 100:.0f}%", f"{t['precision_at_50'] * 100:.0f}%"],
    }))

st.subheader("What it pays most attention to")
st.caption("How much worse it gets on unseen stars when each number is scrambled. "
           "(Jargon: permutation importance.)")
imp = pd.DataFrame(r.get("top_inputs", []), columns=["Measurement", "Importance"])
if len(imp):
    st.bar_chart(imp.set_index("Measurement"), horizontal=True)

st.subheader("Where its examples come from")
st.table(pd.DataFrame(list(r.get("label_sources", {}).items()), columns=["Source", "Signals"]))

st.subheader("Weekly retraining log")
if os.path.exists(hp):
    h = pd.read_csv(hp).iloc[::-1]
    st.dataframe(h, hide_index=True, width="stretch")

st.caption("Limits: it only knows what a light curve shows, so impostors exposed only by "
           "telescope follow-up fool it too; and NASA's settled cases are mostly bright stars "
           "and short orbits, so it is least sure about faint stars and long periods.")
