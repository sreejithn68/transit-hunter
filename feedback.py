"""
feedback.py — store your planet / impostor verdicts so the Judge can learn
from them (pipeline/train_judge.py reads feedback/verdicts.csv).

Where verdicts go:
  * If the app has a GitHub token (Streamlit secret GITHUB_TOKEN, a fine-grained
    token with "Contents: read & write" on this repo only), the verdict is
    appended to feedback/verdicts.csv in the repo — that's how the hosted app
    saves them. Because the hosted app is public, saving also needs the
    passcode in secret FEEDBACK_KEY, so strangers can't teach the Judge.
  * Otherwise (running locally) it is appended to the local file; commit it.
"""

from __future__ import annotations

import base64
import io
import os

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, "feedback", "verdicts.csv")
REPO = "sreejithn68/transit-hunter"
PATH = "feedback/verdicts.csv"
API = f"https://api.github.com/repos/{REPO}/contents/{PATH}"


def _append(existing: str | None, row: dict) -> str:
    old = pd.read_csv(io.StringIO(existing)) if existing else pd.DataFrame()
    return pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(index=False)


def save(row: dict, token: str | None = None) -> str:
    """Append one verdict row; returns a short description of where it went."""
    if token:
        h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        r = requests.get(API, headers=h, timeout=30)
        sha, text = None, None
        if r.status_code == 200:
            sha = r.json()["sha"]
            text = base64.b64decode(r.json()["content"]).decode()
        elif r.status_code != 404:
            r.raise_for_status()
        body = {"message": f"Verdict: TIC {row.get('tic')} {row.get('verdict')}",
                "content": base64.b64encode(_append(text, row).encode()).decode()}
        if sha:
            body["sha"] = sha
        requests.put(API, headers=h, json=body, timeout=30).raise_for_status()
        return "saved to the repo — the Judge learns from it at the next weekly retrain"
    os.makedirs(os.path.dirname(LOCAL), exist_ok=True)
    text = open(LOCAL).read() if os.path.exists(LOCAL) else None
    with open(LOCAL, "w") as f:
        f.write(_append(text, row))
    return f"saved to {os.path.relpath(LOCAL, HERE)} — commit and push it so the Judge can learn from it"
