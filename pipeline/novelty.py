"""
novelty.py — has anyone, anywhere, already found or flagged this signal?

Bulk catalogs (downloaded once per run, matched locally):
  * ExoFOP-TESS TOIs                      — NASA's official candidates
  * ExoFOP-TESS CTOIs                     — community candidates (Planet Hunters TESS,
                                            other teams' surveys)
  * SPOC TCEs, every sector               — signals NASA's pipeline already flagged,
                                            including ones never promoted to TOIs
  * NASA Exoplanet Archive confirmed      — confirmed planets
  * Exoplanet.eu                          — independent catalogue incl. non-NASA claims

Per-candidate lookups (shortlist only):
  * SIMBAD object type                    — known eclipsing binary / variable?
  * Gaia DR3 eclipsing binaries + RUWE    — binary star evidence
  * AAVSO VSX                             — known variable star

A signal counts as KNOWN if its period matches a catalogued one (including
small integer-ratio aliases, to be conservative). Nothing is ever called new
just because a lookup failed: failed sources are reported as "unchecked".
"""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

from pipeline.sources import get

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
TCE_DIR = "https://archive.stsci.edu/missions/tess/catalogs/tce/"
EU_URL = "https://exoplanet.eu/catalog/csv/"
NASA_TAP = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
            "select+pl_name,tic_id,ra,dec,pl_orbper+from+pscomppars")

PIXEL_ARCSEC = 21.0          # one TESS pixel
RATIOS = sorted({n / m for n in range(1, 6) for m in range(1, 6)})


def _tic(x):
    m = re.search(r"(\d+)", str(x))
    return int(m.group(1)) if m else None


def load_catalogs() -> tuple[pd.DataFrame, list[str]]:
    """All bulk catalogs as one table: source, name, tic, ra, dec, period.
    Returns (table, list_of_sources_that_failed)."""
    frames, failed = [], []

    def toi():
        d = pd.read_csv(io.StringIO(get(TOI_URL).text), low_memory=False)
        return pd.DataFrame({"source": "TOI", "name": "TOI-" + d["TOI"].astype(str),
                             "tic": d["TIC ID"], "ra": np.nan, "dec": np.nan,
                             "period": pd.to_numeric(d["Period (days)"], errors="coerce"),
                             "note": d["TFOPWG Disposition"].fillna("")})

    def ctoi():
        d = pd.read_csv(io.StringIO(get(CTOI_URL).text), low_memory=False)
        return pd.DataFrame({"source": "CTOI", "name": "CTOI " + d["CTOI"].astype(str),
                             "tic": d["TIC ID"], "ra": np.nan, "dec": np.nan,
                             "period": pd.to_numeric(d["Period (days)"], errors="coerce"),
                             "note": d["User"].fillna("").astype(str)})

    def nasa():
        d = pd.read_csv(io.StringIO(get(NASA_TAP).text))
        return pd.DataFrame({"source": "NASA confirmed", "name": d["pl_name"],
                             "tic": d["tic_id"].map(_tic), "ra": d["ra"], "dec": d["dec"],
                             "period": d["pl_orbper"], "note": ""})

    def eu():
        d = pd.read_csv(io.StringIO(get(EU_URL, timeout=300).text), low_memory=False)
        return pd.DataFrame({"source": "exoplanet.eu", "name": d["name"], "tic": np.nan,
                             "ra": pd.to_numeric(d["ra"], errors="coerce"),
                             "dec": pd.to_numeric(d["dec"], errors="coerce"),
                             "period": pd.to_numeric(d["orbital_period"], errors="coerce"),
                             "note": d.get("planet_status", "")})

    def tces():
        html = get(TCE_DIR).text
        files = sorted(set(re.findall(r'href="([^"]*tcestats\.csv)"', html)))

        def one(f):
            d = pd.read_csv(io.StringIO(get(TCE_DIR + f).text), comment="#", low_memory=False)
            return pd.DataFrame({"source": "SPOC TCE", "name": "TCE " + d["tceid"].astype(str),
                                 "tic": d["ticid"], "ra": np.nan, "dec": np.nan,
                                 "period": pd.to_numeric(d["tce_period"], errors="coerce"),
                                 "note": d["sectors"].astype(str)})
        with ThreadPoolExecutor(8) as ex:
            return pd.concat(list(ex.map(one, files)), ignore_index=True)

    for name, fn in (("TOI", toi), ("CTOI", ctoi), ("NASA confirmed", nasa),
                     ("exoplanet.eu", eu), ("SPOC TCE", tces)):
        try:
            frames.append(fn())
        except Exception as e:  # keep going, but remember what we couldn't check
            failed.append(f"{name} ({type(e).__name__})")
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["source", "name", "tic", "ra", "dec", "period", "note"])
    table["tic"] = pd.to_numeric(table["tic"], errors="coerce")
    return table, failed


def period_related(p, q, tol=0.003) -> bool:
    if not (p and q) or not (np.isfinite(p) and np.isfinite(q)) or q <= 0:
        return False
    return any(abs(p - q * r) / (q * r) < tol for r in RATIOS)


@dataclass
class Novelty:
    status: str                       # "known" | "new signal on known host" | "uncatalogued"
    matches: list[str] = field(default_factory=list)      # period matches
    host_objects: list[str] = field(default_factory=list)  # same star, other periods
    flags: list[str] = field(default_factory=list)        # binary / variable evidence
    unchecked: list[str] = field(default_factory=list)


def check(table: pd.DataFrame, tic: int, ra, dec, period: float) -> Novelty:
    same = table["tic"] == tic
    if ra is not None and dec is not None:
        has_pos = table["ra"].notna()
        dra = (table["ra"] - ra) * np.cos(np.radians(dec))
        sep = np.hypot(dra, table["dec"] - dec) * 3600
        same |= has_pos & (sep < PIXEL_ARCSEC)
    host = table[same]
    matches, others = [], []
    for r in host.itertuples():
        label = f"{r.source}: {r.name}" + (f" ({r.period:.4f} d)" if np.isfinite(r.period) else "")
        if np.isfinite(r.period) and period_related(period, r.period):
            matches.append(label)
        else:
            others.append(label)
    status = "known" if matches else "new signal on known host" if others else "uncatalogued"
    return Novelty(status, sorted(set(matches)), sorted(set(others)))


VIZIER = ("https://vizier.cds.unistra.fr", "https://vizier.cfa.harvard.edu")
SIMBAD_TAP = ("https://simbad.cds.unistra.fr", "https://simbad.harvard.edu")


def _vizier(catalog, ra, dec, radius_arcsec, cols):
    """Rows from a VizieR catalogue near a position, trying each mirror (the
    Strasbourg site is sometimes down; Harvard mirrors it)."""
    last = None
    for host in VIZIER:
        url = (f"{host}/viz-bin/asu-tsv?-source={catalog}&-c={ra:.6f}%20{dec:+.6f}"
               f"&-c.rs={radius_arcsec}&-out={','.join(cols)}&-out.max=50")
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
        except requests.RequestException as e:
            last = e
            continue
        if r.text.lstrip().startswith("<"):          # an HTML error/maintenance page
            last = RuntimeError(f"VizieR at {host} unavailable")
            continue
        lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        if not lines:                                  # valid reply, no objects there
            return []
        if lines[0].split("\t")[0].strip() != cols[0]:
            last = RuntimeError(f"unexpected VizieR reply from {host}")
            continue
        # header, units line, dashes line, then data
        return [dict(zip(cols, (x.strip() for x in ln.split("\t")))) for ln in lines[3:]]
    raise last


def _simbad(ra, dec):
    q = (f"SELECT main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), "
         f"CIRCLE('ICRS', {ra}, {dec}, {PIXEL_ARCSEC / 3600}))=1")
    last = None
    for host in SIMBAD_TAP:
        try:
            r = requests.post(f"{host}/simbad/sim-tap/sync", timeout=90,
                              data={"request": "doQuery", "lang": "adql", "format": "csv",
                                    "query": q})
            r.raise_for_status()
            if not r.text.startswith("main_id"):
                raise RuntimeError(f"unexpected SIMBAD reply from {host}")
            d = pd.read_csv(io.StringIO(r.text))
            break
        except Exception as e:
            last = e
    else:
        raise last
    bad = sorted({str(t) for t in d["otype"]
                  if str(t).startswith(("EB", "SB", "El*", "RR", "Ce", "dS", "Pu", "BY", "Ro", "V*"))})
    return [f"SIMBAD: variable/binary types nearby: {', '.join(bad)}"] if bad else []


def _gaia(ra, dec):
    out = []
    ebs = _vizier("I/358/veb", ra, dec, PIXEL_ARCSEC, ["Source"])
    if ebs:
        out.append(f"Gaia DR3: {len(ebs)} eclipsing binary(ies) within one TESS pixel")
    stars = _vizier("I/355/gaiadr3", ra, dec, PIXEL_ARCSEC, ["Source", "RUWE"])
    ruwe = [float(x["RUWE"]) for x in stars if x.get("RUWE")]
    if ruwe and max(ruwe) > 1.4:
        out.append(f"Gaia DR3: RUWE {max(ruwe):.1f} within one pixel (>1.4 suggests an unresolved binary)")
    return out


def _vsx(ra, dec):
    rows = _vizier("B/vsx/vsx", ra, dec, PIXEL_ARCSEC, ["Name", "Type", "Period"])
    # "EP" = a star listed only because a known planet transits it
    rows = [r for r in rows if r.get("Type", "").strip().upper() not in ("EP", "EP:")]
    if rows:
        items = [f"{r['Name']} ({r['Type']}{', P=' + r['Period'] + ' d' if r.get('Period') else ''})"
                 for r in rows]
        return ["VSX: known variable(s) nearby: " + ", ".join(items[:3])]
    return []


def deep_checks(nov: Novelty, ra, dec, timeout: float = 240) -> Novelty:
    """Live lookups for shortlisted candidates: SIMBAD, Gaia DR3, VSX. Each has
    a hard timeout; a service that fails or hangs is reported as unchecked."""
    if ra is None or dec is None:
        nov.unchecked += ["SIMBAD", "Gaia DR3", "VSX"]
        return nov
    from concurrent.futures import TimeoutError as FTimeout
    ex = ThreadPoolExecutor(3)
    jobs = {"SIMBAD": ex.submit(_simbad, ra, dec), "Gaia DR3": ex.submit(_gaia, ra, dec),
            "VSX": ex.submit(_vsx, ra, dec)}
    for name, fut in jobs.items():
        try:
            nov.flags += fut.result(timeout=timeout)
        except FTimeout:
            nov.unchecked.append(f"{name} (timed out)")
        except Exception as e:
            nov.unchecked.append(f"{name} ({type(e).__name__})")
    ex.shutdown(wait=False, cancel_futures=True)
    return nov
