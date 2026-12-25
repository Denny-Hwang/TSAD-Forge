#!/usr/bin/env python
"""Re-score stored raw scores under many evaluation choices (no detector is re-run).

First step of the rank-sensitivity study (docs/rank-sensitivity.md); ``rank_sensitivity.py`` is the
second. For every stored run and every combination of

    alignment   end | center | max          (window score -> point score)
    label       true labels, or every event moved by +/-25 or +/-100 samples (3 random draws each)
    buffer      0, half, auto, double, fixed 100   (largest VUS buffer width)

it writes VUS-PR and VUS-ROC, and for every series the chance level of VUS-PR.

    python scripts/score_multiverse.py --results-dir benchmarks/results_full_v04 \\
        --out benchmarks/results_multiverse --jobs 6

About 1.5 minutes on 4 cores for the full Gen 0-2 results. ``--results-dir`` is a results directory or
a downloaded snapshot (``runs.jsonl`` + ``scores-*.zip``). v0.3 snapshots lack two alignments of
``matrix_profile``: it was stored after its maximum was taken, which cannot be undone.

Only standalone datasets and TSB-AD series of license-verified sources are read. Output: two parquet
files and a small JSON log, no raw scores and no local paths. The fast VUS below equals
``tsad_forge.evaluation.metrics.vus`` (tests, and a sample in every run: see the log).
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from tsad_forge.evaluation.metrics import vus as slow_vus
from tsad_forge.models._window import window_scores_to_points
from tsad_forge.models.ensemble import _MEMBERS, rank_consensus
from tsad_forge.models.registry import get_model_class
from tsad_forge.runner.aggregation import is_license_verified

ALIGN = ("end", "center", "max")
LABELS = [(0, 0)] + [(d, k) for d in (25, 100) for k in range(3)]  # (shift, draw)
WIDTHS = ("w0", "half", "auto", "double", "w100")
N_THR = 250


# ---------------------------------------------------------------- labels
def events_of(labels):
    d = np.diff(np.concatenate([[0], labels, [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1  # inclusive ends


def shift_labels(labels, delta, draw, key):
    if delta == 0:
        return labels
    rng = np.random.default_rng([zlib.crc32(key.encode()), delta, draw])
    out = np.zeros_like(labels)
    for s, e in zip(*events_of(labels), strict=True):
        n = e - s + 1
        s2 = int(np.clip(s + delta * rng.choice([-1, 1]), 0, len(labels) - n))
        out[s2 : s2 + n] = 1
    return out


@njit
def _buffer(labels, st, en, w, T, val):
    """Buffer weights for width w on the unlabeled points: positions; val is scratch (zeros)."""
    h = w // 2
    pos = np.empty(2 * h * len(st) + 1, np.int64)
    n = 0
    for i in range(len(st)):
        for x in range(en[i] + 1, min(en[i] + h + 1, T)):
            if labels[x] == 0:
                if val[x] == 0.0:
                    pos[n] = x
                    n += 1
                val[x] += np.sqrt(1 - (x - en[i]) / w)
        for x in range(max(st[i] - h, 0), st[i]):
            if labels[x] == 0:
                if val[x] == 0.0:
                    pos[n] = x
                    n += 1
                val[x] += np.sqrt(1 - (st[i] - x) / w)
    return pos[:n]


@njit
def fast_vus(labels, st, en, wmax, R, NP):
    """R [k, T]: first threshold index that flags each point; NP [k, n_thr]: points flagged.

    Returns AP and AUC [k, wmax+1] per single width, and the chance level per width."""
    K, T = R.shape
    J = NP.shape[1]
    P = labels.sum()
    ne = len(st)
    ap = np.zeros((K, wmax + 1))
    auc = np.zeros((K, wmax + 1))
    chance = np.zeros(wmax + 1)
    base = np.zeros((K, J))
    first = np.full((K, ne), J)
    for k in range(K):
        for i in range(ne):
            m = J
            for t in range(st[i], en[i] + 1):
                r = R[k, t]
                base[k, r] += 1.0
                if r < m:
                    m = r
            first[k, i] = m
    val = np.zeros(T)
    for w in range(wmax + 1):
        h = w // 2
        pos = _buffer(labels, st, en, w, T, val) if w > 0 else np.empty(0, np.int64)
        tot = 0.0
        for p in pos:
            if val[p] > 1.0:
                val[p] = 1.0
            tot += val[p]
        chance[w] = (P + tot) / T
        for k in range(K):
            H = base[k].copy()
            B = np.zeros(J)
            for p in pos:
                B[R[k, p]] += val[p]
            ex = np.zeros(J)
            nm = 0
            i = 0
            while i < ne:  # merged events
                m = J
                a = i
                while True:
                    m = min(m, first[k, i])
                    if i + 1 < ne and not (en[i] + h < st[i + 1] - h):
                        i += 1
                    else:
                        break
                for q in range(a, i + 1):
                    for x in range(max(st[q] - h, 0), st[q]):
                        if R[k, x] < m:
                            m = R[k, x]
                    for x in range(en[q] + 1, min(en[q] + h + 1, T)):
                        if R[k, x] < m:
                            m = R[k, x]
                if m < J:
                    ex[m] += 1
                nm += 1
                i += 1
            tpb = 0.0
            tpe = 0.0
            exi = 0.0
            pt = 0.0
            pf = 0.0
            for j in range(J):
                tpb += B[j]
                tpe += H[j]
                exi += ex[j]
                tp = tpb + tpe
                pn = (P + P + tpb) / 2
                tpr = min(tp / pn, 1.0) * (exi / nm)
                fpr = (NP[k, j] - tp) / (T - pn)
                ap[k, w] += (tpr - pt) * (tp / NP[k, j])
                auc[k, w] += (fpr - pf) * (tpr + pt) / 2
                pt = tpr
                pf = fpr
            auc[k, w] += (1.0 - pf) * (1.0 + pt) / 2
        for p in pos:
            val[p] = 0.0
    return ap, auc, chance


def first_flag(scores):
    s = np.sort(scores)
    T = len(s)
    thr = s[::-1][np.linspace(0, T - 1, N_THR).astype(int)]
    return (
        np.searchsorted(-thr, -scores, side="left").astype(np.int16),
        (T - np.searchsorted(s, thr, side="left")).astype(np.float64),
    )


# ---------------------------------------------------------------- scores
def window_of(model, params, T):
    if "window" in params:
        w = int(params["window"])
    else:
        p = inspect.signature(get_model_class(model).__init__).parameters.get("window")
        w = 1 if p is None or p.default is None else int(p.default)
    return min(w, max(T // 4, 4)) if model == "matrix_profile" else min(w, T)


def used_alignment(j):
    a = j["config"].get("score_alignment_used")
    if a in ALIGN or a == "pointwise":
        return a
    return get_model_class(j["model"]).native_alignment or "pointwise"  # v0.3 runs


def realigned(scores, model, params, used, with_mean=False):
    """{alignment: point scores}; pointwise detectors have one entry, 'any'."""
    T = len(scores)
    w = window_of(model, params, T)
    if used == "pointwise" or w == 1:
        return {"any": scores}
    if used == "max":  # cannot be undone
        return {"max": scores}
    lead = w - 1 if used == "end" else int(np.ceil((w - 1) / 2))
    n = T - w + 1
    ws = scores[lead : lead + n]
    if not (np.all(scores[:lead] == ws[0]) and np.all(scores[lead + n :] == ws[-1])):
        raise ValueError(f"{model}: stored scores are not {used}-aligned with window {w}")
    out = {a: window_scores_to_points(ws, T, w, align=a) for a in ALIGN}
    if with_mean:
        out["mean"] = mean_aligned(ws, T, w)
    return out


def mean_aligned(ws, T, w):
    """Mean of the scores of all windows that cover a point (reverse windowing)."""
    c = np.concatenate([[0.0], np.cumsum(ws)])
    t = np.arange(T)
    lo, hi = np.maximum(t - w + 1, 0), np.minimum(t, len(ws) - 1)
    return (c[hi + 1] - c[lo]) / (hi - lo + 1)


class Store:
    def __init__(self, root):
        self.dir = Path(root) / "scores"
        self.zips = [zipfile.ZipFile(z) for z in sorted(Path(root).glob("scores-*.zip"))]
        self.where = {n: z for z in self.zips for n in z.namelist()}

    def load(self, run_id):
        name = f"{run_id}.npz"
        src = io.BytesIO(self.where[name].read(name)) if self.where else self.dir / name
        with np.load(src) as z:
            return z["scores"].astype(np.float64), z["labels"].astype(np.int64)


_store = None
_with_mean = False


def _init(root, with_mean=False):
    global _store, _with_mean
    _store, _with_mean = Store(root), with_mean


def score_entity(runs):
    ds, ch = runs[0]["dataset"], runs[0]["channel"]
    key = f"{ds}/{ch}"
    rows, chances, log = [], [], {"entity": key, "problems": [], "checked": 0, "max_diff": 0.0}
    variants, labels, stored = [], None, {}
    ens = None
    for j in runs:
        try:
            s, lab = _store.load(j["run_id"])
        except (KeyError, FileNotFoundError):
            log["problems"].append(f"no scores: {j['model']} seed{j['seed']}")
            continue
        labels = lab if labels is None else labels
        if not np.array_equal(lab, labels):
            log["problems"].append(f"labels differ: {j['model']}")
            continue
        used = used_alignment(j)
        if j["model"] == "ensemble_simple":
            ens = (j, s, used)
            continue
        try:
            al = realigned(s, j["model"], j["config"].get("model_params") or {}, used, _with_mean)
        except ValueError as e:
            log["problems"].append(str(e))
            continue
        stored[(j["model"], j["seed"])] = al
        variants += [(j, a, x, a in ("any", used)) for a, x in al.items()]
    if ens is not None:
        j, s, used = ens
        members = [stored.get((m, j["seed"])) for m in _MEMBERS]
        if all(m is not None for m in members):
            version = int(j["config"].get("model_version", 1))
            for a in ALIGN + (("mean",) if _with_mean else ()):
                if any("any" not in m and a not in m for m in members):
                    continue
                r = rank_consensus([m["any"] if "any" in m else m[a] for m in members], version)
                if a == used:  # keep the stored score; the gap shows a platform's order of ties
                    log["ensemble_rebuild_max_diff"] = float(np.abs(r - s).max())
                    r = s
                variants.append((j, a, r, a == used))
        else:
            variants.append((j, used, s, True))
    if not variants or labels.sum() in (0, len(labels)):
        return rows, chances, log
    T = len(labels)
    auto = int(runs[0]["metrics"]["diag_vus_window"])
    cap = max(T // 4, 1)
    wid = {"w0": 0, "half": auto // 2, "auto": auto, "double": 2 * auto, "w100": 100}
    wid = {k: min(v, cap) for k, v in wid.items()}
    wmax = max(wid.values())
    fl = [first_flag(v[2]) for v in variants]
    R, NP = np.stack([f[0] for f in fl]), np.stack([f[1] for f in fl])
    for delta, draw in LABELS:
        lab = shift_labels(labels, delta, draw, key)
        st, en = events_of(lab)
        ap, auc, ch_w = fast_vus(lab, st, en, wmax, R, NP)
        for wn, w in wid.items():
            chances.append((ds, ch, delta, draw, wn, w, float(ch_w[: w + 1].mean())))
            pr, roc = ap[:, : w + 1].mean(1), auc[:, : w + 1].mean(1)
            for (j, a, _, same), p, q in zip(variants, pr, roc, strict=True):
                rows.append((j["model"], ds, ch, j["seed"], a, delta, draw, wn, p, q))
                if same and delta == 0 and wn == "auto" and j["metrics"].get("vus_pr") is not None:
                    log["checked"] += 1
                    d = abs(p - j["metrics"]["vus_pr"])
                    if d > 1e-6:
                        log["problems"].append(f"differs from stored: {j['model']} {d:.2e}")
                    log["max_diff"] = max(log["max_diff"], float(d))
    # one direct comparison with the repository's own VUS per series, on shifted labels
    if zlib.crc32(key.encode()) % 25 == 0:
        k = zlib.crc32(key.encode()) % len(variants)
        delta, draw = LABELS[1 + k % 6]
        ref = slow_vus(
            variants[k][2], shift_labels(labels, delta, draw, key), window_max=wid["half"]
        )
        j, a = variants[k][:2]
        got = [
            r[8:] for r in rows if r[:8] == (j["model"], ds, ch, j["seed"], a, delta, draw, "half")
        ]
        log["direct_check"] = float(max(abs(got[0][0] - ref[1]), abs(got[0][1] - ref[0])))
    return rows, chances, log


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--with-mean", action="store_true", help="also the mean over covering windows")
    p.add_argument("--limit", type=int, default=0, help="only every k-th series, for a test")
    a = p.parse_args()
    t0 = time.time()
    if (a.results_dir / "runs.jsonl").exists():
        with open(a.results_dir / "runs.jsonl") as f:
            runs = [json.loads(x) for x in f]
    else:
        runs = [json.loads(f.read_text()) for f in sorted(a.results_dir.glob("*__seed*.json"))]
    latest = {}
    for j in runs:  # license gate; newest run of each (model, series, seed)
        if j.get("metrics", {}).get("vus_pr") is None or not is_license_verified(
            j["dataset"], j["channel"]
        ):
            continue
        k = (j["model"], j["dataset"], j["channel"], j["seed"])
        if k not in latest or j["timestamp"] > latest[k]["timestamp"]:
            latest[k] = j
    ent = {}
    for k in sorted(latest):
        ent.setdefault(k[1:3], []).append(latest[k])
    work = [ent[k] for k in sorted(ent)][:: a.limit or 1]
    print(f"{len(work)} series, {sum(map(len, work))} runs", flush=True)
    rows, chances, logs = [], [], []
    with ProcessPoolExecutor(
        a.jobs, initializer=_init, initargs=(a.results_dir, a.with_mean)
    ) as ex:
        for i, (r, c, log) in enumerate(ex.map(score_entity, work, chunksize=1)):
            rows += r
            chances += c
            logs.append(log)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(work)} series, {time.time() - t0:.0f} s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        rows, columns="model dataset channel seed align shift draw width vus_pr vus_roc".split()
    )
    for c in ("model", "dataset", "channel", "align", "width"):
        df[c] = df[c].astype("category")
    df = df.astype(
        {"seed": "int8", "shift": "int8", "draw": "int8", "vus_pr": "float32", "vus_roc": "float32"}
    )
    df.to_parquet(a.out / "multiverse.parquet", index=False, compression="zstd")
    pd.DataFrame(
        chances, columns="dataset channel shift draw width width_points chance".split()
    ).to_parquet(a.out / "chance.parquet", index=False, compression="zstd")
    summary = {
        "series": len(work),
        "runs": sum(map(len, work)),
        "rows": len(df),
        "models": sorted(df["model"].unique()),
        "alignments_per_model": {
            m: sorted(map(str, g["align"].unique())) for m, g in df.groupby("model", observed=True)
        },
        "stored_values_checked": sum(x["checked"] for x in logs),
        "stored_max_diff": max(x["max_diff"] for x in logs),
        "direct_checks": sum("direct_check" in x for x in logs),
        "direct_max_diff": max((x.get("direct_check", 0) for x in logs), default=0),
        "ensemble_rebuild_max_diff": max(
            (x.get("ensemble_rebuild_max_diff", 0) for x in logs), default=0
        ),
        "problems": [f"{x['entity']}: {y}" for x in logs for y in x["problems"]],
        "seconds": round(time.time() - t0),
    }
    (a.out / "log.json").write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {
                **summary,
                "problems": summary["problems"][:20],
                "n_problems": len(summary["problems"]),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
