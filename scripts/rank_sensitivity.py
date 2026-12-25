#!/usr/bin/env python
"""How often does each leaderboard conclusion survive the evaluation choices?

Second step of the rank-sensitivity study (docs/rank-sensitivity.md). Reads the tables written by
``score_multiverse.py`` and ranks the detectors under every combination of seven choices:

    alignment 3 x buffer 5 x chance correction 2 x aggregation 4 x UCR variants 2 x TSB-AD copies 2
    x labels 7 (true, and three random draws each of events moved by +/-25 and +/-100) = 3,360

Each level of a choice gets the same weight; the three draws of a label shift share one level.
``narrow`` is the smaller grid of 576 combinations without the choices most open to dispute: buffer 0,
macro mean without PSM and MBA, TSB-AD copies kept, labels moved by +/-100.

    python scripts/rank_sensitivity.py --scores benchmarks/results_multiverse \\
        --json benchmarks/rank_sensitivity.json --specs benchmarks/rank_sensitivity_specs.parquet \\
        --figures docs/assets

Shares are shares of this grid, not probabilities. Runs in under a minute.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

from tsad_forge.runner.aggregation import (
    load_overlap_exclusions,
    merge_variant_families,
    source_group,
)

ALIGN = ["end", "center", "max"]
BUFFER = ["w0", "half", "auto", "double", "w100"]
LABEL = [(0, 0)] + [(d, k) for d in (25, 100) for k in range(3)]  # (shift, draw)
CHANCE = ["raw", "adjusted"]
AGGREGATION = ["macro", "macro_no_single", "pooled", "mean_rank"]
FAMILY = ["merged", "separate"]
DUPLICATES = ["dropped", "kept"]
FACTORS = ["align", "buffer", "chance", "aggregation", "family", "duplicates", "label"]
#: The leaderboard's own choices (evaluation protocol v0.4).
DEFAULT = {
    "align": "center",
    "buffer": "auto",
    "chance": "raw",
    "aggregation": "macro",
    "family": "merged",
    "duplicates": "dropped",
    "label": 0,
}


# ---------------------------------------------------------------- input
def load(folder: Path):
    """VUS-PR [model, series, alignment, label set, buffer], chance level, model and series names."""
    cat = {c: str for c in ("model", "dataset", "channel", "align", "width")}
    df = pd.read_parquet(folder / "multiverse.parquet").astype(cat)
    ch = pd.read_parquet(folder / "chance.parquet").astype({"dataset": str, "channel": str})
    for t in (df, ch):
        t["entity"] = t["dataset"] + "/" + t["channel"]
        t["lab"] = t["shift"].astype(int).astype(str) + "_" + t["draw"].astype(int).astype(str)
    df = df[df["align"].isin([*ALIGN, "any"])]
    models, ents = sorted(df["model"].unique()), sorted(df["entity"].unique())
    labs = [f"{d}_{k}" for d, k in LABEL]

    def pos(values, names):
        return pd.Index(names).get_indexer(values)

    f = df.groupby(["model", "entity", "align", "lab", "width"])["vus_pr"].mean().reset_index()
    m, e = pos(f["model"], models), pos(f["entity"], ents)
    lab, w, v = pos(f["lab"], labs), pos(f["width"], BUFFER), f["vus_pr"].to_numpy()
    V = np.full((len(models), len(ents), len(ALIGN), len(LABEL), len(BUFFER)), np.nan)
    for i, a in enumerate(ALIGN):  # "any": a pointwise detector, the same under every alignment
        s = f["align"].isin([a, "any"]).to_numpy()
        V[m[s], e[s], i, lab[s], w[s]] = v[s]
    C = np.full((len(ents), len(LABEL), len(BUFFER)), np.nan)
    C[pos(ch["entity"], ents), pos(ch["lab"], labs), pos(ch["width"], BUFFER)] = ch["chance"]
    return V, C, models, ents


def drop_failed_series(V, C, ents):
    """Leave a series out for every detector when one detector has no score on it."""
    gap = np.isnan(V[:, :, ALIGN.index("center")]).any((0, 2, 3))
    out = [x for x, g in zip(ents, gap, strict=True) if g]
    return V[:, ~gap], C[~gap], [x for x in ents if x not in set(out)], out


# ---------------------------------------------------------------- ranking
def unit_tables(ents, overlap):
    """{(family, duplicates): (unit x series weights, source of each unit)}"""
    base = pd.DataFrame({"entity": ents})
    base[["dataset", "channel"]] = base["entity"].str.split("/", n=1, expand=True)
    base["i"] = range(len(base))
    copy = pd.Series(list(zip(base["dataset"], base["channel"], strict=True))).isin(overlap)
    out = {}
    for d in DUPLICATES:
        kept = base if d == "kept" else base[~copy]
        for f in FAMILY:
            t = merge_variant_families(kept) if f == "merged" else kept
            units = sorted(t["entity"].unique())
            U = np.zeros((len(units), len(ents)))
            U[pd.Index(units).get_indexer(t["entity"]), t["i"]] = 1
            first = t.drop_duplicates("entity").set_index("entity").loc[units]
            src = [
                source_group(a, c) for a, c in zip(first["dataset"], first["channel"], strict=True)
            ]
            out[f, d] = (U / U.sum(1, keepdims=True), np.array(src))
    return out


def unit_weights(src, aggregation):
    n = pd.Series(src).map(pd.Series(src).value_counts()).to_numpy(float)
    w = np.ones(len(src)) if aggregation == "pooled" else 1 / n
    if aggregation == "macro_no_single":
        w = w * (n > 1)
    return w / w.sum()


def aggregate(x, src, aggregation):
    """One value per model, higher is better. x: [model, unit]."""
    if aggregation == "mean_rank":
        return -rankdata(-x, axis=0).mean(1)
    return x @ unit_weights(src, aggregation)


def specifications(V, C, tables):
    """Values [specification, model] and the table that describes the specifications."""
    c = C[None, :, None]
    versions = {"raw": V, "adjusted": (V - c) / (1 - c)}
    rows, vals = [], []
    for (f, d), (U, src) in tables.items():
        X = {k: np.einsum("ue,meald->muald", U, y) for k, y in versions.items()}
        grid = itertools.product(CHANCE, range(len(ALIGN)), range(len(LABEL)), range(len(BUFFER)))
        for k, a, lab, w in grid:
            for g in AGGREGATION:
                vals.append(aggregate(X[k][:, :, a, lab, w], src, g))
                rows.append((ALIGN[a], BUFFER[w], k, g, f, d, *LABEL[lab]))
    s = pd.DataFrame(rows, columns=[*FACTORS, "draw"])
    s["weight"] = np.where(s["label"] == 0, 1.0, 1 / 3)
    s["weight"] /= s["weight"].sum()
    return np.array(vals), s


def matches_default(s, skip=()):
    ok = np.ones(len(s), bool)
    for k, v in DEFAULT.items():
        if k not in skip:
            ok &= (s[k] == v).to_numpy()
    return ok


def narrow_grid(s):
    return (
        s["buffer"].ne("w0")
        & s["aggregation"].ne("macro_no_single")
        & s["duplicates"].eq("dropped")
        & s["label"].ne(100)
    ).to_numpy()


def tau(a, b):
    return float(kendalltau(a, b).statistic)


# ---------------------------------------------------------------- questions
def importance(vals, s):
    """Share of detector pairs that change order when only this choice changes (mean over the rest)."""
    i, j = np.triu_indices(vals.shape[1], 1)
    sign = np.sign(vals[:, i] - vals[:, j]).astype(np.float32)
    out = {}
    for f in FACTORS:
        if s[f].nunique() < 2:
            continue
        rest = [x for x in FACTORS if x != f] + ([] if f == "label" else ["draw"])
        key = s.groupby(rest, sort=False).ngroup().to_numpy()
        level = list(zip(s[f], s["draw"] if f == "label" else [0] * len(s), strict=True))
        order = {}
        for x in dict.fromkeys(level):
            at = np.flatnonzero([y == x for y in level])
            order[x] = at[np.argsort(key[at], kind="stable")]
        pairs: dict[tuple, list[float]] = {}
        for x, y in itertools.combinations(order, 2):
            if x[0] == y[0]:
                continue  # two draws of the same label shift
            a, b = order[x], order[y]
            flipped = (1 - (sign[a] * sign[b]).mean(1)) / 2
            w = s["weight"].to_numpy()[a]
            pairs.setdefault((x[0], y[0]), []).append(float(np.average(flipped, weights=w)))
        by_pair = {f"{a} vs {b}": round(float(np.mean(v)), 5) for (a, b), v in pairs.items()}
        out[f] = {"mean": round(float(np.mean([np.mean(v) for v in pairs.values()])), 5), **by_pair}
    return out


def conclusions(vals, R, models):
    v = {m: vals[:, i] for i, m in enumerate(models)}
    r = {m: R[:, i] for i, m in enumerate(models)}
    bottom = ("online_cusum", "online_ewma", "spectral_residual", "dummy")
    top = ("sub_knn", "sub_pca", "ewma")
    return {
        "sub_knn beats matrix_profile": v["sub_knn"] > v["matrix_profile"],
        "hbos beats iforest": v["hbos"] > v["iforest"],
        "sub_knn is 1st": r["sub_knn"] == 1,
        "every detector beats dummy": np.all(
            [v[m] > v["dummy"] for m in models if m != "dummy"], 0
        ),
        "iforest is outside the top 10": r["iforest"] > 10,
        "the last 4 are " + ", ".join(bottom): np.all([r[m] >= 18 for m in bottom], 0),
        "sub_pca beats ewma": v["sub_pca"] > v["ewma"],
        "sub_pca is in the top 3": r["sub_pca"] <= 3,
        "ewma beats matrix_profile": v["ewma"] > v["matrix_profile"],
        "ewma beats lof": v["ewma"] > v["lof"],
        "matrix_profile is outside the top 10": r["matrix_profile"] > 10,
        "ewma is in the top 3": r["ewma"] <= 3,
        "the top 3 are " + ", ".join(top): np.all([r[m] <= 3 for m in top], 0),
    }


def bootstrap(x, src, aggregation="macro", whole_sources=False, n=2000, seed=0):
    """Macro (or other) values with series, or whole source datasets, drawn again: [n, model]."""
    rng = np.random.default_rng(seed)
    sources = np.unique(src)
    members = {g: np.flatnonzero(src == g) for g in sources}
    ranks = aggregation == "mean_rank"
    y = -rankdata(-x, axis=0) if ranks else x
    w = np.ones(len(src)) if ranks else unit_weights(src, aggregation)
    out = np.empty((n, len(x)))
    for b in range(n):
        c = np.zeros(len(src))
        for g in rng.choice(sources, len(sources)) if whole_sources else sources:
            at = members[g]
            c += (
                (src == g)
                if whole_sources
                else np.bincount(rng.choice(at, len(at)), minlength=len(c))
            )
        out[b] = y @ (w * c)
    return out


def weighted_quantile(x, w, q):
    o = np.argsort(x, kind="stable")
    return float(x[o][np.searchsorted(np.cumsum(w[o]), q)])


def analyse(V, C, models, ents, overlap, n_boot=2000):
    V, C, ents, failed = drop_failed_series(V, C, ents)
    missing = sorted({models[i] for i in np.flatnonzero(np.isnan(V).any((1, 2, 3, 4)))})
    if missing:
        raise SystemExit(f"not every alignment can be computed from these scores: {missing}")
    tables = unit_tables(ents, overlap)
    vals, s = specifications(V, C, tables)
    w, R = s["weight"].to_numpy(), rankdata(-vals, axis=1)
    d = int(np.flatnonzero(matches_default(s))[0])
    narrow = narrow_grid(s)
    wn = np.where(narrow, w, 0)
    wn /= wn.sum()
    T = np.array([tau(vals[d], v) for v in vals])
    order = np.argsort(R[d], kind="stable")

    detectors = {
        models[i]: {
            "vus_pr": round(float(vals[d, i]), 4),
            "rank": int(R[d, i]),
            "median_rank": weighted_quantile(R[:, i], w, 0.5),
            "rank_90": [weighted_quantile(R[:, i], w, q) for q in (0.05, 0.95)],
            "rank_min_max": [float(R[:, i].min()), float(R[:, i].max())],
            "narrow_min_max": [float(R[narrow, i].min()), float(R[narrow, i].max())],
            "top1": round(float(w @ (R[:, i] == 1)), 4),
            "top3": round(float(w @ (R[:, i] <= 3)), 4),
            "top5": round(float(w @ (R[:, i] <= 5)), 4),
        }
        for i in order
    }

    one = []
    for f in FACTORS:
        for i in np.flatnonzero(matches_default(s, (f,))):
            if s[f][i] == DEFAULT[f]:
                continue
            move = R[i] - R[d]
            k = int(np.abs(move).argmax())
            one.append(
                {
                    "choice": f,
                    "level": s[f][i].item() if f == "label" else s[f][i],
                    "draw": int(s["draw"][i]),
                    "top3": [models[q] for q in np.argsort(R[i], kind="stable")[:3]],
                    "pairs_flipped": int(
                        round((1 - T[i]) / 2 * len(models) * (len(models) - 1) / 2)
                    ),
                    "largest_move": [models[k], int(R[d, k]), int(R[i, k])] if move[k] else None,
                }
            )

    U, src = tables[DEFAULT["family"], DEFAULT["duplicates"]]
    x = np.einsum("ue,me->mu", U, V[:, :, 1, 0, 2])  # default alignment, labels and buffer
    B = bootstrap(x, src, n=n_boot)
    pairs = []
    for i, j in itertools.combinations(order, 2):
        ahead = vals[:, i] > vals[:, j]
        pairs.append(
            {
                "better": models[i],
                "worse": models[j],
                "holds": round(float(w @ ahead), 4),
                "holds_narrow": round(float(wn @ ahead), 4),
                "bootstrap_clear": bool(np.percentile(B[:, i] - B[:, j], 2.5) > 0),
            }
        )
    clear = [p for p in pairs if p["bootstrap_clear"]]
    half, rng = n_boot // 2, np.random.default_rng(1)  # one stream for all six
    resampled = {
        g: {
            "series": round((1 - np.mean([tau(aggregate(x, src, g), b) for b in series])) / 2, 5),
            "sources": round((1 - np.mean([tau(aggregate(x, src, g), b) for b in whole])) / 2, 5),
        }
        for g in ("macro", "pooled", "mean_rank")
        for series in [bootstrap(x, src, g, n=half, seed=rng)]
        for whole in [bootstrap(x, src, g, True, n=half, seed=rng)]
    }
    ucr = np.einsum("ue,mea->mua", U, V[:, :, :, 0, 2])[:, src == "ucr"].mean(1)
    ref = aggregate(x, src, "macro")
    narrow_s = s[narrow].reset_index(drop=True)
    out = {
        "description": "Ranks of the Gen0-2 detectors under every combination of seven evaluation "
        "choices (scripts/rank_sensitivity.py, docs/rank-sensitivity.md). Shares are shares of this "
        "grid, not probabilities. flips = share of detector pairs that change order.",
        "default": DEFAULT,
        "n_specifications": {"all": len(s), "narrow": int(narrow.sum())},
        "series": {
            f"{f}/{k}": {"series": int((u > 0).sum()), "units": len(u), "sources": len(set(g))}
            for (f, k), (u, g) in tables.items()
        },
        "left_out_because_a_detector_failed": failed,
        "tau_vs_default": {"mean": round(float(w @ T), 4), "min": round(float(T.min()), 4)},
        "flips_vs_default": round(float(w @ (1 - T)) / 2, 4),
        "detectors": detectors,
        "can_reach_top3": {
            "all": int((R.min(0) <= 3).sum()),
            "narrow": int((R[narrow].min(0) <= 3).sum()),
        },
        "conclusions": {
            k: {
                "default": bool(c[d]),
                "all": round(float(w @ c), 4),
                "narrow": round(float(wn @ c), 4),
            }
            for k, c in conclusions(vals, R, models).items()
        },
        "flips_by_choice": importance(vals, s),
        "flips_by_choice_narrow": importance(vals[narrow], narrow_s),
        "flips_by_resampling": resampled,
        "one_choice_at_a_time": one,
        "pairs_summary": {
            "pairs": len(pairs),
            "bootstrap_clear": len(clear),
            "clear_but_below_95_percent": sum(p["holds"] < 0.95 for p in clear),
            "clear_but_below_95_percent_narrow": sum(p["holds_narrow"] < 0.95 for p in clear),
        },
        "leave_one_source_out_tau": {
            g: round(tau(ref, aggregate(x[:, src != g], src[src != g], "macro")), 4)
            for g in np.unique(src)
        },
        "ucr_vus_pr_by_alignment": {
            models[i]: dict(zip(ALIGN, ucr[i].round(4).tolist(), strict=True)) for i in order
        },
        "pairs": pairs,
    }
    ranks = pd.DataFrame(R.astype("float32"), columns=models)
    return out, pd.concat([s, ranks], axis=1)


# ---------------------------------------------------------------- figures
def figures(out: dict, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "tsad-forge", "font.size": 10, "svg.fonttype": "path"})
    ink, quiet, grey, blue = "#0b0b0b", "#52514e", "#c9c8c2", "#2a78d6"

    def save(fig, name):
        fig.savefig(folder / name, metadata={"Date": None}, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    det = list(out["detectors"].items())
    fig, ax = plt.subplots(figsize=(8, 6.4))
    for y, (name, r) in enumerate(det):
        lo, hi = r["rank_90"]
        c = blue if name in ("sub_knn", "matrix_profile") else grey
        ax.plot([lo, hi], [y, y], color=c, lw=7, alpha=0.6, solid_capstyle="round")
        ax.plot(r["median_rank"], y, "o", ms=8, mfc="white", mec=quiet, mew=1.4)
        ax.plot(r["rank"], y, "o", ms=4.5, color=ink)
        ax.text(
            23.4,
            y,
            f"{lo:g}" if lo == hi else f"{lo:g} to {hi:g}",
            va="center",
            ha="right",
            color=quiet,
        )
    ax.set(
        yticks=range(len(det)),
        xticks=[1, 5, 10, 15, 21],
        xlim=(0.2, 23.5),
        ylim=(len(det) - 0.4, -0.6),
    )
    ax.set_yticklabels([n for n, _ in det], color=ink)
    ax.set_xlabel("rank", color=quiet)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.grid(axis="x", color="#e8e8e6")
    ax.set_axisbelow(True)
    fig.suptitle("Only sub_knn holds its place at the top", x=0.02, ha="left", fontsize=13, y=1.02)
    n = out["n_specifications"]["all"]
    note = f"Bar: middle 90% of {n:,} evaluation settings.  Dot: leaderboard (v0.4).  Ring: median."
    fig.text(0.02, 0.965, note, color=quiet)

    axes = [ax]
    names = {
        "aggregation": "aggregation",
        "label": "label shift",
        "duplicates": "TSB-AD copies",
        "align": "score alignment",
        "chance": "chance correction",
        "buffer": "buffer width",
        "family": "UCR variants",
    }
    fig2, ax = plt.subplots(figsize=(8, 3.6))
    axes.append(ax)
    rows = sorted(
        ((v["mean"] * 100, names[k]) for k, v in out["flips_by_choice"].items()), reverse=True
    )
    for y, (v, _) in enumerate(rows):
        ax.barh(y, v, height=0.55, color=blue if y == 0 else grey)
        ax.text(19.3, y, f"{v:.1f}%", va="center", ha="right", color=ink)
    for key, label in (
        ("series", "series drawn again"),
        ("sources", "source datasets drawn again"),
    ):
        v = out["flips_by_resampling"]["macro"][key] * 100
        ax.axvline(v, color=quiet, lw=1, ls=(0, (4, 3)))
        ax.text(v + 0.15, -0.75, f"{label}: {v:.1f}%", color=quiet, va="center")
    ax.set(yticks=range(len(rows)), xticks=[], xlim=(0, 19.5), ylim=(len(rows) - 0.4, -1.1))
    ax.set_yticklabels([n for _, n in rows], color=ink)
    top = rows[0]
    title = f"Changing the {top[1]} alone reverses {top[0]:.0f}% of detector pairs"
    fig2.suptitle(title, x=0.02, ha="left", fontsize=13, y=1.04)
    fig2.text(
        0.02, 0.93, "Share of pairs that change order when only this choice changes.", color=quiet
    )
    for a in axes:
        a.tick_params(length=0, labelcolor=quiet)
        for side in a.spines.values():
            side.set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(quiet)
    for a in axes:
        a.tick_params(axis="y", labelcolor=ink)
    save(fig, "rank_sensitivity_ranges.svg")
    save(fig2, "rank_sensitivity_choices.svg")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores", type=Path, help="output folder of score_multiverse.py")
    p.add_argument("--overlap-file", type=Path, default=Path("benchmarks/dataset_overlap.json"))
    p.add_argument("--json", type=Path, default=Path("benchmarks/rank_sensitivity.json"))
    p.add_argument("--specs", type=Path, help="ranks under every specification (parquet)")
    p.add_argument("--figures", type=Path, help="folder for the two figures (needs matplotlib)")
    a = p.parse_args()
    if a.scores:
        out, specs = analyse(*load(a.scores), load_overlap_exclusions(a.overlap_file))
        a.json.write_text(json.dumps(out, indent=1) + "\n")
        print(f"summary -> {a.json}")
        if a.specs:
            specs.to_parquet(a.specs, index=False, compression="zstd")
            print(f"{len(specs)} specifications -> {a.specs}")
    elif not a.figures:
        p.error("--scores is required (or --figures to redraw from an existing --json)")
    if a.figures:
        figures(json.loads(a.json.read_text()), a.figures)


if __name__ == "__main__":
    main()
