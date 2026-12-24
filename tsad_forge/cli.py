"""TSAD-Forge CLI.

tsad-forge run --model dummy --data synthetic
tsad-forge run --model zscore --data path/to/your.csv        # BYOD
tsad-forge detect path/to/your.csv                          # segments worth a look
tsad-forge download <dataset>
tsad-forge list models|datasets
tsad-forge results pack|verify|fetch   # 결과 스냅샷 (GitHub Release 자산)
tsad-forge archive validate|render|scan # 연구 아카이브 원장
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from tsad_forge.runner.protocols import DEFAULT_PROTOCOL, PROTOCOLS, protocol_defaults

if TYPE_CHECKING:
    import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tsad-forge", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a single experiment (fit → score → threshold → metrics)")
    # 기본값은 None: 명시한 플래그만 --config 값을 덮어쓴다 (미지정 플래그가 config의
    # model/data/seed를 기본값으로 조용히 덮던 버그 수정). 최종 기본값은
    # runner.experiment.DEFAULT_CONFIG (model=dummy, data=synthetic, seed=0).
    run.add_argument("--model", default=None, help="registered model name (default: dummy)")
    run.add_argument(
        "--data",
        default=None,
        help="registered dataset name or CSV/parquet path (default: synthetic)",
    )
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--config", type=Path, help="YAML config file (CLI flags override it)")
    run.add_argument("--results-dir", default=None, help="default: benchmarks/results")
    run.add_argument(
        "--device",
        default=None,
        help="auto | cpu | cuda | cuda:N | mps (torch models only; default: auto; "
        "auto never picks mps)",
    )
    run.add_argument(
        "--sliding-window",
        default=None,
        help="VUS buffer width: integer, or 'auto' for per-series ACF period (default: 100)",
    )
    run.add_argument(
        "--threshold",
        choices=["conformal", "spot", "dspot", "quantile"],
        default=None,
        help="threshold method (default: conformal, calibrated on the train scores; "
        "quantile is a fixed fraction of the TEST scores)",
    )
    run.add_argument(
        "--threshold-alpha",
        type=float,
        default=None,
        help="target false-alarm rate of the conformal threshold (default 0.01)",
    )
    run.add_argument(
        "--threshold-q",
        type=float,
        default=None,
        help="quantile: test-score quantile (default 0.99); spot/dspot: tail probability "
        "(default 1e-4). Without --threshold this selects the quantile method",
    )
    run.add_argument(
        "--score-alignment",
        choices=["center", "end", "max", "native"],
        default=None,
        help="where a window's score goes: center (default), end (causal), max over covering "
        "windows, or native (each detector's v0.3 rule)",
    )
    run.add_argument(
        "--protocol",
        choices=sorted(PROTOCOLS),
        default=None,
        help=f"evaluation defaults for alignment and threshold (default: {DEFAULT_PROTOCOL}); "
        "overrides the config file, more specific flags override it",
    )
    run.add_argument(
        "--force", action="store_true", help="rerun even if a result exists (disable resume)"
    )
    run.add_argument(
        "--legacy-pa",
        action="store_true",
        help="ALSO compute PA-F1 (inflated legacy metric; a warning is attached)",
    )
    run.add_argument(
        "--data-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="loader kwarg, repeatable (e.g. --data-param machine=machine-1-1)",
    )

    dt = sub.add_parser(
        "detect", help="list alarm segments of an unlabeled CSV/parquet, with telemetry evidence"
    )
    dt.add_argument("data", type=Path, help="CSV/parquet; numeric columns are channels")
    dt.add_argument("--model", default="ewma", help="registered model name (default: ewma)")
    dt.add_argument(
        "--alpha", type=float, default=0.01, help="target false-alarm rate on normal data"
    )
    dt.add_argument(
        "--train-ratio", type=float, default=0.3, help="leading share assumed normal (default 0.3)"
    )
    dt.add_argument(
        "--train-end", default=None, help="timestamp that ends the normal span (overrides ratio)"
    )
    dt.add_argument(
        "--min-run", type=int, default=6, help="samples of one repeated value that count as frozen"
    )
    dt.add_argument(
        "--merge-gap", type=int, default=1, help="join alarms at most this many samples apart"
    )
    dt.add_argument(
        "--train-sensitivity",
        action="store_true",
        help="repeat on halves and three quarters of the normal span; show which alarms hold",
    )
    dt.add_argument(
        "--compare-train-end",
        action="append",
        default=[],
        metavar="TIMESTAMP",
        help="also repeat with training that ends here (repeatable; not later than --train-end)",
    )
    dt.add_argument("--seed", type=int, default=0)
    dt.add_argument("--out", type=Path, default=None, help="write segments to .csv or .json")

    dl = sub.add_parser("download", help="download a public dataset with checksum manifest")
    dl.add_argument("dataset")
    dl.add_argument(
        "--data-dir", default=None, help="data root (default: $TSAD_FORGE_DATA or ./data)"
    )
    dl.add_argument(
        "--subset",
        default=None,
        help="comma-separated subset (e.g. smd machines, skab groups, nab files)",
    )

    ls = sub.add_parser("list", help="list registered models or datasets")
    ls.add_argument("what", choices=["models", "datasets"])

    rs = sub.add_parser("results", help="pack / verify / fetch result snapshots (release assets)")
    rsub = rs.add_subparsers(dest="action", required=True)
    pk = rsub.add_parser("pack", help="bundle a results dir into an immutable snapshot")
    pk.add_argument("--results-dir", default="benchmarks/results")
    pk.add_argument("--name", required=True, help="snapshot name, e.g. full-v0.3.0")
    pk.add_argument("--out", default="dist/snapshots")
    pk.add_argument("--with-scores", action="store_true", help="include raw score npz files")
    pk.add_argument(
        "--license-gate",
        action="store_true",
        help="leave out runs and scores of TSB-AD sources without a verified license",
    )
    pk.add_argument(
        "--part-size-mb",
        type=int,
        default=1800,
        help="max size of each scores-NNN.zip in MiB (GitHub Release assets must be < 2 GiB)",
    )
    vf = rsub.add_parser("verify", help="check a snapshot against its MANIFEST sha256")
    vf.add_argument("snapshot")
    ft = rsub.add_parser("fetch", help="download + verify + unpack a published snapshot")
    ft.add_argument("--base-url", required=True, help=".../releases/download/<tag>")
    ft.add_argument("--dest", required=True, help="results dir to unpack into")

    rc = rsub.add_parser(
        "rescore",
        help="recompute metrics from stored raw scores and compare with the stored values",
    )
    rc.add_argument("--results-dir", default="benchmarks/results")
    rc.add_argument("--scores-dir", default=None, help="default: <results-dir>/scores")
    rc.add_argument("--models", default=None, help="comma-separated model names")
    rc.add_argument("--limit", type=int, default=None, help="only the first N runs")
    rc.add_argument("--tol", type=float, default=1e-6)
    rc.add_argument("--out", default=None, help="write the per-metric comparison here (parquet)")
    rc.add_argument(
        "--report-only", action="store_true", help="exit 0 even when stored metrics differ"
    )

    ar = sub.add_parser("archive", help="research archive ledger (archive/papers.yaml)")
    asub = ar.add_subparsers(dest="action", required=True)
    asub.add_parser("validate", help="check ledger schema and model/card consistency")
    rd = asub.add_parser("render", help="write the archive page")
    rd.add_argument("--out", default="docs/archive.md")
    sc = asub.add_parser("scan", help="list recent arXiv TSAD papers missing from the ledger")
    sc.add_argument("--days", type=int, default=8)
    sc.add_argument("--max-results", type=int, default=100)
    sc.add_argument("--out", default=None, help="write markdown here (default: stdout)")

    viz = sub.add_parser("viz", help="generate all charts + leaderboard from results")
    viz.add_argument("--results-dir", default="benchmarks/results")
    viz.add_argument("--out-dir", default="docs/assets/charts")
    viz.add_argument("--data-dir", default="data")
    viz.add_argument("--leaderboard-out", default="docs/leaderboard/lite.md")
    viz.add_argument(
        "--profile",
        choices=["lite", "full"],
        default="lite",
        help="leaderboard wording/aggregation (full: per-dataset table + macro mean)",
    )
    viz.add_argument(
        "--overlap-file",
        default=None,
        help="benchmarks/dataset_overlap.json: count each underlying series once "
        "(drops TSB-AD copies of standalone entities from charts and the primary aggregate)",
    )
    viz.add_argument(
        "--no-variant-families",
        action="store_true",
        help="count UCR copies of one recording as separate entities (v0.3 behavior)",
    )
    viz.add_argument("--catalog-out", default="docs/models.md", help="model catalog page")

    return p


def _threshold_flags(args: argparse.Namespace) -> dict | None:
    """--threshold / --threshold-q / --threshold-alpha -> config의 threshold (없으면 None)."""
    q, alpha = args.threshold_q, args.threshold_alpha
    method = args.threshold or (
        "quantile" if q is not None else "conformal" if alpha is not None else None
    )
    if method is None:
        return None
    if q is not None and method == "conformal":
        raise SystemExit("--threshold-q does not apply to conformal; use --threshold-alpha")
    if alpha is not None and method != "conformal":
        raise SystemExit(f"--threshold-alpha applies to conformal, not {method}")
    return {
        "method": method,
        **({"q": q} if q is not None else {}),
        **({"alpha": alpha} if alpha is not None else {}),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "list":
        if args.what == "models":
            from tsad_forge.models.registry import list_models

            for name in list_models():
                print(name)
        else:
            from tsad_forge.data.registry import list_datasets

            for name in list_datasets():
                print(name)
        return 0

    if args.command == "detect":
        return _detect(args)

    if args.command == "download":
        from tsad_forge.data.download import download_dataset

        subset = args.subset.split(",") if args.subset else None
        download_dataset(args.dataset, data_dir=args.data_dir, subset=subset)
        return 0

    if args.command == "archive":
        from tsad_forge import archive

        papers = archive.load_ledger()
        if args.action == "validate":
            errors = archive.validate_ledger(papers)
            print("ledger OK" if not errors else "\n".join(errors))
            return 1 if errors else 0
        if args.action == "render":
            print(f"archive page: {archive.save_render(papers, args.out)}")
            return 0
        entries = archive.parse_arxiv_atom(archive.fetch_arxiv(args.max_results))
        md = archive.candidates_markdown(
            archive.new_candidates(entries, papers, args.days), args.days
        )
        if args.out:
            Path(args.out).write_text(md)
        else:
            print(md or f"no new candidates in the last {args.days} days")
        return 0

    if args.command == "results":
        from tsad_forge.runner import snapshot as snap

        if args.action == "rescore":
            from tsad_forge.runner import rescore as rsc

            models = set(args.models.split(",")) if args.models else None
            report = rsc.rescore_dir(
                args.results_dir, args.scores_dir, models, args.limit, args.tol
            )
            summary = rsc.summarize(report)
            n_runs = report["run_id"].nunique() if len(report) else 0
            print(f"rescored {n_runs} run(s) from stored scores (tolerance {args.tol:g})")
            if not summary.empty:
                print(summary.to_string(index=False))
            if args.out and len(report):
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                report.to_parquet(args.out)
                print(f"comparison written to {args.out}")
            bad = int((~report["ok"]).sum()) if len(report) else 0
            if n_runs == 0:
                print("no runs with stored scores found", file=sys.stderr)
                return 1
            if bad and not args.report_only:
                print(f"{bad} metric value(s) differ from the stored results", file=sys.stderr)
                return 1
            return 0

        if args.action == "pack":
            path = snap.pack_snapshot(
                args.results_dir,
                args.out,
                args.name,
                args.with_scores,
                part_bytes=args.part_size_mb * 2**20,
                license_gate=args.license_gate,
            )
            print(f"snapshot: {path}")
            parts = json.loads((path / snap.MANIFEST).read_text())["score_parts"]
            if parts:
                print(f"scores:   {len(parts)} part(s), {parts[0]} … {parts[-1]}")
            print(f"publish:  gh release upload <tag> {path}/*")
            return 0
        if args.action == "verify":
            problems = snap.verify_snapshot(args.snapshot)
            print("OK" if not problems else "\n".join(problems))
            return 1 if problems else 0
        dest = snap.fetch_snapshot(args.base_url, args.dest)
        print(f"unpacked into {dest} — run: tsad-forge viz --results-dir {dest}")
        return 0

    if args.command == "viz":
        from tsad_forge.viz.charts import generate_all
        from tsad_forge.viz.eda import generate_eda
        from tsad_forge.viz.leaderboard import save_leaderboard

        exclude = None
        families = not args.no_variant_families
        if args.overlap_file or args.profile == "full":
            from tsad_forge.runner.aggregation import load_entity_filter

            # full profile: license gate always on; duplicates dropped when the overlap file is given
            exclude = load_entity_filter(args.overlap_file, license_gate=True)
        generate_all(args.results_dir, args.out_dir, args.data_dir, exclude, families)
        generate_eda(Path(args.out_dir).parent / "eda", args.data_dir)
        lb = save_leaderboard(
            args.results_dir,
            args.leaderboard_out,
            profile=args.profile,
            overlap_file=args.overlap_file,
            variant_families=families,
        )
        print(f"leaderboard: {lb}")
        from tsad_forge.models.cards import save_catalog

        print(f"model catalog: {save_catalog(args.catalog_out)}")
        return 0

    if args.command == "run":
        from tsad_forge.runner.experiment import run_experiment

        overrides: dict = {}
        if args.config:
            overrides.update(yaml.safe_load(args.config.read_text()) or {})
        if args.protocol:
            overrides.update(protocol_defaults(args.protocol))
        flags = {
            "model": args.model,
            "data": args.data,
            "seed": args.seed,
            "results_dir": args.results_dir,
            "device": args.device,
            "legacy_pa": True if args.legacy_pa else None,
            "score_alignment": args.score_alignment,
        }
        if args.sliding_window is not None:
            sw = args.sliding_window
            flags["sliding_window"] = sw if sw == "auto" else int(sw)
        overrides.update({k: v for k, v in flags.items() if v is not None})
        threshold = _threshold_flags(args)
        if threshold:
            overrides["threshold"] = threshold
        if args.data_param:
            dp = {}
            for item in args.data_param:
                key, _, val = item.partition("=")
                dp[key] = int(val) if val.isdigit() else val
            overrides["data_params"] = dp
        run_experiment(overrides, force=args.force)
        return 0

    return 1


def _detect(args: argparse.Namespace) -> int:
    from tsad_forge.triage import SENSITIVITY_COLUMNS, detect

    if args.out and args.out.suffix.lower() not in {".csv", ".json"}:
        print(f"unsupported output type: {args.out.suffix} (use .csv or .json)", file=sys.stderr)
        return 2
    segments, summary = detect(
        args.data,
        model=args.model,
        alpha=args.alpha,
        train_ratio=args.train_ratio,
        train_end=args.train_end,
        min_run=args.min_run,
        merge_gap=args.merge_gap,
        seed=args.seed,
        train_sensitivity=args.train_sensitivity,
        compare_train_ends=args.compare_train_end,
    )
    print(
        f"{summary['n_segments']} alarm segment(s), {summary['n_check_telemetry']} of them "
        f"check_telemetry; {summary['flagged_share']:.1%} of {summary['n_test']} samples flagged"
    )
    if summary["frozen_samples_without_alarm"]:
        print(f"{summary['frozen_samples_without_alarm']} frozen sample(s) raised no alarm")
    if len(segments):
        shown = [c for c in segments.columns if c not in SENSITIVITY_COLUMNS]
        print(segments[shown].to_string(index=False))
    if "train_sensitivity" in summary:
        _print_sensitivity(segments, summary["train_sensitivity"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.suffix.lower() == ".json":
            payload = {"summary": summary, "segments": segments.to_dict(orient="records")}
            args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        else:
            segments.to_csv(args.out, index=False)
        print(f"written to {args.out}")
    return 0


def _print_sensitivity(segments: pd.DataFrame, sens: dict) -> None:
    import pandas as pd  # 다른 명령의 시작 속도를 위해 여기서 import한다

    counted, total = sens["n_windows_counted"], sens["n_windows"]
    print(f"\nSame test span, {total} other train window(s) inside the normal span:")
    columns = ["window", "n_train", "flagged_share", "counted", "alarms_held", "alarms_not_in_list"]
    print(pd.DataFrame(sens["windows"])[columns].round(3).to_string(index=False))
    if counted < total:
        print("not counted: a window that flags most of the test span confirms nothing")
    if segments.empty:
        return
    where = "start" if "start" in segments else "start_index"
    table = segments[[where, "triage", "windows_held", "rank"]].assign(
        rank_range=[f"{r.rank_min}-{r.rank_max}" for r in segments.itertuples()]
    )
    print("\n" + table.to_string(index=False))
    if counted:
        print(
            f"{sens['n_segments_held_in_all']} of {len(segments)} alarm(s) hold in all "
            f"{counted} counted window(s)"
        )
    if sens["n_pairs"]:
        print(
            f"{sens['n_pairs_reordered']} of {sens['n_pairs']} pair(s) of alarms change order "
            "in at least one window"
        )


if __name__ == "__main__":
    sys.exit(main())
