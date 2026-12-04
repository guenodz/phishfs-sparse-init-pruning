"""Write every paper table and figure from the raw run records.

    uv run python -m phishfs.analysis --results results [--config configs/full.yaml]

The method lists (main_methods, reference_method, sweep_methods) come from the config; without
--config the built-in config.DEFAULTS are used. With reference_method null the analysis skips
the reference-based outputs (Wilcoxon table, significance markers) and prints a note; SHAP then
uses shap_method's masks if it is set. With enhancement_pairs non-empty (phase 3) the
pre-registered confirmatory outputs are written too (see phishfs.analysis.confirm).

Tables go to <results>/tables/*.tex and figures to <results>/figures/*.pdf. Everything except
SHAP and the PhiUSIIL saturation analysis is computed from the records alone; those two also
need --config and the dataset on disk, and are skipped with a note otherwise.
"""
# Import order matters: phishfs (lightgbm -> xgboost -> torch) must come first.
import phishfs  # noqa: F401  isort: skip

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phishfs.analysis import compare, confirm, figures, success, tables
from phishfs.analysis.common import (DATASET_ORDER, PRIMARY_CLF, SECONDARY_CLFS,
                                     method_label, order, write_text)
from phishfs.analysis.load import (check_pairing, load_feature_names, load_histories,
                                   load_masks, load_progress, load_runs, provenance_summary)
from phishfs.config import default_config, load_config
from phishfs.data.preprocess import _cache_paths, _fingerprint
from phishfs.data.registry import REGISTRY
from phishfs.methods import CORES, parse_method


def data_available(dataset: str, data_dir) -> bool:
    """True if load_clean can run without downloading (valid cache or raw file on disk)."""
    pq, js = _cache_paths(dataset, data_dir)
    if pq.exists() and js.exists():
        try:
            if json.loads(js.read_text()).get("fingerprint") == _fingerprint(dataset):
                return True
        except ValueError:
            pass
    spec = REGISTRY.get(dataset)
    return spec is not None and (Path(data_dir) / "raw" / spec.filename).exists()


def _at_alpha(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    return df[np.isclose(df["alpha"], alpha)]


def record_outputs(results: Path, cfg: dict, alpha: float, tdir: Path,
                   fdir: Path) -> pd.DataFrame:
    """Every table and figure that needs only the run records; returns the main-block rows.

    The method lists come from cfg: main_methods (rows, ranks, metaheuristics = all of them
    except mi, l1lr, all), reference_method (comparisons; null skips them) and sweep_methods.
    """
    main_methods, reference = list(cfg["main_methods"]), cfg["reference_method"]
    ml = {"main_methods": main_methods, "reference": reference}  # shared table/figure kwargs
    main_df = _at_alpha(load_runs(results, "main"), alpha)
    if main_df.empty:
        print(f"no main-block records at alpha={alpha:g} under {results}; nothing to report")
        return main_df
    if not main_df["method"].isin(main_methods).any():
        print(f"no main-block records of main_methods {main_methods} under {results}; "
              "nothing to report")
        return main_df.iloc[0:0]
    comp = compare.vs_reference(main_df, reference, main_methods)
    write_text(tdir / "main_mcc_xgb.tex", tables.endpoint_table(main_df, comp, "mcc", **ml))
    write_text(tdir / "n_features.tex",
               tables.endpoint_table(main_df, comp, "n_selected", **ml))
    if reference is None:
        print("skipping wilcoxon_holm.tex: reference_method is null (no reference comparisons)")
    elif comp.empty:
        print(f"skipping wilcoxon_holm.tex: no {method_label(reference, reference=reference)} "
              "records to compare against")
    else:
        write_text(tdir / "wilcoxon_holm.tex", tables.wilcoxon_table(comp, **ml))
    for clf in [PRIMARY_CLF, *SECONDARY_CLFS]:
        if clf in set(main_df["classifier"]):
            write_text(tdir / f"secondary_{clf}.tex", tables.secondary_table(main_df, clf, **ml))
        else:
            print(f"skipping secondary_{clf}.tex: no {clf} results")
    env = load_env(results)
    write_text(tdir / "cost.tex", tables.cost_table(main_df, env, **ml))

    summary = compare.rank_summary(main_df, main_methods)
    if summary["n"]:
        write_text(tdir / "friedman.tex", tables.friedman_table(summary, reference))
        figures.save(figures.cd_figure(summary, reference), fdir / "cd_ranks.pdf")
    else:
        print("skipping friedman.tex / cd_ranks.pdf: no dataset has all main methods")
    if {"phiusiil", "phiusiil_nosim"} <= set(main_df["dataset"]):
        write_text(tdir / "saturation_sidebyside.tex", tables.sidebyside_table(main_df, **ml))
    else:
        print("skipping saturation_sidebyside.tex: needs phiusiil and phiusiil_nosim results")

    hist_main = load_histories(results, "main")
    abl_df = _at_alpha(load_runs(results, "ablation"), alpha)
    phase1_ablation_outputs(results, cfg, main_df, abl_df, alpha, tdir)
    phase2_outputs(results, cfg, main_df, abl_df, comp, alpha, tdir)
    if cfg["enhancement_pairs"]:
        confirm_outputs(results, cfg, main_df, tdir, fdir)

    datasets = order(main_df["dataset"].unique(), DATASET_ORDER)
    for ds in datasets:
        figures.save(figures.convergence_figure(hist_main, ds, alpha, **ml),
                     fdir / f"convergence_{ds}.pdf")

    sweep_df = load_runs(results, "sweep")
    if sweep_df.empty:
        print("skipping alpha_sweep.pdf / alpha_sweep_f1.pdf: no sweep-block records")
    else:
        for metric, name in (("mcc", "alpha_sweep"), ("f1", "alpha_sweep_f1")):
            figures.save(figures.alpha_sweep_figure(
                main_df, sweep_df, alpha, metric, cfg["sweep_methods"], reference),
                fdir / f"{name}.pdf")

    masks = load_masks(results, "main")
    names = load_feature_names(results, "main")
    write_text(tdir / "stability.tex", tables.stability_table(masks, alpha, **ml))
    write_text(tdir / "feature_agreement.tex",
               tables.feature_agreement_table(masks, names, alpha, main_methods))
    for ds in datasets:
        fig = figures.heatmap_figure(masks, ds, names[ds], alpha, **ml)
        if fig is None:
            print(f"skipping stability_heatmap_{ds}.pdf: no selecting method")
        else:
            figures.save(fig, fdir / f"stability_heatmap_{ds}.pdf")
    return main_df


def phase1_ablation_outputs(results: Path, cfg: dict, main_df: pd.DataFrame,
                            abl_df: pd.DataFrame, alpha: float, tdir: Path) -> None:
    """ABHHO's ablation (ablation.tex): only when bhho_xi is configured or has records."""
    if "bhho_xi" not in cfg["ablation_methods"] and "bhho_xi" not in set(abl_df["method"]):
        print("skipping ablation.tex: the ABHHO ablation (bhho_xi) is neither in "
              "ablation_methods nor in the ablation-block records")
        return
    abl = pd.concat([main_df[main_df["method"].isin(["abhho", "bhho"])], abl_df])
    if abl.empty:
        print("skipping ablation.tex: no abhho, bhho or ablation-block records")
        return
    if abl_df.empty:
        print("note: no ablation-block records; ablation.tex shows BHHO and ABHHO only")
    write_text(tdir / "ablation.tex", tables.ablation_table(
        abl, {**load_progress(results, "main"), **load_progress(results, "ablation")},
        alpha, cfg["reference_method"]))


def _is_phase2_reference(reference) -> bool:
    """True for an enhanced-core reference (<core>_e or <core>_e23 with its parameters)."""
    if reference is None:
        return False
    core, _, variant = parse_method(reference).base.partition("_")
    return core in CORES and variant in ("e", "e23")


def phase2_outputs(results: Path, cfg: dict, main_df: pd.DataFrame, abl_df: pd.DataFrame,
                   comp: pd.DataFrame, alpha: float, tdir: Path) -> None:
    """success_criterion.{json,tex}, e_ablation.tex and ga_e_comparison.tex (spec 1, 7, 9);
    each is skipped with a note unless the reference is an enhanced core (phase 2)."""
    main_methods, reference = list(cfg["main_methods"]), cfg["reference_method"]
    if not _is_phase2_reference(reference):
        why = f"reference_method {reference!r} is not a phase-2 enhanced core (<core>_e/_e23)"
        for name in ("success_criterion", "e_ablation", "ga_e_comparison"):
            print(f"skipping {name}: {why}")
        return
    res = success.evaluate(main_df, reference, main_methods, datasets=cfg["datasets"],
                           comp=comp)
    res["alpha"] = alpha
    write_text(tdir / "success_criterion.json", json.dumps(res, indent=2) + "\n")
    write_text(tdir / "success_criterion.tex", success.success_table(res))
    if not res["complete"]:
        print("WARNING: incomplete results for the success criterion (missing datasets "
              f"{res['datasets_missing']}; see missing_methods in success_criterion.json); "
              "a missing dataset or method counts as not met")
    print(f"success criterion: C1 {res['c1_count']}/{len(res['datasets'])}, "
          f"C2 {res['c2_count']}, C2' {res['c2p_count']} -> overall "
          f"{'SUCCESS' if res['overall'] else 'NOT MET'}")

    abl_methods = list(cfg["ablation_methods"])
    bad = tables.ablation_param_mismatches(reference, abl_methods)
    if bad:
        print(f"ERROR: ablation_methods {bad} do not carry the reference's rho/s "
              f"({reference}); skipping e_ablation and ga_e_comparison (labels would mislead)")
        return
    write_text(tdir / "e_ablation.tex", tables.e_ablation_table(
        main_df, abl_df, load_progress(results, "main"), load_progress(results, "ablation"),
        alpha, reference, abl_methods))

    ga_e = [m for m in abl_methods if parse_method(m).base == "ga_e"]
    if len(ga_e) != 1:
        print(f"skipping ga_e_comparison: need exactly one ga_e id in ablation_methods, "
              f"found {ga_e}")
        return
    gcomp = compare.vs_other(main_df, abl_df, reference, ga_e[0])
    if gcomp.empty:
        print(f"skipping ga_e_comparison: no dataset has both {reference} (main block) and "
              f"{ga_e[0]} (ablation block) records")
        return
    write_text(tdir / "ga_e_comparison.tex", tables.ga_e_table(gcomp, reference, ga_e[0]))


def _json_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame rows as JSON-safe dicts (NaN -> null, numpy scalars -> Python)."""
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({k: (None if isinstance(v, float) and np.isnan(v) else
                        v.item() if isinstance(v, np.generic) else v) for k, v in rec.items()})
    return out


def confirm_outputs(results: Path, cfg: dict, main_df: pd.DataFrame, tdir: Path,
                    fdir: Path) -> None:
    """The pre-registered confirmatory analysis (phase 3; spec 5-7); only called when
    enhancement_pairs is non-empty. See phishfs.analysis.confirm."""
    pairs, datasets = [list(p) for p in cfg["enhancement_pairs"]], list(cfg["datasets"])
    extra = sorted(set(main_df["dataset"]) - set(datasets))
    if extra:
        print(f"note: datasets {extra} are not in the config's datasets; they are not part of "
              "the confirmatory analysis")
    paired = confirm.paired_enhancement(main_df, pairs, datasets)
    write_text(tdir / "paired_enhancement.json",
               json.dumps(_json_records(paired), indent=2) + "\n")
    write_text(tdir / "paired_enhancement.tex", confirm.paired_table(paired))
    res = confirm.confirmatory_success(paired, datasets, runs=int(cfg["runs"]))
    res["alpha"] = float(cfg["alpha"])
    res["pairs"] = pairs
    write_text(tdir / "confirmatory_success.json", json.dumps(res, indent=2) + "\n")
    write_text(tdir / "confirmatory_success.tex", confirm.success_table(res))
    write_text(tdir / "enhanced_ranks.tex", confirm.enhanced_ranks_table(main_df, pairs, datasets))
    figures.save(confirm.feature_reduction_figure(paired), fdir / "feature_reduction.pdf")
    write_text(results / "exploratory_note.md", confirm.EXPLORATORY_NOTE)
    if not res["complete"]:
        print("WARNING: incomplete results for the confirmatory analysis (missing datasets "
              f"{res['datasets_missing']}; {len(res['missing_cells'])} missing optimizer x "
              f"dataset cells; {len(res['short_cells'])} endpoint cells with fewer than "
              f"{res['runs']} valid run pairs; see confirmatory_success.json); a missing cell "
              "counts as failed, a short cell is tested on the pairs it has")
    per = ", ".join(f"{v['label']} {v['n_datasets_succeeding']}/{len(res['datasets'])}"
                    for v in res["optimizers"].values())
    print(f"confirmatory verdict: {res['n_optimizers_succeeding']}/{len(res['optimizers'])} "
          f"optimizers succeed (need {res['min_optimizers']}; per optimizer H1&H2 datasets, "
          f"need {res['min_datasets']}: {per}) -> headline "
          f"{'SUCCESS' if res['headline'] else 'NOT MET'}")


def data_outputs(results: Path, cfg: dict, main_df: pd.DataFrame, tdir: Path, fdir: Path) -> None:
    """SHAP per dataset and the PhiUSIIL saturation analysis (need the data on disk)."""
    from phishfs.analysis import saturation, shap_analysis  # shap is slow to import

    alpha = float(cfg["alpha"])
    reference = cfg["reference_method"]
    if reference is None and cfg.get("shap_method") is not None:
        # no reference: SHAP explains shap_method's >= 50 % subset (spec 6, enhanced GA)
        reference = cfg["shap_method"]
        ref_name = method_label(reference)
    else:
        ref_name = None if reference is None else method_label(reference, reference=reference)
    masks = load_masks(results, "main")
    names = load_feature_names(results, "main")
    for ds in order(main_df["dataset"].unique(), DATASET_ORDER):
        if reference is None:
            print(f"skipping SHAP for {ds}: reference_method and shap_method are null")
        elif (ds, reference, alpha) not in masks:
            print(f"skipping SHAP for {ds}: no {ref_name} records")
        elif not data_available(ds, cfg["data_dir"]):
            print(f"skipping SHAP for {ds}: data not available under {cfg['data_dir']}")
        else:
            shap_analysis.run_shap(ds, masks[(ds, reference, alpha)], names[ds], cfg, tdir, fdir,
                                   ref_name)
    ds = saturation.DATASET
    if ds not in set(main_df["dataset"]) | set(cfg["datasets"]):
        print(f"skipping saturation: {ds} is neither in the results nor in the config")
    elif not data_available(ds, cfg["data_dir"]):
        print(f"skipping saturation: {ds} data not available under {cfg['data_dir']}")
    else:
        saturation.run_saturation(cfg, tdir, fdir)


def load_env(results: Path) -> dict | None:
    """Newest env/launch-*.json, else the legacy env/env.json, else None."""
    launches = sorted((results / "env").glob("launch-*.json"),
                      key=lambda p: p.stem)  # newest launch last
    legacy = results / "env" / "env.json"
    path = launches[-1] if launches else legacy if legacy.exists() else None
    return json.loads(path.read_text()) if path else None


def report_provenance(results: Path) -> None:
    """Print one stderr line per (git_hash, config_hash, git_dirty); flag mixed or dirty."""
    summary = provenance_summary(results)
    for s in summary:
        print(f"provenance: git={s['git_hash']} config={s['config_hash']} "
              f"dirty={s['git_dirty']} records={s['n']}", file=sys.stderr)
    if len(summary) > 1:
        print(f"MIXED PROVENANCE: {len(summary)} distinct (git_hash, config_hash, git_dirty) "
              "combinations in the results; tables mix code or settings.", file=sys.stderr)
    elif any(s["git_dirty"] for s in summary):
        print("DIRTY PROVENANCE: records were produced from a dirty working tree.",
              file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="phishfs.analysis")
    ap.add_argument("--results", required=True, help="results directory (contains raw/)")
    ap.add_argument("--config", help="experiment YAML: method lists, alpha; needed for SHAP and "
                    "saturation. Without it config.DEFAULTS are used.")
    args = ap.parse_args(argv)

    results = Path(args.results)
    try:
        check_pairing(results)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(4)
    report_provenance(results)
    cfg = load_config(args.config) if args.config else default_config()
    alpha = float(cfg["alpha"])
    tdir, fdir = results / "tables", results / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    main_df = record_outputs(results, cfg, alpha, tdir, fdir)
    if main_df.empty:
        return 1
    if not args.config:
        print("skipping SHAP and saturation: no --config given")
    else:
        data_outputs(results, cfg, main_df, tdir, fdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
