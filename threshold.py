"""Adaptive re-ranking with a hard threshold on the number of inliers with the top-1.

A query is "hard" when inliers(query, top-1) < t: only hard queries are re-ranked
(top-K reordered by inliers); easy queries keep the retrieval order.

Two modes:
  * sweep (default): sweep t over --z_path/--matches_dir (one or more datasets, which are
    concatenated, e.g. SVOX-sun train + SVOX-night train), plot R@1 and % re-ranked vs t,
    and pick the t with the best R@1 (cheapest one on ties). If --val_* is given, the
    chosen t is also reported on the validation set.
  * --fixed_threshold t: evaluate a threshold chosen earlier (use this on the test sets).
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt

import load_data as ld

RECALL_VALUES = (1, 5, 10, 20)


# ----------------------------
# Adaptive reranking
# ----------------------------
def adaptive_rerank_preds(run: dict, threshold: float) -> np.ndarray:
    """Re-rank only queries whose top-1 inlier count is below the threshold."""
    return ld.apply_adaptive(run["pred_retrieval"], run["pred_reranked"], run["inliers_top1"] < threshold)


def sweep_thresholds(run: dict, thresholds: np.ndarray):
    """Return {n: array of R@n over thresholds} and the fraction of re-ranked queries per threshold."""
    rec = {n: [] for n in RECALL_VALUES}
    frac = []
    for t in thresholds:
        r = ld.recalls(adaptive_rerank_preds(run, t), run["positives"], RECALL_VALUES)
        for n in RECALL_VALUES:
            rec[n].append(r[n])
        frac.append(float(np.mean(run["inliers_top1"] < t)))
    return {n: np.array(v) for n, v in rec.items()}, np.array(frac)


def make_thresholds(inliers_top1: np.ndarray, mode: str, num: int) -> np.ndarray:
    """Candidate thresholds. max+1 is always included so that 'rerank everything' is reachable."""
    hi = float(np.ceil(inliers_top1.max())) + 1.0
    if mode == "quantiles":
        t = np.quantile(inliers_top1, np.linspace(0.0, 1.0, num))
    elif mode == "range":
        t = np.linspace(float(np.floor(inliers_top1.min())), hi, num)
    else:
        raise ValueError("threshold_mode must be one of: quantiles, range")
    return np.unique(np.append(t, hi))


def select_threshold(thresholds, r1, frac, eps=0.0):
    """Cheapest threshold whose R@1 is within eps of the best R@1."""
    ok = r1 >= np.max(r1) - eps - 1e-12
    idx = np.flatnonzero(ok)[np.argmin(frac[ok])]
    return int(idx)


# ----------------------------
# Plots
# ----------------------------
def plot_inliers_hist(plots_dir, inliers_top1, correct, title):
    plt.figure()
    plt.hist(inliers_top1[correct], bins=30, alpha=0.7, label=f"Correct @1 (n={int(correct.sum())})")
    plt.hist(inliers_top1[~correct], bins=30, alpha=0.7, label=f"Wrong @1 (n={int((~correct).sum())})")
    plt.xlabel("num_inliers (top-1 retrieved pair)")
    plt.ylabel("count")
    plt.title(f"{title}: inliers(top1) correct vs wrong")
    plt.legend()
    ld.save_fig(plots_dir, f"{title}_hist.png")


def plot_sweep(plots_dir, thresholds, r1, frac_reranked, title):
    plt.figure()
    plt.plot(thresholds, 100 * r1)
    plt.xlabel("inliers threshold t")
    plt.ylabel("Adaptive R@1 (%)")
    plt.title(f"{title} — R@1 vs threshold")
    ld.save_fig(plots_dir, f"{title}_r1_vs_threshold.png")

    plt.figure()
    plt.plot(thresholds, 100 * frac_reranked)
    plt.xlabel("inliers threshold t")
    plt.ylabel("% queries reranked")
    plt.title(f"{title} — Rerank fraction vs threshold")
    ld.save_fig(plots_dir, f"{title}_rerank_frac_vs_threshold.png")


# ----------------------------
# Reporting
# ----------------------------
def print_baselines(name, run):
    inl = run["inliers_top1"]
    print(f"\n[{name}]  ({len(inl)} queries)")
    print(f"Retrieval-only: {ld.format_recalls(ld.recalls(run['pred_retrieval'], run['positives'], RECALL_VALUES))}")
    print(f"Always-rerank:  {ld.format_recalls(ld.recalls(run['pred_reranked'], run['positives'], RECALL_VALUES))}")
    print(f"Inliers(top1): min={inl.min():.1f}, median={np.median(inl):.1f}, max={inl.max():.1f}")


def print_adaptive(run, t, args, label):
    frac = float(np.mean(run["inliers_top1"] < t))
    r = ld.recalls(adaptive_rerank_preds(run, t), run["positives"], RECALL_VALUES)
    t_adapt = ld.adaptive_time_per_query(frac, args.t_rerank, args.num_preds, args.t_retrieval)
    t_always = ld.always_rerank_time(args.t_rerank, args.t_retrieval)
    print(f"\n{label}:")
    print(f"  t = {t:.2f}")
    print(f"  Adaptive:     {ld.format_recalls(r)}")
    print(f"  % reranked  = {100 * frac:.1f}")
    print(f"  Time/query  = {t_adapt:.3f}s (always-rerank: {t_always:.3f}s, saved {100 * (1 - t_adapt / t_always):.1f}%)")


# ----------------------------
# Main runner
# ----------------------------
def main(args):
    if len(args.z_path) != len(args.matches_dir):
        raise ValueError("--z_path and --matches_dir must have the same number of entries")
    run = ld.concat_runs([ld.load_run(z, m) for z, m in zip(args.z_path, args.matches_dir)])
    name = args.dataset_name
    print_baselines(name, run)

    if args.fixed_threshold is not None:  # test sets
        print_adaptive(run, args.fixed_threshold, args, "Fixed threshold evaluation")
        return

    plot_inliers_hist(args.plots_dir, run["inliers_top1"], run["correct_top1"], name)

    thresholds = make_thresholds(run["inliers_top1"], args.threshold_mode, args.num_thresholds)
    rec, frac = sweep_thresholds(run, thresholds)

    plot_sweep(args.plots_dir, thresholds, rec[1], frac, name)
    ld.plot_accuracy_cost(frac, rec[1], f"{name} — Accuracy–cost trade-off", plots_dir=args.plots_dir, prefix=name)
    ld.plot_time_tradeoff(frac, args.t_rerank, args.t_retrieval, args.num_preds,
                          f"{name} — Time savings", plots_dir=args.plots_dir, prefix=name)

    best = select_threshold(thresholds, rec[1], frac, args.tradeoff_eps)
    best_t = float(thresholds[best])
    print_adaptive(run, best_t, args, f"Best threshold on {name} (max R@1, cheapest on ties)")

    if args.val_z_path:
        val = ld.load_run(args.val_z_path, args.val_matches_dir)
        print_baselines(f"{name} -> VAL", val)
        print_adaptive(val, best_t, args, "Chosen threshold on validation")


def build_arg_parser():
    p = argparse.ArgumentParser(description="Adaptive reranking using num_inliers on top-1.")
    p.add_argument("--z_path", type=str, nargs="+", required=True,
                   help="z_data.torch file(s). Several files are concatenated (e.g. SVOX sun + night train).")
    p.add_argument("--matches_dir", type=str, nargs="+", required=True,
                   help="Folder(s) of per-query match .torch files, same order as --z_path.")
    p.add_argument("--dataset_name", type=str, default="Dataset")

    p.add_argument("--val_z_path", type=str, default=None, help="Optional validation z_data.torch")
    p.add_argument("--val_matches_dir", type=str, default=None, help="Optional validation matches folder")

    p.add_argument("--t_rerank", type=float, required=True,
                   help="Measured matching time per query over all --num_preds candidates (from match_queries_preds.py).")
    p.add_argument("--t_retrieval", type=float, default=0.0, help="Optional retrieval-only time per query.")
    p.add_argument("--num_preds", type=int, default=20, help="Number of candidates re-ranked (K).")

    p.add_argument("--threshold_mode", type=str, choices=["quantiles", "range"], default="quantiles")
    p.add_argument("--num_thresholds", type=int, default=41, help="Number of thresholds to sweep.")
    p.add_argument("--tradeoff_eps", type=float, default=0.0,
                   help="Accept thresholds whose R@1 is within eps of the best, then pick the cheapest.")
    p.add_argument("--fixed_threshold", type=float, default=None,
                   help="If set, skip the sweep and evaluate this threshold (test sets).")
    p.add_argument("--plots_dir", type=str, default=None, help="If set, save plots as PNGs into this folder.")
    return p


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
