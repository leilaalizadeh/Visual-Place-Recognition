"""Adaptive re-ranking with a logistic-regression trigger.

Features per query:  x = [inliers(query, top-1),  d(q, top-2) - d(q, top-1)]
Label:               y = 1 if the retrieval top-1 is wrong (not within 25 m), else 0.
The model outputs p_wrong; a query is re-ranked when p_wrong > p0.

Protocol (as in the project brief):
  1. fit the model on the training set(s) (e.g. SVOX-sun train + SVOX-night train),
  2. sweep the cutoff p0 on the validation set and keep the cheapest p0 whose R@1 is
     within --tradeoff_eps of the best,
  3. apply the fixed model and p0 to the test set.
Because p_wrong is a probability of failure, the script also reports AUPRC (uncertainty).
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

import load_data as ld

RECALL_VALUES = (1, 5, 10, 20)


# ----------------------------
# Features
# ----------------------------
def build_features(run: dict):
    if run["distances"] is None:
        raise KeyError("z_data has no 'distances': re-run main.py with --save_for_uncertainty")
    margin = run["distances"][:, 1] - run["distances"][:, 0]  # large margin => confident retrieval
    X = np.stack([run["inliers_top1"], margin], axis=1)
    y = (~run["correct_top1"]).astype(int)  # 1 = top-1 wrong
    return X, y


def load_runs(z_paths, matches_dirs):
    if len(z_paths) != len(matches_dirs):
        raise ValueError("Each --*_z_path needs a matching --*_matches_dir")
    return ld.concat_runs([ld.load_run(z, m) for z, m in zip(z_paths, matches_dirs)])


# ----------------------------
# Logistic adaptive policy
# ----------------------------
def adaptive_preds_from_prob(run: dict, p_wrong: np.ndarray, p0: float) -> np.ndarray:
    """Use the re-ranked list if p_wrong > p0, else keep the retrieval list."""
    return ld.apply_adaptive(run["pred_retrieval"], run["pred_reranked"], p_wrong > p0)


def sweep_cutoffs(run: dict, p_wrong: np.ndarray, cutoffs: np.ndarray):
    rec = {n: [] for n in RECALL_VALUES}
    frac = []
    for p0 in cutoffs:
        r = ld.recalls(adaptive_preds_from_prob(run, p_wrong, p0), run["positives"], RECALL_VALUES)
        for n in RECALL_VALUES:
            rec[n].append(r[n])
        frac.append(float(np.mean(p_wrong > p0)))
    return {n: np.array(v) for n, v in rec.items()}, np.array(frac)


def choose_best_tradeoff(cutoffs, r1, frac, eps=0.001):
    """Cheapest cutoff whose R@1 is within eps of the best R@1."""
    ok = r1 >= np.max(r1) - eps - 1e-12
    idx = np.flatnonzero(ok)[np.argmin(frac[ok])]
    return float(cutoffs[idx])


# ----------------------------
# Plots
# ----------------------------
def plot_curves(cutoffs, rec, frac, title, plots_dir=None):
    plt.figure()
    for n in RECALL_VALUES:
        plt.plot(cutoffs, rec[n], label=f"R@{n}")
    plt.xlabel("probability cutoff p0 (rerank if p_wrong > p0)")
    plt.ylabel("Recall@K")
    plt.title(f"{title} — Recall@K vs cutoff")
    plt.legend()
    ld.save_fig(plots_dir, f"{title}_recall_vs_cutoff.png")

    plt.figure()
    plt.plot(cutoffs, 100 * frac)
    plt.xlabel("probability cutoff p0")
    plt.ylabel("% queries reranked")
    plt.title(f"{title} — Rerank fraction vs cutoff")
    ld.save_fig(plots_dir, f"{title}_rerank_frac_vs_cutoff.png")


def plot_pr_curve(y_true, scores, title, plots_dir=None):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title} — PR curve (AUPRC={average_precision_score(y_true, scores):.3f})")
    ld.save_fig(plots_dir, f"{title}_pr_curve.png")


def plot_uncertainty_hist(y_true, p_wrong, title, plots_dir=None, bins=30):
    plt.figure()
    plt.hist(p_wrong[y_true == 0], bins=bins, alpha=0.6, color="blue", edgecolor="black",
             label=f"Correct (y=0), n={int((y_true == 0).sum())}")
    plt.hist(p_wrong[y_true == 1], bins=bins, alpha=0.6, color="red", edgecolor="black",
             label=f"Wrong (y=1), n={int((y_true == 1).sum())}")
    plt.xlabel("uncertainty score p_wrong")
    plt.ylabel("count")
    plt.title(f"{title} — p_wrong distribution (correct vs wrong)")
    plt.legend()
    ld.save_fig(plots_dir, f"{title}_pwrong_hist.png")


# ----------------------------
# Reporting
# ----------------------------
def report(name, run, y, p_wrong, p0, args):
    use = p_wrong > p0
    frac = float(np.mean(use))
    t_adapt = ld.adaptive_time_per_query(frac, args.t_rerank, args.num_preds, args.t_retrieval)
    t_always = ld.always_rerank_time(args.t_rerank, args.t_retrieval)
    pos = run["positives"]
    print(f"\n[{name}]  ({len(y)} queries)")
    print(f"AUPRC (p_wrong vs top-1 wrong) = {average_precision_score(y, p_wrong):.3f}   "
          f"random baseline = {np.mean(y):.3f}")
    print(f"Retrieval-only: {ld.format_recalls(ld.recalls(run['pred_retrieval'], pos, RECALL_VALUES))}")
    print(f"Always-rerank:  {ld.format_recalls(ld.recalls(run['pred_reranked'], pos, RECALL_VALUES))}")
    print(f"Adaptive:       {ld.format_recalls(ld.recalls(adaptive_preds_from_prob(run, p_wrong, p0), pos, RECALL_VALUES))}")
    print(f"% reranked: {100 * frac:.1f}")
    print(f"Time/query: {t_adapt:.3f}s (always-rerank: {t_always:.3f}s, saved {100 * (1 - t_adapt / t_always):.1f}%)")


# ----------------------------
# Main
# ----------------------------
def main(args):
    # TRAIN (train2 kept for backward compatibility with the notebook commands)
    train_z = list(args.train_z_path) + ([args.train2_z_path] if args.train2_z_path else [])
    train_m = list(args.train_matches_dir) + ([args.train2_matches_dir] if args.train2_matches_dir else [])
    X_tr, y_tr = build_features(load_runs(train_z, train_m))
    model = Pipeline([
        ("scaler", StandardScaler()),
        # balanced weights: the share of wrong queries varies a lot across datasets and models
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_tr, y_tr)
    coef = model.named_steps["clf"].coef_[0]
    print(f"Trained on {len(y_tr)} queries ({100 * y_tr.mean():.1f}% wrong). "
          f"Standardized coefs: inliers_top1={coef[0]:+.3f}, margin={coef[1]:+.3f}")

    # VALIDATION: choose p0
    val = ld.load_run(args.val_z_path, args.val_matches_dir)
    X_va, y_va = build_features(val)
    p_va = model.predict_proba(X_va)[:, 1]
    cutoffs = np.linspace(0.0, 1.0, args.num_cutoffs)
    rec_va, frac_va = sweep_cutoffs(val, p_va, cutoffs)
    p0 = choose_best_tradeoff(cutoffs, rec_va[1], frac_va, eps=args.tradeoff_eps)

    print(f"\nChosen cutoff p0* = {p0:.3f} (eps={args.tradeoff_eps}, based on R@1 on VAL)")
    report(f"{args.name} VAL", val, y_va, p_va, p0, args)

    # TEST: fixed model and p0
    test = ld.load_run(args.test_z_path, args.test_matches_dir)
    X_te, y_te = build_features(test)
    p_te = model.predict_proba(X_te)[:, 1]
    report(f"{args.name} TEST", test, y_te, p_te, p0, args)

    if args.plot:
        val_name, test_name = f"{args.name}_VAL", f"{args.name}_TEST"
        plot_curves(cutoffs, rec_va, frac_va, val_name, plots_dir=args.plots_dir)
        ld.plot_accuracy_cost(frac_va, rec_va[1], f"{val_name} — Accuracy–cost trade-off",
                              plots_dir=args.plots_dir, prefix=val_name)
        ld.plot_time_tradeoff(frac_va, args.t_rerank, args.t_retrieval, args.num_preds,
                              f"{val_name} — Time savings", plots_dir=args.plots_dir, prefix=val_name)
        for nm, y, p in [(val_name, y_va, p_va), (test_name, y_te, p_te)]:
            plot_pr_curve(y, p, nm, plots_dir=args.plots_dir)
            plot_uncertainty_hist(y, p, nm, plots_dir=args.plots_dir)


def build_arg_parser():
    p = argparse.ArgumentParser("Logistic adaptive reranking (inliers_top1 + distance margin)")
    p.add_argument("--name", type=str, default="Run", help="Label for printing/plots")

    p.add_argument("--train_z_path", type=str, nargs="+", required=True, help="One or more training z_data.torch")
    p.add_argument("--train_matches_dir", type=str, nargs="+", required=True, help="Matching folders, same order")
    p.add_argument("--train2_z_path", type=str, default=None, help="(Optional) extra training set")
    p.add_argument("--train2_matches_dir", type=str, default=None)

    p.add_argument("--val_z_path", type=str, required=True)
    p.add_argument("--val_matches_dir", type=str, required=True)
    p.add_argument("--test_z_path", type=str, required=True)
    p.add_argument("--test_matches_dir", type=str, required=True)

    p.add_argument("--t_rerank", type=float, required=True,
                   help="Measured matching time per query over all --num_preds candidates (seconds)")
    p.add_argument("--t_retrieval", type=float, default=0.0, help="Retrieval-only time per query (seconds)")
    p.add_argument("--num_preds", type=int, default=20, help="Number of candidates re-ranked (K)")

    p.add_argument("--num_cutoffs", type=int, default=101)
    p.add_argument("--tradeoff_eps", type=float, default=0.001)

    p.add_argument("--plot", action="store_true")
    p.add_argument("--plots_dir", type=str, default=None)
    return p


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
