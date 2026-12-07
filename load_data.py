"""Shared helpers for the adaptive re-ranking scripts (threshold.py, logistic.py).

Inputs produced by the starter pipeline:
  * z_data.torch  - written by VPR-methods-evaluation/main.py with --save_for_uncertainty.
                    Keys: 'predictions' (Q x K db indices), 'distances' (Q x K descriptor
                    distances), 'positives_per_query' (list of db indices within 25 m).
  * matches dir   - written by match_queries_preds.py: one <query_idx>.torch per query,
                    each a list of K dicts (one per retrieved candidate, same order as
                    'predictions') containing 'num_inliers'.
"""
import os
import re

import numpy as np
import torch
import matplotlib.pyplot as plt


# ----------------------------
# Loading
# ----------------------------
def load_z_data(z_path: str) -> dict:
    z = torch.load(z_path, map_location="cpu", weights_only=False)
    if not isinstance(z, dict):
        raise TypeError(f"Expected dict in {z_path}, got {type(z)}")
    for k in ["predictions", "positives_per_query"]:
        if k not in z:
            raise KeyError(f"Missing key '{k}' in z_data. Found keys: {list(z.keys())}")
    return z


def load_matches_dir(matches_dir: str, expected_num_queries: int, ext: str = ".torch") -> list:
    """Load one match file per query, indexed by the number in its filename (e.g. 12.torch)."""
    files = [f for f in os.listdir(matches_dir) if f.endswith(ext)]
    if not files:
        raise FileNotFoundError(f"No *{ext} files found in: {matches_dir}")

    idx_to_file = {}
    for f in files:
        m = re.search(r"(\d+)", f)
        if m:
            idx_to_file[int(m.group(1))] = f

    missing = [i for i in range(expected_num_queries) if i not in idx_to_file]
    if missing:
        raise ValueError(f"Missing match files for query indices: {missing[:20]} (showing up to 20)")

    all_matches = []
    for i in range(expected_num_queries):
        path = os.path.join(matches_dir, idx_to_file[i])
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(obj, list) or len(obj) == 0 or "num_inliers" not in obj[0]:
            raise ValueError(f"{path} has unexpected format (need list of dicts with 'num_inliers')")
        all_matches.append(obj)

    extras = sorted(k for k in idx_to_file if k >= expected_num_queries)
    if extras:
        print(f"Ignoring extra match files with indices >= {expected_num_queries}: "
              f"{extras[:10]}{'...' if len(extras) > 10 else ''}", flush=True)
    return all_matches


def to_numpy_2d(x):
    x = x.cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {x.shape}")
    return x


def load_run(z_path: str, matches_dir: str) -> dict:
    """Load one (VPR model, matcher, dataset) run and derive everything the triggers need."""
    z = load_z_data(z_path)
    predictions = to_numpy_2d(z["predictions"]).astype(int)
    positives = [_to_list(p) for p in z["positives_per_query"]]
    matches = load_matches_dir(matches_dir, expected_num_queries=predictions.shape[0])
    distances = to_numpy_2d(z["distances"]).astype(float) if "distances" in z else None
    return {
        "pred_retrieval": predictions,
        "pred_reranked": reranked_preds_from_inliers(predictions, matches),
        "positives": positives,
        "inliers_top1": get_inliers_top1(matches),
        "correct_top1": correct_at_1(predictions, positives),
        "distances": distances,
    }


def concat_runs(runs: list) -> dict:
    """Stack several runs (e.g. SVOX-sun train + SVOX-night train) into one set of queries.
    Each query keeps its own positives, so recall is still computed per dataset correctly."""
    if len(runs) == 1:
        return runs[0]
    out = {}
    for k in runs[0]:
        if k == "positives":
            out[k] = [p for r in runs for p in r[k]]
        elif runs[0][k] is None:
            out[k] = None
        else:
            out[k] = np.concatenate([r[k] for r in runs], axis=0)
    return out


def _to_list(pos):
    if isinstance(pos, torch.Tensor):
        return pos.cpu().tolist()
    return list(np.asarray(pos).ravel())


# ----------------------------
# Metrics / re-ranking
# ----------------------------
def correct_at_1(predictions_2d: np.ndarray, positives_per_query: list) -> np.ndarray:
    """Boolean array: is the retrieval top-1 a positive (within 25 m)?"""
    n = predictions_2d.shape[0]
    if len(positives_per_query) != n:
        raise ValueError(f"positives_per_query length {len(positives_per_query)} != num_queries {n}")
    return np.array([int(predictions_2d[q, 0]) in set(_to_list(positives_per_query[q])) for q in range(n)])


def get_inliers_top1(matches_per_query: list) -> np.ndarray:
    """Inlier count between each query and its top-1 retrieved image (the 'hardness' signal)."""
    return np.array([float(m[0]["num_inliers"]) for m in matches_per_query], dtype=float)


def recall_at_n(predictions_2d: np.ndarray, positives_per_query: list, N: int) -> float:
    """Fraction of queries with at least one positive in the top-N predictions."""
    hits = 0
    for q in range(predictions_2d.shape[0]):
        pos = set(_to_list(positives_per_query[q]))
        if any(int(p) in pos for p in predictions_2d[q, :N]):
            hits += 1
    return hits / predictions_2d.shape[0]


def recalls(predictions_2d: np.ndarray, positives_per_query: list, values=(1, 5, 10, 20)) -> dict:
    return {n: recall_at_n(predictions_2d, positives_per_query, n) for n in values}


def format_recalls(r: dict) -> str:
    return "  ".join(f"R@{n}={100 * v:.2f}" for n, v in r.items())


def reranked_preds_from_inliers(predictions_2d: np.ndarray, matches_per_query: list) -> np.ndarray:
    """Always-rerank list: reorder the retrieved top-K by inliers (descending).
    A stable sort keeps the retrieval order among candidates with the same inlier count,
    so ties (very common at 0 inliers) do not shuffle the list."""
    Q, K = predictions_2d.shape
    out = predictions_2d.astype(int).copy()
    for q in range(Q):
        mlist = matches_per_query[q]
        k_eff = min(K, len(mlist))
        inl = np.array([float(mlist[i]["num_inliers"]) for i in range(k_eff)], dtype=float)
        order = np.argsort(-inl, kind="stable")
        out[q, :k_eff] = predictions_2d[q, order]
    return out


def apply_adaptive(pred_retrieval: np.ndarray, pred_reranked: np.ndarray, use_rerank: np.ndarray) -> np.ndarray:
    """Use the re-ranked list for queries flagged as hard, the retrieval list otherwise."""
    out = pred_retrieval.copy()
    out[use_rerank] = pred_reranked[use_rerank]
    return out.astype(int)


# ----------------------------
# Cost model
# ----------------------------
def adaptive_time_per_query(frac_reranked, t_rerank: float, num_preds: int = 20, t_retrieval: float = 0.0):
    """Expected time per query of the adaptive pipeline.

    t_rerank is the measured time to match a query against all num_preds candidates
    (printed by match_queries_preds.py). Every query pays for one match (query vs top-1)
    to compute the trigger; hard queries additionally match the remaining num_preds-1
    candidates. The top-1 match is reused, so it is not paid twice.
    """
    t_pair = t_rerank / num_preds
    return t_retrieval + t_pair + np.asarray(frac_reranked) * (t_rerank - t_pair)


def always_rerank_time(t_rerank: float, t_retrieval: float = 0.0) -> float:
    return t_retrieval + t_rerank


# ----------------------------
# Plots
# ----------------------------
def save_fig(plots_dir, name):
    if plots_dir is None:
        plt.show()
    else:
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, name.replace("/", "_")), dpi=200, bbox_inches="tight")
        plt.close()


def plot_accuracy_cost(frac_reranked, r1, title, plots_dir=None, prefix="run"):
    plt.figure()
    plt.plot(100 * np.asarray(frac_reranked), 100 * np.asarray(r1))
    plt.xlabel("% queries reranked")
    plt.ylabel("Adaptive R@1 (%)")
    plt.title(title)
    save_fig(plots_dir, f"{prefix}_accuracy_vs_cost.png")


def plot_time_tradeoff(frac_reranked, t_rerank, t_retrieval, num_preds, title, plots_dir=None, prefix="run"):
    frac_reranked = np.asarray(frac_reranked)
    savings = 1.0 - adaptive_time_per_query(frac_reranked, t_rerank, num_preds, t_retrieval) / always_rerank_time(t_rerank, t_retrieval)
    order = np.argsort(frac_reranked)
    plt.figure()
    plt.plot(100 * frac_reranked[order], 100 * savings[order])
    plt.xlabel("% queries reranked")
    plt.ylabel("% time saved vs always-rerank")
    plt.title(title)
    save_fig(plots_dir, f"{prefix}_time_savings.png")
