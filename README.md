# Adaptive Re-ranking for Visual Place Recognition

Group project for the **Advanced Machine Learning** course (Politecnico di Torino, a.y. 2025-26), *Project 4 – Visual Place Recognition*.

Authors: Leila Alizadeh, Arsham Mirehvandi, Miguel Lima, Tianshi Liu.

Built on the course starter code: [FarInHeight/Visual-Place-Recognition-Project-25-26](https://github.com/FarInHeight/Visual-Place-Recognition-Project-25-26).

## What this project does

Visual Place Recognition (VPR) localizes a photo by retrieving the most similar geotagged images from a database. A typical pipeline has two stages:

1. **Global retrieval.** A VPR model (NetVLAD, CosPlace, MixVPR, MegaLoc) turns each image into a descriptor, and a k-NN search returns the top-K = 20 database images.
2. **Re-ranking (optional).** An image matcher (SuperPoint+LightGlue, LoFTR, SuperGlue) matches the query against each of the 20 candidates. The candidates are then re-ordered by the number of RANSAC **inliers**.

Re-ranking can fix retrieval mistakes, but it costs **1.2–3.8 s per query**, compared with milliseconds for retrieval. We did two things:

- **Section 5.2 (baseline study).** We measured retrieval-only and retrieval + re-ranking performance for 4 VPR models × 3 matchers × 4 test sets, together with the time each costs. We also checked whether the number of inliers with the top-1 image tells correct and wrong retrievals apart.
- **Extension 6.1: adaptive re-ranking.** We re-rank **only the queries that look hard**. A query is *hard* when the number of inliers between the query and its **top-1** retrieved image is low. We implemented two triggers:
  - **Hard threshold** ([threshold.py](threshold.py)): re-rank if `inliers_top1 < t`.
  - **Logistic regression** ([logistic.py](logistic.py)): re-rank if `p_wrong > p0`. Here `p_wrong` is predicted from two features: `inliers_top1` and the descriptor-distance margin `d(q, top2) − d(q, top1)`. The model is trained to predict whether the retrieval top-1 is wrong. Because `p_wrong` is a probability of failure, we also report how well it works as an uncertainty score (AUPRC).

## Repository structure

| File | What it is |
|---|---|
| [threshold.py](threshold.py) | **Ours.** Hard-threshold adaptive re-ranking: threshold sweep, threshold selection, test evaluation, plots. |
| [logistic.py](logistic.py) | **Ours.** Logistic-regression trigger: train on the training sets, pick the cutoff on validation, evaluate on test. Also reports AUPRC. |
| [load_data.py](load_data.py) | **Ours.** Shared helpers: loading `z_data.torch` and match files, Recall@N, re-ranked lists, the cost model, common plots. |
| [start_your_project_Adaptive_Ranking.ipynb](start_your_project_Adaptive_Ranking.ipynb) | **Ours.** Colab notebook with every 6.1 run (threshold and logistic, 2 VPR × 2 matchers × all datasets) and its outputs. |
| [start_your_project_forked.ipynb](start_your_project_forked.ipynb) | **Ours.** Colab notebook with the 5.2 runs (retrieval, matching, re-ranking). |
| [Results/Results_AML.pdf](Results/Results_AML.pdf) | All result tables. |
| [match_queries_preds.py](match_queries_preds.py) | Starter, **modified**: measures matching time per query; an unreadable candidate image now gets 0 inliers instead of being dropped. |
| [VPR-methods-evaluation/](VPR-methods-evaluation/) | Starter, **modified**: `--faiss_metric {l2,cosine,dot}` option, corrupted images skipped, and the missing MixVPR `ResNet` backbone implemented. |
| [reranking.py](reranking.py), [util.py](util.py), [vpr_uncertainty/](vpr_uncertainty/), [download_datasets.py](download_datasets.py) | Starter, unchanged (apart from GSV-XS being commented out of the download list, since it isn't needed for 6.1). |

## How to run

### 1. Setup and datasets
```sh
git clone --recursive <this-repo>
cd <this-repo>/image-matching-models && pip install -e .[all] && cd ..
pip install faiss-cpu scikit-learn matplotlib
python download_datasets.py
```

Data splits used (as required by the brief):

| Role | Datasets |
|---|---|
| Training (threshold / logistic fitting) | SVOX-Sun **train** queries, SVOX-Night **train** queries |
| Validation (hyper-parameters) | SF-XS **val** |
| Test | Tokyo-XS, SF-XS test, SVOX-Night test, SVOX-Sun test |

### 2. Retrieval (writes predictions and `z_data.torch`)
```sh
python VPR-methods-evaluation/main.py --num_workers 8 --batch_size 32 \
  --log_dir netvlad_svoxnight --method=netvlad --descriptors_dimension=4096 \
  --database_folder data/svox/images/test/gallery \
  --queries_folder data/svox/images/test/queries_night \
  --num_preds_to_save 20 --recall_values 1 5 10 20 \
  --save_for_uncertainty --faiss_metric l2        # or: dot / cosine
```
Other models: `--method=cosplace --backbone=ResNet18 --descriptors_dimension=512 --image_size 512 512`, `--method=mixvpr`, `--method=megaloc`. `--save_for_uncertainty` is required: it writes the `z_data.torch` used by the adaptive scripts.

### 3. Image matching on the top-20 (writes one `<query>.torch` per query and prints the time per query)
```sh
python match_queries_preds.py --preds-dir <log_dir>/.../preds \
  --matcher superglue --device cuda --num-preds 20 --im-size 512
```
The printed **"Average time per query"** is the value to pass as `--t_rerank` below.

### 4a. Hard-threshold trigger
```sh
# select the threshold on the training sets (several are concatenated) and check it on validation
python threshold.py --dataset_name megaloc_superglue_train \
  --z_path svox_sun_train_megaloc/z_data.torch svox_night_train_megaloc/z_data.torch \
  --matches_dir svox_sun_train_megaloc/preds_superglue svox_night_train_megaloc/preds_superglue \
  --val_z_path sf_val_megaloc/z_data.torch --val_matches_dir sf_val_megaloc/preds_superglue \
  --t_rerank 1.33 --plots_dir plots/threshold

# evaluate the chosen threshold on a test set
python threshold.py --dataset_name tokyo_megaloc_superglue \
  --z_path tokyo_test_megaloc/z_data.torch --matches_dir tokyo_test_megaloc/preds_superglue \
  --fixed_threshold 6 --t_rerank 1.25
```
The sweep prints retrieval-only, always-rerank and the best adaptive Recall@1/5/10/20, the % of queries re-ranked, and the time per query. It saves these plots: inlier histogram (correct vs wrong), R@1 vs t, % re-ranked vs t, R@1 vs % re-ranked, and time saved.

### 4b. Logistic trigger
```sh
python logistic.py --name "MegaLoc+SuperGlue (tokyo)" \
  --train_z_path svox_sun_train_megaloc/z_data.torch svox_night_train_megaloc/z_data.torch \
  --train_matches_dir svox_sun_train_megaloc/preds_superglue svox_night_train_megaloc/preds_superglue \
  --val_z_path sf_val_megaloc/z_data.torch --val_matches_dir sf_val_megaloc/preds_superglue \
  --test_z_path tokyo_test_megaloc/z_data.torch --test_matches_dir tokyo_test_megaloc/preds_superglue \
  --t_rerank 1.25 --plot --plots_dir plots/logistic
```
(The older form `--train_z_path A --train2_z_path B` still works.)

## Results

All numbers are from [Results/Results_AML.pdf](Results/Results_AML.pdf) and the notebook outputs. Recall uses a 25 m threshold and K = 20.

### 5.2 Retrieval vs. re-ranking (Recall@1, %)

| Method | Tokyo-XS | SF-XS | SVOX-Night | SVOX-Sun | Time / query |
|---|---|---|---|---|---|
| CosPlace | 65.1 | 63.1 | 33.3 | 62.3 | – |
| + SP+LightGlue | 82.9 | 77.7 | 60.6 | 83.8 | ~3.5 s |
| + LoFTR | 84.8 | 77.4 | 61.4 | 85.1 | ~3.7 s |
| + SuperGlue | 82.5 | 76.7 | 59.4 | 81.3 | ~1.4 s |
| NetVLAD | 49.8 | 27.2 | 8.0 | 35.4 | – |
| + SP+LightGlue | 68.3 | 53.2 | 25.4 | 61.7 | ~3.4 s |
| + LoFTR | 68.3 | 53.6 | 25.5 | 61.6 | ~3.6 s |
| + SuperGlue | 69.5 | 52.4 | 24.5 | 60.4 | ~1.3 s |
| MixVPR | 78.1 | 70.2 | 62.9 | 85.4 | – |
| + SP+LightGlue | 89.2 | 81.4 | 81.9 | 91.7 | ~3.4 s |
| + LoFTR | 89.8 | 80.1 | 82.5 | 93.4 | ~3.6 s |
| + SuperGlue | 86.7 | 80.1 | 81.9 | 89.8 | ~1.3 s |
| MegaLoc | **94.9** | **86.7** | **95.1** | **96.5** | – |
| + SP+LightGlue | 94.3 | 86.8 | 90.8 | 95.8 | ~3.6 s |
| + LoFTR | 94.9 | 85.6 | 92.3 | 96.7 | ~3.8 s |
| + SuperGlue | 93.7 | 85.7 | 90.0 | 93.9 | ~1.3 s |

Main findings:
- **L2 and dot product give identical rankings.** All descriptors are L2-normalized, and for unit vectors `‖a−b‖² = 2 − 2·a·b`. We use L2.
- **Re-ranking helps weak and medium retrievers a lot.** For example, NetVLAD on SF goes from 27 to 54 R@1, and MixVPR on SVOX-Night from 63 to 82.
- **Re-ranking often *hurts* MegaLoc.** On SVOX-Night, MegaLoc drops from 95.1 to 90.0 with SuperGlue. Its top-1 is already right, and the matcher sometimes prefers a wrong candidate.
- **SuperGlue costs about 2.5–3× less than LoFTR or LightGlue** for similar gains.
- **Inliers with the top-1 separate correct from wrong retrievals well.** Wrong top-1s cluster near 0 inliers, while correct ones have a long tail of high counts. This is the signal both triggers use.

### 6.1 Adaptive re-ranking: hard threshold

We chose two VPR models (MegaLoc, NetVLAD) and two matchers (LoFTR, SuperGlue).

**The best threshold depends strongly on the dataset used to choose it.** Each cell shows the best t, with the % of queries re-ranked in brackets:

| Pair | SVOX-Night train | SVOX-Sun train | SF-XS val | Used on test |
|---|---|---|---|---|
| MegaLoc + LoFTR | 5 (0%) | 2 (0%) | 5 (0%) | 5 |
| MegaLoc + SuperGlue | 6.1 (10.1%) | 0 (0%) | 0 (0%) | 6 (from SVOX-Night) |
| NetVLAD + LoFTR | 406 (99.9%) | 134 (82.3%) | 132 (62.4%) | 132 |
| NetVLAD + SuperGlue | 15 (97.2%) | 44 (87.5%) | 19 (64.9%) | 19 |

Night images give fewer inliers, so with NetVLAD the night data pushes t up until almost every query gets re-ranked. For MegaLoc, re-ranking rarely helps, so the best t on most datasets means "never re-rank".

**Test results.** Each cell shows R@1 for retrieval / always-rerank / **adaptive**, then the % re-ranked, then the time per query (adaptive vs always):

| Pair | Tokyo-XS | SF-XS | SVOX-Night | SVOX-Sun |
|---|---|---|---|---|
| MegaLoc + LoFTR (t=5) | 94.92 / 94.92 / **94.92** · 0% · 0.19 vs 3.78 s | 86.70 / 85.60 / **86.70** · 0% · 0.19 vs 3.78 s | 95.14 / 92.47 / **95.14** · 0% · 0.19 vs 3.73 s | 96.49 / 96.72 / **96.49** · 0.1% · 0.19 vs 3.76 s |
| MegaLoc + SuperGlue (t=6) | 94.92 / 93.65 / **95.24** · 5.4% · 0.13 vs 1.25 s | 86.70 / 85.90 / **86.40** · 7.9% · 0.15 vs 1.22 s | 95.14 / 90.52 / **94.65** · 3.6% · 0.11 vs 1.33 s | 96.49 / 94.26 / **95.90** · 1.5% · 0.09 vs 1.33 s |
| NetVLAD + LoFTR (t=132) | 49.84 / 68.57 / **68.57** · 77.8% · 2.86 vs 3.63 s | 27.20 / 53.60 / **53.60** · 83.4% · 3.05 vs 3.62 s | 8.02 / 25.64 / **25.64** · 96.4% · 3.47 vs 3.59 s | 35.36 / 61.48 / **61.48** · 73.7% · 2.70 vs 3.60 s |
| NetVLAD + SuperGlue (t=19) | 49.84 / 69.21 / **69.21** · 68.9% · 0.89 vs 1.27 s | 27.20 / 52.60 / **52.60** · 82.7% · 1.03 vs 1.23 s | 8.02 / 24.54 / **24.54** · 93.1% · 1.21 vs 1.30 s | 35.36 / 60.66 / **60.30** · 67.0% · 0.91 vs 1.33 s |

### 6.1 Adaptive re-ranking: logistic trigger

Trained on SVOX-Sun + SVOX-Night train, with p0 chosen on SF-XS val. Chosen cutoffs: MegaLoc+LoFTR 0.83, MegaLoc+SuperGlue 0.92, NetVLAD+LoFTR 0.02, NetVLAD+SuperGlue 0.47. Each cell shows adaptive R@1 · % re-ranked · AUPRC of `p_wrong` (random baseline in brackets):

| Pair | Tokyo-XS | SF-XS | SVOX-Night | SVOX-Sun |
|---|---|---|---|---|
| MegaLoc + LoFTR | 94.92 · 0% · 0.47 (0.05) | 86.70 · 0% · 0.72 (0.13) | 95.14 · 0% · 0.42 (0.05) | 96.49 · 0.1% · 0.26 (0.04) |
| MegaLoc + SuperGlue | 94.92 · 0% · 0.52 (0.05) | 86.70 · 0% · 0.73 (0.13) | 95.14 · 0% · 0.55 (0.05) | 96.49 · 0% · 0.23 (0.04) |
| NetVLAD + LoFTR | 68.57 · 59.7% · 0.97 (0.50) | 53.50 · 77.6% · 0.99 (0.73) | 25.64 · 93.8% · 1.00 (0.92) | 61.12 · 67.8% · 1.00 (0.65) |
| NetVLAD + SuperGlue | 69.21 · 60.0% · 0.98 (0.50) | 52.30 · 77.6% · 0.99 (0.73) | 24.54 · 92.1% · 1.00 (0.92) | 59.48 · 64.3% · 0.99 (0.65) |

### What we learned

- **NetVLAD (weak retriever):** adaptive re-ranking keeps the full re-ranking gain while skipping 3–38% of the matching cost. Both triggers match always-rerank R@1 to within about 1 point. The logistic trigger re-ranks fewer queries than the threshold at the same accuracy. On Tokyo, for example, it re-ranks 59.7% instead of 77.8%, saving 38% of the time instead of 21%.
- **MegaLoc (strong retriever):** always re-ranking lowers R@1. The adaptive policy therefore learns to almost never re-rank. It keeps retrieval-only accuracy, cutting the matching cost by about 90–95%, and avoids the drop from always re-ranking. In this setting, the most useful thing the trigger does is decide *not* to re-rank.
- **SVOX-Night is the hardest case for saving compute.** NetVLAD is wrong on more than 90% of night queries, so nearly all of them need re-ranking.
- **The threshold and cutoff move with the dataset.** A value tuned on night data does not transfer well to day data, so the trigger is sensitive to dataset shift.

## Cost model

`--t_rerank` is the measured time to match one query against all K = 20 candidates. **Every** query needs one match with its top-1 to compute the trigger; hard queries then match the other 19 candidates. The top-1 match is reused, so it isn't paid for twice:

```
time_adaptive = t_retrieval + t_rerank / K + frac_reranked · t_rerank · (K − 1) / K
```

## Code fixes in this version

These are fixes to our earlier code, the version that produced the tables above:

1. **Cost accounting.** The old formula `t_retrieval + frac · t_rerank` left out the top-1 match that the trigger needs for every query, so it overstated the savings. The time columns above were recomputed with the formula in the *Cost model* section, using the matching times measured in 5.2. The notebook's logistic runs had also passed `--t_rerank 3.78` (a LoFTR time) to the SuperGlue runs.
2. **Stable re-ranking sort.** `np.argsort(-inliers)` isn't stable, so candidates with the same inlier count (often many at 0) could be shuffled instead of keeping their retrieval order. It now uses `kind="stable"`. Re-running may change the always-rerank and adaptive R@5/10 values very slightly.
3. **Match/prediction alignment.** `match_queries_preds.py` used to *skip* an unreadable candidate image, which shifted every later match by one position relative to the predictions. It now stores 0 inliers for that candidate.
4. **Threshold protocol.** `threshold.py` can now select t on one or more **training** sets together (`--z_path A B`) and report it on validation (`--val_*`) in one run, as the brief asks. Fixed-threshold runs also print the retrieval-only and always-rerank baselines, and the sweep can now reach "re-rank 100%".
5. **Logistic.** It accepts any number of training sets, prints the learned coefficients, saves plots only with `--plot`, and always reports AUPRC on val and test.
6. **Cleanup.** Removed duplicated plotting, metric and loading code from the two scripts (it now lives in `load_data.py`), along with dead code.
