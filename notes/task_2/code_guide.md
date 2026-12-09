# Task 2 (Decision Trees & Random Forest) — Plain-Language Code Guide

> Pair this guide with [flow_diagram.md](./flow_diagram.md) to trace how files and functions connect.

---

## 1. The Big Picture in 30 Seconds

The goal is to predict integer movie ratings (`0, 1, 2, 3, 4, 5`) for missing entries in `task.csv`.

Concrete dataset sizes in `task_2/movie/`:
- **`movie.csv`**: **200 movies** (`movie_id`, `tmdb_id`, `title`).
- **`train.csv`**: **32,220 known ratings** = **358 users × 90 rated movies each**.
- **`task.csv`**: **10,740 unknown ratings** (`NULL`) = **358 users × 30 movies each**.

Core design choice: **one independent classifier per user** (358 separate models).
- Every movie is turned into a numeric vector of **626 features** built from cached TMDB metadata (genres, directors, top-3 cast, year, runtime, TMDB score/votes, budget, revenue, revenue/budget ratio).
- For each user, the model takes that user's 90 rated movies (`X` shape `(90, 626)`, `y` shape `(90,)`) and trains either:
  1. a custom **binary CART Decision Tree** (`submission_tree.csv`), or
  2. a custom **Random Forest** of 40 trees (`submission_forest.csv`).
- Then each user's fitted model predicts that user's 30 missing movies in `task.csv`.

---

## 2. File-by-File Map

All code lives in `task_2/src/movie_dt/`.

| File | Responsibility | Key symbols |
|---|---|---|
| [config.py](../../task_2/src/movie_dt/config.py) | Paths, constants (`RATINGS = 0..5`, `RANDOM_STATE = 42`), and the final tuned hyperparameters. | `SELECTED_TREE_*`, `SELECTED_FOREST_*` |
| [data.py](../../task_2/src/movie_dt/data.py) | Read `movie.csv`, `train.csv`, `task.csv` and write `submission_*.csv`. | `load_movies`, `load_train`, `load_task`, `save_submission` |
| [tmdb.py](../../task_2/src/movie_dt/tmdb.py) | Download movie metadata JSONs from TMDB API (with retry/backoff) and read them from disk cache. | `TMDBClient`, `fetch_movies`, `load_cached` |
| [features.py](../../task_2/src/movie_dt/features.py) | Convert 200 TMDB JSONs into a clean `(200, 626)` `float64` matrix (`TabularFeatures`). | `extract_features`, `_one_hot`, `_fill_numeric`, `TabularFeatures` |
| [tree.py](../../task_2/src/movie_dt/tree.py) | **Core ML algorithms from scratch**: Gini impurity, vectorized split search, `DecisionTree`, `RandomForest`, majority voting. | `gini`, `_best_split`, `DecisionTree`, `RandomForest`, `majority_vote` |
| [model.py](../../task_2/src/movie_dt/model.py) | Wraps `DecisionTree` / `RandomForest` into one model per user, plus two simple baselines. | `PerUserClassifier`, `UserModeBaseline`, `UserMeanBaseline` |
| [evaluation.py](../../task_2/src/movie_dt/evaluation.py) | 5-fold cross-validation split *within each user*, plus accuracy, accuracy ±1, MAE, RMSE. | `per_user_folds`, `cross_validate`, `metrics` |
| [tuning.py](../../task_2/src/movie_dt/tuning.py) | Wraps `PerUserClassifier` as a scikit-learn estimator so `GridSearchCV` can search hyperparameters in parallel. | `_PerUserEstimator`, `search`, `results_table` |
| [visualize.py](../../task_2/src/movie_dt/visualize.py) | Computes node `(x, y)` positions and draws a decision tree to `tree.png` using `matplotlib`. | `_layout`, `_label`, `draw_tree` |
| [__main__.py](../../task_2/src/movie_dt/__main__.py) | CLI entry point (`python3 -m movie_dt {fetch,evaluate,tune,predict,draw}`). | `main`, `parse_args`, `load_content`, `predict`, `evaluate`, `tune` |

---

## 3. Step-by-Step Code Walkthrough

### Step 1 — Configuration ([config.py](../../task_2/src/movie_dt/config.py))
- `PROJECT_ROOT = Path(__file__).resolve().parents[2]` (line 3) walks two folders up from `task_2/src/movie_dt/config.py` to `task_2/`.
- Defines paths to CSVs, `resources/tmdb/`, and outputs.
- Stores the winning hyperparameters discovered earlier by `make tune`:
  - **Single tree**: `max_depth=2`, `min_samples_split=32`, `min_samples_leaf=16`, `min_impurity_decrease=1e-4`.
  - **Random forest**: `max_depth=4`, `min_samples_split=8`, `min_samples_leaf=4`, `n_estimators=40`, `max_features="sqrt"`.

### Step 2 — Reading & Writing CSVs ([data.py](../../task_2/src/movie_dt/data.py))
- [`load_movies()`](../../task_2/src/movie_dt/data.py#L10-L16): `movie.csv` has old Mac `\r` line endings, which `pd.read_csv` handles poorly, so the code reads raw text, normalizes `\r\n` and `\r` to `\n`, and splits each line with `line.split(";", 2)` (max 2 splits so a `;` inside a movie title doesn't break columns). Sets `movie_id` as the DataFrame index.
- [`load_ratings()`](../../task_2/src/movie_dt/data.py#L19-L28): Reads `;`-separated files with no header (`id;user_id;movie_id;rating`). Treats `"NULL"` as missing and uses pandas nullable `"Int64"` so missing ratings in `task.csv` don't convert integers to floats.
- [`load_train()`](../../task_2/src/movie_dt/data.py#L31-L32) casts `rating` to regular `int` (no missing values in training data).
- [`save_submission()`](../../task_2/src/movie_dt/data.py#L39-L43): Copies `task`, aligns predictions to `task`'s exact row index via `predictions.reindex(submission.index).astype(int)`, and writes a headerless `;`-separated CSV.

### Step 3 — TMDB Fetching & Caching ([tmdb.py](../../task_2/src/movie_dt/tmdb.py))
- [`TMDBClient`](../../task_2/src/movie_dt/tmdb.py#L20-L54): Supports both TMDB v4 Bearer tokens (detected by JWT prefix `"eyJ"`) and v3 `api_key` query parameters. Requests `/movie/{tmdb_id}?append_to_response=credits,keywords`. If TMDB returns HTTP `429` (rate limit) or `5xx`, it retries up to 5 times with exponential backoff (`2**attempt` seconds or `Retry-After`).
- [`fetch_movies()`](../../task_2/src/movie_dt/tmdb.py#L61-L72): Downloads only movies not yet saved in `resources/tmdb/<tmdb_id>.json` (unless `--force`).
- [`load_cached()`](../../task_2/src/movie_dt/tmdb.py#L75-L82): Reads all 200 cached JSON files into a `{tmdb_id: dict}` map. During normal training/prediction, no network calls happen at all.

### Step 4 — Feature Engineering ([features.py](../../task_2/src/movie_dt/features.py))
Turns 200 nested JSON dicts into a flat numeric matrix of shape **`(200, 626)`**:

1. **Raw extraction — [`extract_features()`](../../task_2/src/movie_dt/features.py#L83-L88)**:
   Uses the [`FEATURES`](../../task_2/src/movie_dt/features.py#L69-L80) registry of 10 `(name, function)` pairs:
   - **3 set-valued features** (each returns a `frozenset[str]`): `genres`, `directors` (crew where `job == "Director"`), `cast` (top 3 billed actors sorted by `order`).
   - **7 numeric features** (each returns `float` or `np.nan` when missing/zero): `year`, `budget`, `revenue`, `runtime`, `vote_average`, `vote_count`, `revenue_budget_ratio` (`revenue / budget` when both > 0).
2. **One-hot / multi-hot encoding — [`_one_hot()`](../../task_2/src/movie_dt/features.py#L100-L114)**:
   Collects all unique strings across the 200 movies, sorts them alphabetically (`sorted(counts)` so column order never changes between runs), and builds a `0.0 / 1.0` matrix:
   - 17 genre columns (`genre:Action`, `genre:Drama`, ...)
   - 130 director columns (`director:Christopher Nolan`, ...)
   - 472 cast columns (`cast:Tom Hanks`, ...)
3. **Missing-value imputation — [`_fill_numeric()`](../../task_2/src/movie_dt/features.py#L91-L97)**:
   Computes the column median ignoring `NaN` (`np.nanmedian`) and replaces every `NaN` with that median (`np.where(np.isnan(x), median, x)`).
4. **Packing & fast lookup — [`TabularFeatures`](../../task_2/src/movie_dt/features.py#L121-L143)**:
   - [`from_raw()`](../../task_2/src/movie_dt/features.py#L127-L138) glues all blocks horizontally using `np.column_stack(blocks)` → shape `(200, 626)`.
   - [`rows(movie_ids)`](../../task_2/src/movie_dt/features.py#L140-L143) converts arbitrary `movie_id`s (e.g., `[1, 42, 199]`) into 0-based row positions (`0..199`) via a `pd.Series` lookup table and slices `self.values[...]` to return a `(len(movie_ids), 626)` feature matrix for one user.

---

### Step 5 — Decision Tree & Random Forest ([tree.py](../../task_2/src/movie_dt/tree.py))

This is the heart of the project and where the trickiest NumPy code lives.

#### 5.1 Impurity & Leaf Prediction Helpers
- **[`gini(counts)`](../../task_2/src/movie_dt/tree.py#L12-L18)**:
  Computes Gini impurity $G = 1 - \sum_{c=0}^{5} p_c^2$.
  Instead of `np.sum(probabilities ** 2)`, it writes `np.dot(probabilities, probabilities)` — the dot product of a vector with itself is $\sum p_c^2$.
- **[`majority_from_counts(counts, mean)`](../../task_2/src/movie_dt/tree.py#L21-L24)**:
  Finds the predicted rating for a tree node:
  - `counts` has length 6 where index `c` is the count of rating `c`.
  - `tied = np.flatnonzero(counts == counts.max())` gives all ratings tied for the highest count.
  - `tied[np.argmin(np.abs(tied - mean))]` breaks ties by picking the tied rating closest to the node's average rating `mean`.
- **[`majority_vote(predictions)`](../../task_2/src/movie_dt/tree.py#L27-L35)**:
  Vectorized version of the exact same majority-with-mean-tiebreak rule, used by `RandomForest.predict()` across all 40 trees and all query movies at once:
  - Input `predictions`: shape `(40, M)` (40 trees × `M` movies).
  - `counts`: shape `(6, M)` — how many trees voted for each rating `0..5` on each movie.
  - `means`: shape `(M,)` — mean vote across the 40 trees for each movie.
  - `scores = np.where(counts == best, -np.abs(CLASSES[:, None] - means), -np.inf)`:
    - Non-winning classes get `-inf` (eliminated).
    - Tied winning classes get `-|label - mean|` (higher = closer to mean).
  - `CLASSES[scores.argmax(axis=0)]` picks the winner per movie.

#### 5.2 The Vectorized Split Finder — [`_best_split()`](../../task_2/src/movie_dt/tree.py#L63-L107)

**Why does this function look scary?**
A textbook implementation writes two nested Python loops:
```python
for each candidate feature j:
    sort samples by x[:, j]
    for each split position i between 0 and N-2:
        compute left_gini, right_gini, gain
```
In Python, looping over 626 features × 89 cuts × 358 users × 40 trees × 5 folds would be very slow. So `_best_split` computes **every feature and every cut position simultaneously** using 2D and 3D NumPy arrays.

Let `N = n_samples`, `F = len(feature_indices)` (`626` for single tree, `25` for random forest), `C = 6` classes.

##### Tiny Worked Example (`N = 4` movies, `F = 2` features, `min_leaf = 1`, `C = 2` classes `0/1`)
Suppose a node has 4 movies:
- Labels: `y = [0, 1, 0, 1]` → `parent_counts = [2, 2]`, `parent_gini = 1 - (0.5^2 + 0.5^2) = 0.5`.
- Feature matrix `subset` (shape `4 × 2`):
  - Feature 0 (`year`): `[2000, 1990, 2010, 1995]`
  - Feature 1 (`genre:Action`): `[0, 1, 0, 1]`

Now follow [`_best_split()`](../../task_2/src/movie_dt/tree.py#L74-L107) line by line:

1. **Sort every feature column independently (lines 77–80)**:
   - `order = np.argsort(subset, axis=0, kind="mergesort")` (shape `4 × 2`):
     - Col 0 sorted row indices: `[1, 3, 0, 2]` (years `1990, 1995, 2000, 2010`)
     - Col 1 sorted row indices: `[0, 2, 1, 3]` (flags `0, 0, 1, 1`)
   - `sorted_values = np.take_along_axis(subset, order, axis=0)`:
     - Col 0: `[1990, 1995, 2000, 2010]`
     - Col 1: `[0, 0, 1, 1]`
   - `sorted_y = y[order]` (shape `4 × 2`):
     - Col 0 labels in sorted-year order: `[1, 1, 0, 0]`
     - Col 1 labels in sorted-Action order: `[0, 0, 1, 1]`

2. **Count classes on the left of every possible cut using `cumsum` (lines 83–88)**:
   For each class `c`, `(sorted_y == c).cumsum(axis=0)` runs a running total down each column:
   - Class `0` cumulative counts on Col 1 (`[0, 0, 1, 1]`): `[1, 2, 2, 2]`
   - Class `1` cumulative counts on Col 1 (`[0, 0, 1, 1]`): `[0, 0, 1, 2]`
   - Stacking all classes gives `left` of shape `(C, N, F)`.
   - Slicing `left_at_cut = left[:, :-1, :]` drops the bottom row (you can't cut after the last sample because the right side would be empty) → shape `(C, N-1, F)`.
     - Cut index `i` means: *"rows `0..i` go LEFT (`i+1` samples), rows `i+1..N-1` go RIGHT (`N-1-i` samples)."*
   - `right_at_cut = parent_counts[:, None, None] - left_at_cut`: total counts minus left counts = right counts!
   - `n_left` = `[[1], [2], [3]]` (shape `(N-1, 1)`), `n_right` = `[[3], [2], [1]]`.

3. **Compute Gini gain for every `(cut, feature)` pair at once (lines 90–92)**:
   - `left_gini = 1.0 - np.sum((left_at_cut / n_left) ** 2, axis=0)` → shape `(N-1, F)`.
   - `right_gini = 1.0 - np.sum((right_at_cut / n_right) ** 2, axis=0)` → shape `(N-1, F)`.
   - `gain = parent_gini - (n_left * left_gini + n_right * right_gini) / n_samples` → shape `(N-1, F)`.
   - At cut `i = 1` (after 2 samples), both Col 0 and Col 1 split into pure `[1,1]` / `[0,0]`, so `left_gini = 0`, `right_gini = 0`, `gain = 0.5`.

4. **Invalidate illegal cuts (lines 95–98)**:
   - `valid = sorted_values[:-1] != sorted_values[1:]`:
     You **cannot** split between two equal values! On Col 1 (`[0, 0, 1, 1]`), `valid` is `[False, True, False]`, because `0 == 0` at cut 0 and `1 == 1` at cut 2. Only cut 1 (between `0` and `1`) is legal!
   - `valid[: min_leaf - 1] = False`: forbids cuts with `< min_leaf` samples on the left.
   - `valid[n_samples - min_leaf :] = False`: forbids cuts with `< min_leaf` samples on the right.
   - `gain = np.where(valid, gain, -np.inf)`: illegal cuts become `-inf` so `argmax` ignores them.

5. **Pick winner & compute midpoint threshold (lines 100–107)**:
   - `np.argmax(gain)` finds the flat index of the single largest entry in the 2D `gain` matrix; `np.unravel_index(..., gain.shape)` converts it back to `(row, column)`.
   - If `best_gain` isn't finite (no valid cut existed) or `best_gain <= min_decrease`, return `None` (node stays a leaf).
   - Threshold is the midpoint `0.5 * (sorted_values[row, column] + sorted_values[row + 1, column])`.
     - For a `0/1` binary feature, this is always `0.5 * (0 + 1) = 0.5`, so `x_j <= 0.5` means *"does NOT have this genre/director/actor"* and `> 0.5` means *"DOES have it"*.
   - Finally maps local `column` back to the global feature index via `int(feature_indices[column])`.

#### 5.3 Growing & Predicting a `DecisionTree` ([tree.py](../../task_2/src/movie_dt/tree.py#L110-L169))
- [`_grow(x, y, depth)`](../../task_2/src/movie_dt/tree.py#L132-L161):
  1. Creates a [`Node`](../../task_2/src/movie_dt/tree.py#L39-L50) immediately populated with its majority-class prediction, sample count, and class histogram (so returning it early makes it a leaf — `node.is_leaf` simply checks `self.left is None`).
  2. **Pre-split stopping criteria**: stops if node is pure (`counts.max() == len(y)`), `depth >= max_depth`, or `len(y) < min_samples_split`.
  3. **Feature selection**:
     - Single tree (`max_features=None`): uses all `626` features (`np.arange(n_features)`).
     - Random forest (`max_features="sqrt"`): randomly picks `int(sqrt(626)) = 25` distinct features via `self.rng.choice(n_features, size=25, replace=False)`.
  4. Calls `_best_split(...)`. If `None`, returns leaf.
  5. Splits data with boolean mask `left_mask = x[:, feature] <= threshold`, double-checks both sides have `>= min_samples_leaf`, and recursively builds `node.left` (`x[left_mask]`) and `node.right` (`x[~left_mask]`) at `depth + 1`.
- [`predict(x)`](../../task_2/src/movie_dt/tree.py#L121-L122) & [`_predict_one(row)`](../../task_2/src/movie_dt/tree.py#L124-L130):
  Walks from `self.root_` down to a leaf testing `row[node.feature_index] <= node.threshold` and collects predictions into a 1D integer NumPy array via `np.fromiter`.

#### 5.4 `RandomForest` ([tree.py](../../task_2/src/movie_dt/tree.py#L173-L202))
- [`ForestConfig`](../../task_2/src/movie_dt/tree.py#L173-L178) inherits from `TreeConfig` and overrides defaults (`max_depth=4`, `min_samples_split=8`, `min_samples_leaf=4`, `n_estimators=40`, `max_features="sqrt"`).
- [`RandomForest.fit(x, y)`](../../task_2/src/movie_dt/tree.py#L186-L198):
  - Diversity comes from **two mechanisms**:
    1. **Bagging (bootstrap sampling)**: each of the 40 trees gets `n` indices drawn *with replacement* (`sample = tree_rng.integers(0, n, size=n)`), so each tree sees a slightly different ~63% subset of the user's 90 movies (with duplicates).
    2. **Random feature subspaces**: because `self.config.max_features == "sqrt"`, every split inside every tree only looks at 25 randomly chosen features out of 626.
  - Each tree gets its own child RNG seeded from the forest's RNG for reproducibility.
- [`RandomForest.predict(x)`](../../task_2/src/movie_dt/tree.py#L200-L202):
  Calls `tree.predict(x)` on all 40 trees, stacks results into shape `(40, len(x))`, and aggregates via `majority_vote(votes)`.

---

### Step 6 — Per-User Wrapper & Baselines ([model.py](../../task_2/src/movie_dt/model.py))
- [`PerUserClassifier`](../../task_2/src/movie_dt/model.py#L20-L55):
  - [`fit(train)`](../../task_2/src/movie_dt/model.py#L29-L39): Saves global mode as fallback `_unseen_user_rating`, then groups `train` by `user_id` (358 groups of 90 rows). For each user, fetches `x = self.content.rows(rows["movie_id"].to_numpy())` and fits a fresh `DecisionTree` or `RandomForest` stored in `self.models_[user_id]`.
  - [`predict(queries)`](../../task_2/src/movie_dt/model.py#L41-L50): Starts with a `pd.Series` filled with the fallback rating, loops over users in `queries`, runs `self.models_[user_id].predict(x)`, and writes predictions back into `predictions.loc[rows.index]`.
- [`UserModeBaseline`](../../task_2/src/movie_dt/model.py#L58-L66): Always guesses each user's single most common training rating (ties go to the higher rating via `.mode().max()`).
- [`UserMeanBaseline`](../../task_2/src/movie_dt/model.py#L69-L78): Always guesses each user's average training rating, rounded half-up via `np.floor(mean + 0.5)`. (Standard `round()` in Python/NumPy uses banker's rounding where `2.5 -> 2`, whereas `floor(x + 0.5)` gives `2.5 -> 3`.)

---

### Step 7 — Per-User Cross-Validation ([evaluation.py](../../task_2/src/movie_dt/evaluation.py))
- [`per_user_folds(ratings, n_folds)`](../../task_2/src/movie_dt/evaluation.py#L27-L32):
  Splits **within each user** so every user always has exactly `72` train and `18` test movies in every fold of 5-fold CV (instead of a global random split where some users might get fewer training samples).
  - How the one-liner works: `ratings.groupby("user_id")["id"].transform(lambda ids: rng.permutation(len(ids)))` assigns each user's 90 rows a shuffled rank `0..89`, then `% 5` assigns folds `0, 1, 2, 3, 4` evenly.
- [`cross_validate()`](../../task_2/src/movie_dt/evaluation.py#L35-L43): Loops `fold = 0..4`, trains a fresh model on `folds != fold`, evaluates on `folds == fold`.
- [`metrics()`](../../task_2/src/movie_dt/evaluation.py#L16-L24): Computes exact `accuracy`, `accuracy_pm1` (within ±1 rating point), `mae`, and `rmse`.

---

### Step 8 — Hyperparameter Grid Search ([tuning.py](../../task_2/src/movie_dt/tuning.py))
- [`_PerUserEstimator`](../../task_2/src/movie_dt/tuning.py#L29-L89): Thin wrapper inheriting from `sklearn.base.BaseEstimator`. Why? Because `sklearn.model_selection.GridSearchCV` expects an object with `.fit(X, y)` and `.predict(X)` whose `__init__` stores hyperparameters as attributes. Inside `fit()`, it simply reconstructs a `DataFrame` and calls our own `PerUserClassifier`.
- [`cross_validator()`](../../task_2/src/movie_dt/tuning.py#L92-L94): Wraps `per_user_folds()` in `PredefinedSplit` so grid search uses the **exact same splits** as `make evaluate`.
- [`_tree_param_grid()`](../../task_2/src/movie_dt/tuning.py#L97-L109) / [`_forest_param_grid()`](../../task_2/src/movie_dt/tuning.py#L112-L124): Filters out useless combinations where `min_samples_split < 2 * min_samples_leaf`.
- [`search()`](../../task_2/src/movie_dt/tuning.py#L127-L144): Runs parallel `GridSearchCV(..., n_jobs=-1, refit="accuracy")` optimizing exact-match accuracy while also logging MAE.
- [`results_table()`](../../task_2/src/movie_dt/tuning.py#L147-L165): Formats `grid.cv_results_` and sorts by accuracy (desc), MAE (asc), then simpler hyperparameters (shallower depth, larger leaves/splits) to break ties.

---

### Step 9 — Tree Visualization ([visualize.py](../../task_2/src/movie_dt/visualize.py))
- [`_layout()`](../../task_2/src/movie_dt/visualize.py#L8-L18): Classic **post-order traversal** to compute `(x, y)` coordinates:
  - `next_x` is a 1-element list `[0]` passed by reference so recursive calls share a mutable counter.
  - Every leaf gets the next horizontal slot `x = 0, 1, 2, ...` at its `depth`.
  - Every internal node is positioned horizontally at the midpoint `(left_x + right_x) / 2` above its two children.
  - Uses `id(node)` (object memory address) as the dictionary key because `Node` is a mutable dataclass containing a NumPy array and isn't hashable.
- [`_label()`](../../task_2/src/movie_dt/visualize.py#L21-L28): Formats each box's text: split condition (`feature <= threshold`, truncated at 42 chars) or leaf prediction (`rating = k`), sample count `n=...`, and non-zero class counts (`0:2, 3:14, 4:8`).
- [`draw_tree()`](../../task_2/src/movie_dt/visualize.py#L31-L68): Plots edges with `"yes"` (left) and `"no"` (right) labels using `-y` so depth 0 (root) sits at the top, draws rounded text boxes, and saves `tree.png`.

---

### Step 10 — CLI Entry Point ([__main__.py](../../task_2/src/movie_dt/__main__.py))
- [`load_content()`](../../task_2/src/movie_dt/__main__.py#L38-L45): Lazily builds `TabularFeatures` once and caches it in global `CONTENT` so fitting both `tree` and `forest` during `predict` doesn't re-read 200 JSON files twice.
- [`experiment_factories()`](../../task_2/src/movie_dt/__main__.py#L48-L53): Returns zero-argument lambdas (`lambda: PerUserClassifier(...)`) because `cross_validate` needs to instantiate a brand-new unfitted model on every CV fold.
- [`_choose_user()`](../../task_2/src/movie_dt/__main__.py#L98-L105): When `--tree-user` isn't passed, picks the most interesting user tree to draw by maximizing the tuple `(not root.is_leaf, number_of_nonzero_classes, tree.depth())`.
- [`predict()`](../../task_2/src/movie_dt/__main__.py#L118-L126): Fits `tree` and `forest` on all of `train.csv`, writes `submission_tree.csv` and `submission_forest.csv`, and saves `tree.png`.

---

## 4. NumPy & Pandas Cheat Sheet for This Codebase

Keep this table handy if your professor points at an obscure line and asks *"what does this function do?"*:

| Expression | Where | Plain-English Meaning |
|---|---|---|
| `np.dot(p, p)` | [tree.py:18](../../task_2/src/movie_dt/tree.py#L18) | Sum of squared elements $\sum p_c^2$ (used for Gini $1 - \sum p_c^2$). |
| `np.bincount(y, minlength=6)` | [tree.py:74](../../task_2/src/movie_dt/tree.py#L74), [133](../../task_2/src/movie_dt/tree.py#L133) | Counts occurrences of integers `0, 1, 2, 3, 4, 5` in `y`. `minlength=6` pads trailing zeros so the output is always length 6 even if no movie got rating 5. |
| `np.flatnonzero(cond)` | [tree.py:23](../../task_2/src/movie_dt/tree.py#L23) | Returns a 1D array of indices where `cond` is `True`. Used to find all class indices tied for the maximum count. |
| `np.argsort(subset, axis=0, kind="mergesort")` | [tree.py:78](../../task_2/src/movie_dt/tree.py#L78) | Returns row indices that would sort each column independently from smallest to largest. `"mergesort"` is stable (deterministic on ties). |
| `np.take_along_axis(subset, order, axis=0)` | [tree.py:79](../../task_2/src/movie_dt/tree.py#L79) | Applies the per-column index matrix `order` to `subset`, producing the sorted feature values per column. |
| `y[order]` | [tree.py:80](../../task_2/src/movie_dt/tree.py#L80) | Fancy indexing: indexes 1D vector `y` (`(N,)`) with 2D index array `order` (`(N, F)`) to produce a `(N, F)` array of labels reordered to match each sorted feature column. |
| `(sorted_y == label).cumsum(axis=0)` | [tree.py:83](../../task_2/src/movie_dt/tree.py#L83) | Running count down each column of how many samples so far have rating `label`. Gives left-child class counts at every cut without a loop. |
| `np.stack([...], axis=0)` | [tree.py:30](../../task_2/src/movie_dt/tree.py#L30), [83](../../task_2/src/movie_dt/tree.py#L83), [201](../../task_2/src/movie_dt/tree.py#L201) | Stacks a list of identically shaped arrays along a new leading axis (e.g., 6 arrays of `(N, F)` → `(6, N, F)`, or 40 trees of `(M,)` → `(40, M)`). |
| `arr[:, None]` / `arr[:, None, None]` | [tree.py:34](../../task_2/src/movie_dt/tree.py#L34), [84](../../task_2/src/movie_dt/tree.py#L84), [88](../../task_2/src/movie_dt/tree.py#L88) | Inserts size-1 dimensions so NumPy **broadcasting** can add/subtract/divide arrays of different dimensions without copying data (e.g. `(6, 1, 1) - (6, N-1, F)`). |
| `np.where(cond, a, b)` | [features.py:97](../../task_2/src/movie_dt/features.py#L97), [tree.py:34](../../task_2/src/movie_dt/tree.py#L34), [98](../../task_2/src/movie_dt/tree.py#L98) | Element-wise ternary operator: picks from `a` where `cond` is `True`, else from `b`. |
| `np.unravel_index(int(np.argmax(gain)), gain.shape)` | [tree.py:100](../../task_2/src/movie_dt/tree.py#L100) | `argmax` flattens 2D `gain` and returns a single 1D index; `unravel_index` converts that back into `(cut_row, feature_col)`. |
| `np.fromiter(gen, dtype=int, count=len(x))` | [tree.py:122](../../task_2/src/movie_dt/tree.py#L122) | Builds a 1D NumPy array directly from a generator expression, pre-allocating `count` ints. |
| `rng.choice(p, size=k, replace=False)` | [tree.py:144](../../task_2/src/movie_dt/tree.py#L144) | Draws `k` distinct random feature indices **without replacement** (random feature subspace in Random Forest). |
| `rng.integers(0, n, size=n)` | [tree.py:194](../../task_2/src/movie_dt/tree.py#L194) | Draws `n` random sample indices **with replacement** (bootstrap sample in Random Forest). |
| `np.nanmedian(x)` | [features.py:94](../../task_2/src/movie_dt/features.py#L94) | Median ignoring `NaN` values. |
| `np.column_stack(blocks)` | [features.py:138](../../task_2/src/movie_dt/features.py#L138) | Concatenates 1D and 2D arrays side-by-side into one 2D matrix. |
| `groupby("user_id")["id"].transform(lambda ids: rng.permutation(len(ids)))` | [evaluation.py:31](../../task_2/src/movie_dt/evaluation.py#L31) | Inside each user group, generates a random shuffle of `0..len-1` and returns a Series aligned with the original DataFrame index. |
| `np.floor(x + 0.5)` | [model.py:78](../../task_2/src/movie_dt/model.py#L78) | Standard round-half-up (avoids Python/NumPy's round-half-to-even). |

---

## 5. Likely Professor Questions & Ready Answers

These align directly with the hints in [TASK.md](../../task_2/TASK.md):

1. **What condition set is considered at each node?**
   Binary axis-aligned threshold tests `x_j <= t` (CART style). Candidate thresholds are midpoints between every pair of distinct consecutive sorted values of feature `j`. For 0/1 one-hot features (genres, directors, cast), the only valid midpoint is `t = 0.5` (`<= 0.5` means absent, `> 0.5` means present).

2. **How are split conditions selected?**
   Greedy maximization of **Gini impurity decrease (Gini gain)**:
   $$\Delta G = G(\text{parent}) - \frac{N_L}{N} G(\text{left}) - \frac{N_R}{N} G(\text{right}), \quad G(S) = 1 - \sum_{c=0}^{5} p_c^2$$
   Computed over all candidate features and cut points in [`_best_split()`](../../task_2/src/movie_dt/tree.py#L63-L107).

3. **When does tree induction stop?**
   A node becomes a leaf if **any** of these hold ([`DecisionTree._grow`](../../task_2/src/movie_dt/tree.py#L132-L161) and [`_best_split`](../../task_2/src/movie_dt/tree.py#L63-L107)):
   - Node is pure (all samples have the same rating).
   - `depth >= max_depth` (`2` for single tree, `4` for forest).
   - `n_samples < min_samples_split` (`32` for single tree, `8` for forest).
   - No valid split leaves at least `min_samples_leaf` samples on both sides (`16` for single tree, `4` for forest).
   - Best Gini gain `<= min_impurity_decrease` (`1e-4`).

4. **Why is the single tree so shallow (`max_depth=2`, `min_samples_leaf=16`) while the random forest is deeper (`max_depth=4`, `min_samples_leaf=4`)?**
   Each user only has **90 training movies** (only 72 during 5-fold CV) and **626 features**. A deep single tree memorizes noise and overfits badly (in CV, depth 4 / leaf 4 dropped accuracy to `0.355` vs `0.379` for depth 2). In a Random Forest, averaging 40 diverse trees cancels out individual tree variance, so deeper trees (`depth=4`, `leaf=4`) capture richer interactions without overfitting and lift CV accuracy to `0.4145`.

5. **How is diversity achieved in the Random Forest, and how are predictions aggregated?**
   - **Diversity**: (a) **Bootstrap sampling** — each of the 40 trees trains on `n` rows sampled *with replacement* (`tree_rng.integers(0, n, size=n)`), and (b) **random feature subsampling** — at every node split, only $\lfloor\sqrt{626}\rfloor = 25$ random features (without replacement) are considered.
   - **Aggregation**: **Majority vote** across the 40 trees (`majority_vote`). If two classes tie for the most votes, the tie is broken by picking the class closest to the mean of the 40 predictions (same rule as leaf tie-breaking).

6. **How did you validate the models, and why per-user folds?**
   5-fold cross-validation where folds are stratified **within each user** (`per_user_folds`), so every user always has 72 training movies and 18 test movies per fold. The same predefined folds are passed to `GridSearchCV` via `PredefinedSplit` so tuning and final evaluation are directly comparable.

7. **Why did `user-mode` baseline (0.4113) beat the single tree (0.3790) while the random forest (0.4145) beat both?**
   With only 72 training ratings per user across 6 classes and 626 sparse features (many directors/actors appear in only 1–2 movies), a single decision tree has high variance and can easily pick a noisy split that hurts accuracy compared to predicting the user's most frequent rating. Ensembling 40 randomized trees reduces variance enough to edge past both the single tree and the `user-mode` baseline.
