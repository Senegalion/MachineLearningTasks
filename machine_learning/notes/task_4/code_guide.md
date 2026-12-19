# Task 4 (Collaborative Filtering / Matrix Factorization) — Theory & Code Guide

> Companion note to the report ([report.tex:L322-L393](../../report/report.tex#L322-L393)) and the `movie_mf` package in [task_4/](../../task_4/).

---

## 1. The Big Picture in 30 Seconds

The goal is to predict integer movie ratings (`0, 1, 2, 3, 4, 5`) for missing entries in `task.csv` using **collaborative filtering via matrix factorization** implemented from scratch in NumPy.

Dataset dimensions in `task_4/movie/`:
- **`train.csv`**: **32,220 observed ratings** = **358 users × 90 rated movies each** (out of 200 movies).
- **`task.csv`**: **10,740 unknown ratings** (`NULL`) = **358 users × 30 movies each**.
- **`movie.csv`**: **not used** — unlike content-based tasks, collaborative filtering learns everything solely from the rating matrix.

Core idea:
- Represent every movie $m$ by $n$ **latent features** $x^m = (x^m_1, \dots, x^m_n)$.
- Represent every user $r$ by $n + 1$ **parameters** $p^r = (p^r_0, p^r_1, \dots, p^r_n)$, where $p^r_0$ is an unregularized user bias.
- Learn both $X$ and $P$ **jointly** from the observed ratings by minimizing a regularized squared-error cost $Q$ with **full-batch alternating gradient descent**.
- Predict missing ratings with $f(x^m, p^r)$ (plus optional movie mean), rounded half-up and clipped to `0..5`.

---

## 2. Theory from the Report ([report.tex:L322-L393](../../report/report.tex#L322-L393))

### 2.1 Rating Prediction Model

For user $r$ and movie $m$, the continuous predicted rating is a linear combination of the movie's $n$ latent features weighted by the user's preferences, plus a user-specific intercept $p^r_0$:

$$f(x^m, p^r) = p^r_0 + \sum_{i=1}^{n} p^r_i x^m_i$$

- Only the user has a free bias term $p^r_0$.
- Let $e^{r,m} \in \{0, 1\}$ be the observation mask: $e^{r,m} = 1$ if user $r$ rated movie $m$ in the training set (with rating $y^{r,m}$), and $e^{r,m} = 0$ otherwise. Unobserved entries never enter the cost or gradients.

### 2.2 Regularized Cost Function

Because neither $x^m$ nor $p^r$ is given, both parameter sets are optimized jointly by minimizing the $L_2$-regularized squared error over observed ratings:

$$Q(X, P) = \frac{1}{2}\sum_{r,m:\, e^{r,m}=1}\bigl(f(x^m, p^r) - y^{r,m}\bigr)^2 + \frac{\lambda}{2}\left(\sum_{r}\sum_{i=1}^{n}(p^r_i)^2 + \sum_{m}\sum_{i=1}^{n}(x^m_i)^2\right)$$

Key details:
- The factor $\frac{1}{2}$ cancels the exponent $2$ when taking partial derivatives.
- **User bias $p^r_0$ is not regularized** (the inner sum starts at $i = 1$). Shrinking the intercept would bias a user's average rating toward zero rather than preventing latent-factor overfitting.
- $\lambda \ge 0$ controls the $L_2$ shrinkage on both user weights $p^r_{1..n}$ and movie features $x^m_{1..n}$.

> **What is $L_2$ regularization?**
> Named after the squared $\ell_2$ (Euclidean) norm $\|w\|_2^2 = \sum_i w_i^2$ (also called **ridge** penalty or **weight decay**; contrast with $L_1$, which uses $\sum_i |w_i|$ and encourages exact zeros). Because $\frac{\partial}{\partial w}\bigl(\frac{\lambda}{2} w^2\bigr) = \lambda w$, each gradient descent step becomes:
> $$w \leftarrow (1 - \alpha \lambda)\,w - \alpha \cdot \nabla_w Q_{\text{data}}$$
> This shrinks parameters toward $0$ on every iteration, penalizing large weights quadratically harder than small ones to prevent overfitting when $n$ is large.

### 2.3 Analytic Gradients & Vectorized Matrix Form

Differentiating $Q$ with respect to each parameter gives:

$$\frac{\partial Q}{\partial p^r_0} = \sum_{m:\, e^{r,m}=1} \bigl(f(x^m, p^r) - y^{r,m}\bigr)$$

$$\frac{\partial Q}{\partial p^r_i} = \sum_{m:\, e^{r,m}=1} \bigl(f(x^m, p^r) - y^{r,m}\bigr)\, x^m_i + \lambda p^r_i \qquad (i = 1, \dots, n)$$

$$\frac{\partial Q}{\partial x^m_i} = \sum_{r:\, e^{r,m}=1} \bigl(f(x^m, p^r) - y^{r,m}\bigr)\, p^r_i + \lambda x^m_i \qquad (i = 1, \dots, n)$$

> **Why is the gradient for $p^r_0$ just a plain sum?**
> By the chain rule, differentiating $\frac{1}{2}\bigl(f(x^m, p^r) - y^{r,m}\bigr)^2$ multiplies each residual by $\frac{\partial f}{\partial p^r_0}$. Because $f(x^m, p^r) = p^r_0 \cdot 1 + \sum_{i=1}^n p^r_i x^m_i$, the bias $p^r_0$ is effectively multiplied by a constant feature $x^m_0 = 1$, so $\frac{\partial f}{\partial p^r_0} = 1$ (instead of $x^m_i$). Since $p^r_0$ is also **unregularized**, there is no $+ \lambda p^r_0$ term either — leaving simply the sum of residuals over all movies rated by user $r$ (`error.sum(axis=0)` in [model.py:L55](../../task_4/src/movie_mf/model.py#L55)).

In matrix form (letting $M = 200$ movies, $U = 358$ users, and $n$ latent features):

| Symbol | Shape | Contents |
|---|---|---|
| `Y` | `(M, U)` | Observed ratings (optionally movie-mean centered), `0` where unobserved |
| `E` | `(M, U)` | Boolean mask (`True` where $e^{r,m} = 1$, `False` where missing) |
| `X` | `(M, n)` | Movie latent features (row $m$ is $x^m$) |
| `P` | `(n + 1, U)` | User parameters (`P[0]` is bias $p^r_0$, `P[1:]` is weights $p^r_{1..n}$) |
| `F = P[0] + X @ P[1:]` | `(M, U)` | Full predicted rating matrix ($p^r_0$ broadcasts across rows) |
| `D = (F - Y) * E` | `(M, U)` | Masked residual matrix (zero on unobserved pairs) |

Then the exact gradients become three clean matrix operations:
- $\nabla_{P_0} Q = \sum_{\text{rows}} D$ $\longrightarrow$ `error.sum(axis=0)` (shape `(U,)`)
- $\nabla_{P_{1:}} Q = X^\top D + \lambda P_{1:}$ $\longrightarrow$ `X.T @ error + regularization * P[1:]` (shape `(n, U)`)
- $\nabla_{X} Q = D P_{1:}^\top + \lambda X$ $\longrightarrow$ `error @ P[1:].T + regularization * X` (shape `(M, n)`)

### 2.4 Initialization and Alternating Gradient Descent

- **Symmetry-breaking initialization**: $X$ and $P_{1..n}$ are drawn from $\mathcal{N}(0, 0.1^2)$ (seed `42`), while $P_0 = 0$. If initialized to all zeros, every latent feature would receive the exact same gradient and all $n$ dimensions would remain identical.
- **Full-batch alternating gradient descent**: For $5000$ iterations with learning rate $\alpha = 0.005$:
  1. Take one gradient step on all user parameters with $X$ held fixed:
     $$P \leftarrow P - \alpha \nabla_P Q(X, P)$$
  2. Immediately take one gradient step on all movie features using the **updated** $P$:
     $$X \leftarrow X - \alpha \nabla_X Q(X, P)$$
- With $\alpha = 0.005$, the cost $Q$ decreases monotonically at every iteration.
- Final predictions are rounded half-up ($\lfloor \hat{y} + 0.5 \rfloor$) and clipped to $[0, 5]$.

### 2.5 Generalization, Bias–Variance Trade-Off & Hyperparameter Selection

Three hyperparameters are tuned over $10 \times 9 \times 2 = 180$ configurations using **5-fold per-user cross-validation** (optimizing exact-match accuracy):
- Latent dimensionality: $n \in \{1, 2, 3, 5, 8, 10, 12, 15, 20, 50\}$
- $L_2$ regularization: $\lambda \in \{0, 0.5, 1, 2, 3, 5, 10, 20, 30\}$
- Movie-mean normalization: `True` / `False` (subtract each movie's training-fold mean before fitting and add it back at prediction time)

Key observations from the CV grid ([report.tex:L346-L379](../../report/report.tex#L346-L379)):
1. **Unregularized bias–variance curve ($\lambda = 0$)**: Small $n$ underfits ($0.351$ at $n = 1$), accuracy peaks at **$n = 8$ ($0.396$)**, and large $n$ severely overfits (dropping to $0.281$ at $n = 50$).
2. **Regularization counteracts high dimensionality**: At $n = 50$, increasing $\lambda$ recovers accuracy from $0.281$ ($\lambda = 0$) to $0.373$ ($\lambda = 5$). Conversely, excessive regularization ($\lambda = 30$) underfits every model down to $\approx 0.328$.
3. **Movie-mean normalization has negligible effect**: Best CV accuracy is $0.3931$ with normalization vs. $0.3964$ without (within one standard deviation).
4. **Selected configuration**: **$n = 8$, $\lambda = 0$, without mean normalization**. Neighbouring configurations ($n \in \{8, 10, 12\}$, $\lambda \in [0, 3]$) all score $0.386\text{–}0.396$, confirming a stable optimum rather than noise.

5-fold CV summary ([report.tex:L381-L393](../../report/report.tex#L381-L393) and [README.md:L123-L129](../../task_4/README.md#L123-L129)):

| Model | Accuracy | Acc. $\pm 1$ | MAE | RMSE |
|---|---:|---:|---:|---:|
| `matrix-factorization` ($n = 8, \lambda = 0$, no mean norm.) | **0.3964** | **0.7912** | **0.8821** | **1.2714** |
| `user-mean` baseline | 0.3241 | 0.7533 | 0.9721 | 1.2933 |
| `movie-mean` baseline | 0.2579 | 0.6621 | 1.1329 | 1.4217 |

---

## 3. File-by-File Map

All package code lives in `task_4/src/movie_mf/`.

| File | Responsibility | Key symbols |
|---|---|---|
| [config.py](../../task_4/src/movie_mf/config.py) | Paths, rating bounds (`0..5`), RNG seed (`42`), GD settings (`0.005`, `5000`), and selected hyperparameters. | `LEARNING_RATE`, `N_ITERATIONS`, `SELECTED_*` |
| [data.py](../../task_4/src/movie_mf/data.py) | Read `;`-separated `train.csv` / `task.csv` and write `submission.csv`. | `load_ratings`, `load_train`, `load_task`, `save_submission` |
| [model.py](../../task_4/src/movie_mf/model.py) | **Core algorithm**: rating matrix construction, cost, gradients, alternating/simultaneous GD, prediction, and two baselines. | `round_rating`, `RatingMatrix`, `MatrixFactorization`, `MovieMeanBaseline`, `UserMeanBaseline` |
| [evaluation.py](../../task_4/src/movie_mf/evaluation.py) | 5-fold per-user cross-validation split (`PredefinedSplit`) and scoring metrics. | `SCORING`, `cross_validator`, `cross_validate` |
| [tuning.py](../../task_4/src/movie_mf/tuning.py) | Parallel `GridSearchCV` over 180 `(n_features, regularization, mean_normalization)` combinations. | `N_FEATURES`, `REGULARIZATIONS`, `search`, `results_table` |
| [__main__.py](../../task_4/src/movie_mf/__main__.py) | CLI entry point (`python3 -m movie_mf {evaluate,tune,predict}`). | `SELECTED`, `MODELS`, `evaluate`, `tune`, `predict`, `main` |
| [test_model.py](../../task_4/tests/test_model.py) | Unit tests verifying analytic gradients against finite differences, NULL masking, monotonic convergence, and reproducibility. | `numerical_gradient`, `test_gradients_match_cost`, `test_cost_decreases_and_predictions_are_ratings` |

---

## 4. Step-by-Step Code Walkthrough

### Step 1 — Configuration ([config.py](../../task_4/src/movie_mf/config.py))
- [`PROJECT_ROOT`](../../task_4/src/movie_mf/config.py#L3) resolves two directories up from `src/movie_mf/config.py` to `task_4/`, anchoring [`TRAIN_PATH`](../../task_4/src/movie_mf/config.py#L6), [`TASK_PATH`](../../task_4/src/movie_mf/config.py#L7), [`SUBMISSION_PATH`](../../task_4/src/movie_mf/config.py#L9), and [`GRID_RESULTS_PATH`](../../task_4/src/movie_mf/config.py#L10).
- Rating scale and reproducibility constants ([config.py:L12-L15](../../task_4/src/movie_mf/config.py#L12-L15)): `RATING_MIN = 0`, `RATING_MAX = 5`, `RANDOM_STATE = 42`.
- Optimization constants ([config.py:L17-L18](../../task_4/src/movie_mf/config.py#L17-L18)): `LEARNING_RATE = 0.005`, `N_ITERATIONS = 5000`.
- Winning grid-search hyperparameters ([config.py:L20-L22](../../task_4/src/movie_mf/config.py#L20-L22)): `SELECTED_N_FEATURES = 8`, `SELECTED_REGULARIZATION = 0.0`, `SELECTED_MEAN_NORMALIZATION = False`.

### Step 2 — Reading & Writing CSVs ([data.py](../../task_4/src/movie_mf/data.py))
- [`load_ratings()`](../../task_4/src/movie_mf/data.py#L10-L18): Reads headerless `;`-separated files with columns `["id", "user_id", "movie_id", "rating"]`. Treats `"NULL"` as missing and uses pandas nullable `"Int64"` so `task.csv` keeps integer IDs/ratings without casting to `float`.
- [`load_train()`](../../task_4/src/movie_mf/data.py#L21-L22): Calls `load_ratings()` and casts `rating` to plain `int` (no missing values in `train.csv`).
- [`load_task()`](../../task_4/src/movie_mf/data.py#L25-L26): Calls `load_ratings()` preserving missing `rating` entries.
- [`save_submission()`](../../task_4/src/movie_mf/data.py#L29-L32): Copies `task`, aligns predictions to `task`'s exact row index via `predictions.reindex(submission.index).astype(int)`, and writes a headerless `;`-separated CSV.

### Step 3 — Rounding & Building the Rating Matrix ([model.py:L10-L21](../../task_4/src/movie_mf/model.py#L10-L21))
- [`round_rating(values)`](../../task_4/src/movie_mf/model.py#L10-L11):
  ```python
  np.clip(np.floor(np.asarray(values, dtype=float) + 0.5), RATING_MIN, RATING_MAX).astype(int)
  ```
  Uses `floor(x + 0.5)` for **round-half-up** (avoiding Python/NumPy's banker's rounding where `2.5 -> 2`) and clips predictions to `[0, 5]`.
- [`RatingMatrix`](../../task_4/src/movie_mf/model.py#L14-L21):
  1. Pivots the long `(user_id, movie_id, rating)` table into a 2D matrix with `movie_id` as rows and `user_id` as columns, sorted along both axes ([model.py:L16](../../task_4/src/movie_mf/model.py#L16)).
  2. Stores `self.movie_index` and `self.user_index` (`pd.Series` mapping external IDs to `0..M-1` and `0..U-1` matrix positions) ([model.py:L17-L18](../../task_4/src/movie_mf/model.py#L17-L18)).
  3. Builds the boolean observation mask `self.known = ~np.isnan(values)` ($E$) and replaces `NaN`s with `0.0` in `self.ratings = np.nan_to_num(values)` ([model.py:L19-L21](../../task_4/src/movie_mf/model.py#L19-L21)).

### Step 4 — Matrix Factorization Model ([model.py:L24-L120](../../task_4/src/movie_mf/model.py#L24-L120))

`MatrixFactorization` inherits from `sklearn.base.BaseEstimator` so it plugs directly into `cross_validate` and `GridSearchCV`.

#### 4.1 Forward Pass, Cost, and Gradients
- [`predict_matrix(X, P)`](../../task_4/src/movie_mf/model.py#L43-L45):
  `return P[0] + X @ P[1:]` — computes $f(x^m, p^r)$ for all movie–user pairs simultaneously.
- [`cost(X, P, Y, E)`](../../task_4/src/movie_mf/model.py#L47-L50):
  1. `error = (self.predict_matrix(X, P) - Y) * E` zeroes out unobserved entries.
  2. `penalty = np.sum(P[1:] ** 2) + np.sum(X**2)` omits `P[0]` so user biases are unregularized.
  3. Returns `0.5 * sum(error**2) + 0.5 * regularization * penalty`.
- [`gradient_P(X, P, Y, E)`](../../task_4/src/movie_mf/model.py#L52-L57):
  - `grad[0] = error.sum(axis=0)` (bias gradient, no regularization term).
  - `grad[1:] = X.T @ error + self.regularization * P[1:]`.
- [`gradient_X(X, P, Y, E)`](../../task_4/src/movie_mf/model.py#L59-L61):
  - `return error @ P[1:].T + self.regularization * X`.

#### 4.2 Fitting Loop — [`fit(X_ids, y)`](../../task_4/src/movie_mf/model.py#L63-L104)
1. **Validation** ([model.py:L64-L67](../../task_4/src/movie_mf/model.py#L64-L67)): Ensures `n_features >= 1` and `update in ("alternating", "simultaneous")`.
2. **Matrix construction** ([model.py:L68-L77](../../task_4/src/movie_mf/model.py#L68-L77)): Builds `self.matrix_ = RatingMatrix(frame)` and extracts `E`, `n_movies`, `n_people`.
3. **Global & movie means** ([model.py:L79-L84](../../task_4/src/movie_mf/model.py#L79-L84)):
   - Saves `self.global_mean_` as a cold-start fallback for unseen user/movie IDs.
   - If `mean_normalization` is `True`, computes each movie's mean over **observed training ratings only**: `(self.matrix_.ratings * E).sum(axis=1) / E.sum(axis=1)`. Otherwise sets `self.movie_means_ = np.zeros(n_movies)`.
   - Centers and masks the target matrix: `Y = (self.matrix_.ratings - self.movie_means_[:, None]) * E`.
4. **Random initialization** ([model.py:L86-L89](../../task_4/src/movie_mf/model.py#L86-L89)):
   - `X ~ N(0, 0.1^2)` of shape `(n_movies, n_features)`
   - `P ~ N(0, 0.1^2)` of shape `(n_features + 1, n_people)`
   - `P[0] = 0.0`
5. **Gradient descent loop** ([model.py:L91-L103](../../task_4/src/movie_mf/model.py#L91-L103)):
   - Records initial cost in `self.cost_history_`.
   - For each of `self.n_iterations` steps:
     - **`alternating`** (default, [model.py:L94-L96](../../task_4/src/movie_mf/model.py#L94-L96)): updates `P` first, then computes `gradient_X` using the **updated** `P` and updates `X`.
     - **`simultaneous`** ([model.py:L97-L99](../../task_4/src/movie_mf/model.py#L97-L99)): computes both gradients from the current `(X, P)` before updating both.
   - Appends new cost and raises `FloatingPointError` if cost becomes non-finite ([model.py:L100-L102](../../task_4/src/movie_mf/model.py#L100-L102)).
   - Stores learned `self.X_` and `self.P_`.

#### 4.3 Prediction — [`predict_continuous()`](../../task_4/src/movie_mf/model.py#L106-L117) & [`predict()`](../../task_4/src/movie_mf/model.py#L119-L120)
1. Maps query `movie_id` and `user_id` to internal integer indices via `self.matrix_.movie_index` and `self.matrix_.user_index` ([model.py:L109-L110](../../task_4/src/movie_mf/model.py#L109-L110)).
2. Initializes the output array with `self.global_mean_` so any unseen movie or user gracefully falls back to the global training average ([model.py:L111-L112](../../task_4/src/movie_mf/model.py#L111-L112)).
3. For all known `(m, r)` pairs, computes the row-wise dot product without building the full `M × U` matrix ([model.py:L113-L116](../../task_4/src/movie_mf/model.py#L113-L116)):
   ```python
   f = self.P_[0, r] + np.sum(self.X_[m] * self.P_[1:, r].T, axis=1)
   prediction[known] = f + self.movie_means_[m]
   ```
4. [`predict()`](../../task_4/src/movie_mf/model.py#L119-L120) wraps `predict_continuous()` in `round_rating()`.

#### 4.4 Baselines ([model.py:L123-L144](../../task_4/src/movie_mf/model.py#L123-L144))
- [`MovieMeanBaseline`](../../task_4/src/movie_mf/model.py#L123-L132): Predicts each movie's rounded mean training rating (fallback: global mean).
- [`UserMeanBaseline`](../../task_4/src/movie_mf/model.py#L135-L144): Predicts each user's rounded mean training rating (fallback: global mean).

### Step 5 — Per-User Cross-Validation ([evaluation.py](../../task_4/src/movie_mf/evaluation.py))
- [`SCORING`](../../task_4/src/movie_mf/evaluation.py#L10-L15): Tracks `accuracy`, `accuracy_pm1` (fraction within $\pm 1$ rating point), `mae`, and `rmse`.
- [`cross_validator(user_ids, n_folds=5)`](../../task_4/src/movie_mf/evaluation.py#L18-L22):
  Groups rows by `user_id`, randomly permutes `0..89` within each user using `RANDOM_STATE = 42`, and takes `% n_folds` to build a `PredefinedSplit`. Every user therefore has **exactly 72 training ratings and 18 validation ratings** in every fold, and every model/grid search uses the exact same folds.
- [`cross_validate(make_model, ratings, n_folds=5)`](../../task_4/src/movie_mf/evaluation.py#L25-L33): Delegates to `sklearn.model_selection.cross_validate` and returns a per-fold DataFrame of the four metrics.

### Step 6 — Hyperparameter Grid Search ([tuning.py](../../task_4/src/movie_mf/tuning.py))
- Grid definition ([tuning.py:L8-L10](../../task_4/src/movie_mf/tuning.py#L8-L10)): 10 values of `n_features` × 9 values of `regularization` × 2 values of `mean_normalization` = **180 configurations**.
- [`search(ratings, n_folds=5)`](../../task_4/src/movie_mf/tuning.py#L13-L26): Runs `GridSearchCV` in parallel (`n_jobs=-1`) using the exact same `cross_validator`, scoring both `accuracy` and `rmse`, and selecting the winner by `refit="accuracy"`.
- [`results_table(grid)`](../../task_4/src/movie_mf/tuning.py#L29-L43): Extracts mean/std accuracy and RMSE from `grid.cv_results_` and sorts by `accuracy` (descending), `rmse` (ascending), and `n_features` (ascending) using stable `mergesort`.

### Step 7 — CLI Entry Point ([__main__.py](../../task_4/src/movie_mf/__main__.py))
Provides three subcommands via `PYTHONPATH=src python3 -m movie_mf <command>` (also wrapped in [Makefile](../../task_4/Makefile)):
- [`evaluate`](../../task_4/src/movie_mf/__main__.py#L26-L34) (`make evaluate`): 5-fold CV of `matrix-factorization` (with `SELECTED` hyperparameters), `movie-mean`, and `user-mean`.
- [`tune`](../../task_4/src/movie_mf/__main__.py#L37-L44) (`make tune`): Runs the 180-config grid search and saves `resources/cv_grid.csv`.
- [`predict`](../../task_4/src/movie_mf/__main__.py#L47-L54) (`make submission`): Fits `MatrixFactorization(**SELECTED)` on all 32,220 rows of `train.csv`, logs final cost $Q$, predicts `task.csv`, and writes `submission.csv`.

### Step 8 — Unit Tests ([test_model.py](../../task_4/tests/test_model.py))
- [`test_gradients_match_cost()`](../../task_4/tests/test_model.py#L29-L35): Compares `gradient_P` and `gradient_X` against central finite differences (`(Q(θ+ε) - Q(θ-ε)) / (2ε)`, $\varepsilon = 10^{-6}$) from [`numerical_gradient()`](../../task_4/tests/test_model.py#L16-L26) with `regularization=0.7`.
- [`test_missing_ratings_do_not_affect_cost()`](../../task_4/tests/test_model.py#L38-L43): Overwrites unobserved entries (`~E`) with `5.0` and verifies `cost()` is unchanged.
- [`test_cost_decreases_and_predictions_are_ratings()`](../../task_4/tests/test_model.py#L58-L66): Tests both `"alternating"` and `"simultaneous"` updates on synthetic low-rank data — verifies `np.diff(cost_history_) <= 1e-9` (monotonic decrease), valid integer outputs in `0..5`, and $> 80\%$ training accuracy.
- [`test_fit_is_reproducible()`](../../task_4/tests/test_model.py#L69-L73): Verifies identical learned `X_` across two runs with the same seed.

---

## 5. Quick Reference: Likely Questions & Answers

1. **Why is $p^r_0$ not regularized in $Q$?**
   It acts like the intercept in linear regression, capturing each user's baseline generosity/strictness. Penalizing it would pull every user's average rating toward 0 instead of controlling latent-factor complexity ([model.py:L49](../../task_4/src/movie_mf/model.py#L49), [L55](../../task_4/src/movie_mf/model.py#L55)).

2. **Why initialize $X$ and $P_{1..n}$ randomly from $\mathcal{N}(0, 0.1^2)$ instead of zeros?**
   If $X = 0$ and $P_{1..n} = 0$, then $\nabla_{P_{1:}} Q = 0$ and $\nabla_X Q = 0$ on every iteration — latent factors stay stuck at zero forever (symmetry). Small Gaussian noise breaks symmetry without causing initial cost explosion ([model.py:L86-L89](../../task_4/src/movie_mf/model.py#L86-L89)).

3. **How do unobserved (`NULL`) ratings stay out of the optimization?**
   `RatingMatrix` stores a boolean mask `E = ~np.isnan(values)` ([model.py:L20](../../task_4/src/movie_mf/model.py#L20)). Both `cost()` and the two gradient methods multiply `(predict_matrix(X, P) - Y)` by `E` ([model.py:L48](../../task_4/src/movie_mf/model.py#L48), [L53](../../task_4/src/movie_mf/model.py#L53), [L60](../../task_4/src/movie_mf/model.py#L60)), so missing entries contribute zero residual and zero gradient.

4. **Why alternating vs. simultaneous updates?**
   In alternating gradient descent ([model.py:L94-L96](../../task_4/src/movie_mf/model.py#L94-L96)), the `X` step immediately uses the freshly updated `P` (coordinate-wise Gauss–Seidel style), matching the lecture's two-phase view (fix movies to update users, then fix users to update movies). Simultaneous updates are also supported via `update="simultaneous"`.

5. **Why did $\lambda = 0$ win at $n = 8$?**
   With only $n = 8$ latent factors for $32{,}220$ ratings ($8 \times (200 + 358) + 358 = 4{,}822$ parameters), capacity is already tightly matched to the data — dimensionality itself acts as regularization. Regularization becomes essential once $n$ is large (e.g., at $n = 50$, $\lambda = 5$ lifts accuracy from $0.281$ to $0.373$).

6. **How is data leakage prevented during mean normalization and CV?**
   `movie_means_` is computed strictly inside `fit()` from the training fold's observed ratings only ([model.py:L80-L83](../../task_4/src/movie_mf/model.py#L80-L83)), never from the held-out validation fold or `task.csv`.
