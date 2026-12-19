# Task 1 (Nearest Neighbour / Per-User kNN) — Theory & Code Guide

> Companion note to the report ([report.tex:L43-L131](../../report/report.tex#L43-L131)) and the `movie_knn` package in [task_1/](../../task_1/).

---

## 1. The Big Picture in 30 Seconds

The goal is to predict integer movie ratings (`0, 1, 2, 3, 4, 5`) for missing entries in `task.csv` using a **per-user $k$-Nearest Neighbours (kNN)** recommender implemented from scratch in NumPy/scikit-learn.

Dataset dimensions in `task_1/movie/`:
- **`movie.csv`**: **200 movies** (`movie_id`, `tmdb_id`, `title`).
- **`train.csv`**: **32,220 observed ratings** = **358 users × 90 rated movies each**.
- **`task.csv`**: **10,740 unknown ratings** (`NULL`) = **358 users × 30 movies each**.

Core idea:
- Describe each movie with **16 content features** fetched from TMDB (cached as JSON in `resources/tmdb/`) plus **1 collaborative feature** (`rating_pattern`) built from *other* users' centered training ratings (**17 features total**).
- Compute a $200 \times 200$ similarity matrix $S_f$ for each feature using a type-appropriate metric, z-score standardize its off-diagonal entries to $\tilde{S}_f$, and combine them via a weighted average.
- Learn global feature weights $w_f$ via **coordinate ascent**, and choose each user's neighbourhood size $k \in [1, 60]$ and aggregation method via **leave-one-out (LOO) validation** on that user's training ratings.
- Predict missing ratings from the user's $k$ most similar rated training movies.

> **Note on the collaborative feature:** As noted in [report.tex:L73-L78](../../report/report.tex#L73-L78), `rating_pattern` is a collaborative signal (using other users' ratings) rather than pure content metadata, which was against the task rules (realized after submission). The rule-compliant content-only variant (`knn-tmdb-only`) is evaluated alongside the submitted model (`knn-global-weights`).

---

## 2. Theory from the Report ([report.tex:L43-L131](../../report/report.tex#L43-L131))

### 2.1 Extracted Features & Per-Feature Similarities

Each movie is described by 17 features grouped into five types, each paired with its own pairwise similarity function:

| Type | Count | Features | Pairwise Similarity $S_f(i, j)$ |
|---|---:|---|---|
| **set** | 8 | `genres`, `keywords`, top-8 `cast`, `directors`, `writers`, `composers`, `companies`, `countries` | **Jaccard index**: $\dfrac{|A_i \cap A_j|}{|A_i \cup A_j|}$ ($0$ if both empty) |
| **categorical** | 2 | `language` (`original_language`), `collection` (`belongs_to_collection`) | **Equality**: $1$ if both known and equal, else $0$ |
| **numeric** | 3 | `year`, `runtime`, `vote_average` | $1 - \min\!\left(1,\; \dfrac{|a_i - a_j|}{s}\right)$ |
| **log_numeric** | 2 | `vote_count`, `budget` (transformed with $\log(1 + x)$) | $1 - \min\!\left(1,\; \dfrac{|\log(1+a_i) - \log(1+a_j)|}{s}\right)$ |
| **text** | 1 | `overview` (`tagline` + `overview`) | **Cosine similarity** of sublinear TF-IDF vectors, clipped to $[0, 1]$ |
| **ratings** | 1 | `rating_pattern` (mean-centered ratings from *other* users) | **Adjusted cosine** similarity |

### 2.2 Normalization & Combined Similarity Measure

1. **Outlier-robust numeric scaling**: For numeric and log-numeric features, the spread $s$ is the difference between the **5th and 95th percentiles** of the feature across all movies (falling back to $1.0$ if $p_{95} = p_5$). Missing pairwise similarities (when either movie has `NaN`) are imputed with the median of the known similarities in that matrix.
2. **Off-diagonal z-score standardization**: Different similarity functions have very different means and variances (e.g., `collection` equality is almost always $0$, while `year` similarity averages near $0.7$). Each matrix $S_f$ is therefore standardized using only its **off-diagonal** entries ($i \ne j$):
   $$\tilde{S}_f(i, j) = \frac{S_f(i, j) - \mu_{\text{off}}(S_f)}{\sigma_{\text{off}}(S_f)}$$
   (returning all zeros if $\sigma_{\text{off}} = 0$). Excluding the diagonal prevents self-similarity ($1.0$) from inflating $\mu$ and $\sigma$.
3. **Weighted average similarity**: Given non-negative feature weights $w_f$ ($\sum_f w_f > 0$), the combined similarity between movies $i$ and $j$ is:
   $$\operatorname{sim}(i, j) = \frac{\sum_f w_f \, \tilde{S}_f(i, j)}{\sum_f w_f}$$

> **How are the feature weights $w_f$ obtained?**
> Because kNN neighbour sorting and exact-match accuracy are non-differentiable, $w_f$ cannot be trained with gradient descent. Instead, they are learned on the training set by **coordinate ascent** ([model.py:L73-L76](../../task_1/src/movie_knn/model.py#L73-L76), [`_learn_global_weights`](../../task_1/src/movie_knn/model.py#L153-L169)):
> 1. **Start** with equal weights: $w_f = 1.0$ for all 17 features.
> 2. **Score a candidate vector $w$** via [`_mean_best_score()`](../../task_1/src/movie_knn/model.py#L149-L151): compute $\operatorname{sim}(i, j)$ for every user, run leave-one-out kNN across all 6 aggregation methods and $k \in [1, 60]$, evaluate $\text{accuracy} - 0.01 \cdot \text{MAE}$ smoothed over 3 neighbouring $k$ values, take each user's best score, and average across all 358 users.
> 3. **Coordinate ascent sweeps** (up to `global_passes = 3`): loop through each feature $f = 1, \dots, 17$ one at a time, try every value $v \in \{0, 0.5, 1, 2, 4\}$ (skipping the current value and all-zero vectors), and immediately update $w_f \leftarrow v$ whenever the mean score improves by $> 10^{-9}$. Stop early if an entire pass yields no improvement.
> 4. **Optional per-user pass** (only in `knn-per-user-weights`, disabled in the submitted model): [`_learn_user_weights()`](../../task_1/src/movie_knn/model.py#L171-L184) starts from the learned global weights and runs 1 more pass per user, accepting a weight change only if that user's LOO score increases by at least `per_user_min_gain = 0.02`.
> 5. **Outcome on `train.csv`**: only 3 features survive — `rating_pattern` ($4.0$), `vote_count` ($0.5$), and `overview` ($0.5$), while the other 14 TMDB features are zeroed out. Dividing by $\sum_f w_f = 5.0$ gives effective normalized weights of **0.8**, **0.1**, and **0.1**.

### 2.3 Collaborative Feature (`rating_pattern`) & Leakage Prevention

For each user $v$ in the training set, center their ratings by subtracting their personal mean $\bar{r}_v$:
$$\tilde{r}_{m, v} = r_{m, v} - \bar{r}_v \qquad (\text{or } 0 \text{ if user } v \text{ did not rate movie } m).$$

The **adjusted cosine** similarity between movies $i$ and $j$ **for target user $u$** excludes user $u$'s own ratings from the sum:
$$S_{\text{rp}}^{(u)}(i, j) = \frac{\sum_{v \ne u} \tilde{r}_{i, v}\,\tilde{r}_{j, v}}{\sqrt{\sum_{v \ne u} \tilde{r}_{i, v}^2}\;\sqrt{\sum_{v \ne u} \tilde{r}_{j, v}^2}}$$

> **Why exclude user $u$'s own ratings?**
> At prediction time, user $u$'s rating for the target movie is unknown. If user $u$'s column were left in during LOO validation on `train.csv`, the held-out movie's true rating would leak into its similarity with other movies — artificially inflating validation scores and biasing $w_{\text{rp}}$ and $k$. Subtracting user $u$'s contribution makes LOO validation faithfully match test-time conditions.

### 2.4 Prediction & Neighbourhood Aggregation

Given a target movie and user $u$'s rated training movies, select the $k$ most similar training movies with similarities $s_1 \ge s_2 \ge \dots \ge s_k$ and ratings $y_1, \dots, y_k \in \{0, \dots, 5\}$.

Six prediction methods are formed by pairing **3 aggregations** with **2 weightings**:

- **Weightings**:
  - `uniform`: $w_j = 1$ for all $j = 1, \dots, k$.
  - `similarity`: $w_j = \exp(s_j - s_{\max})$ where $s_{\max} = s_1$ is the closest neighbour's similarity. Subtracting $s_{\max}$ makes weights shift-invariant and numerically stable (the closest neighbour always has weight $e^0 = 1$, and less similar neighbours decay exponentially).
- **Aggregations** (with $W = \sum_{j=1}^k w_j$ and weighted mean $\bar{y}_w = \frac{1}{W}\sum_{j=1}^k w_j y_j$):
  - `vote`: rating class $c \in \{0,\dots,5\}$ with maximum weighted vote $\sum_{j: y_j = c} w_j$. Ties are broken toward the class closest to $\bar{y}_w$.
  - `median`: weighted median — smallest class $c$ whose cumulative weight reaches $\ge W / 2$.
  - `mean`: weighted mean rounded half-up ($\lfloor \bar{y}_w + 0.5 \rfloor$) and clipped to $[0, 5]$.

### 2.5 Hyperparameter Selection & Cross-Validation Results

Two levels of hyperparameters are tuned strictly inside the training data:
1. **Global feature weights $w_f$** (shared by all users): learned by **coordinate ascent** over the discrete grid $\{0, 0.5, 1, 2, 4\}$ for up to $3$ passes over all 17 features, starting from all ones and maximizing the mean best LOO score across all users.
2. **Per-user $k \in [1, 60]$ and aggregation method** (6 choices): selected independently for every user by **leave-one-out (LOO) validation** on that user's training ratings.
   - **Objective**: $\text{score} = \text{accuracy} - 0.01 \cdot \text{MAE}$ (MAE acts as a gentle tie-breaker when two configurations have identical exact-match accuracy).
   - **Smoothing over $k$**: Scores are smoothed with a **3-point moving average** over neighbouring values of $k$ (`k_smoothing = 3`) so an isolated lucky spike at one $k$ is not selected.

What the search found on `train.csv` ([report.tex:L96-L99](../../report/report.tex#L96-L99)):
- Only **3 of 17 features** received non-zero weight: `rating_pattern` ($w = 4.0$), `vote_count` ($w = 0.5$), and `overview` ($w = 0.5$); all other 14 TMDB features were zeroed out.
- Selected $k$ varies widely across users (mean $k \approx 23$).
- `vote/uniform` was the most frequently chosen aggregation ($123$ of $358$ users).

Outer **5-fold per-user cross-validation** summary ([report.tex:L106-L122](../../report/report.tex#L106-L122) and [README.md:L68-L78](../../task_1/README.md#L68-L78)):

| Model | Description | Accuracy | MAE | RMSE |
|---|---|---:|---:|---:|
| `user-mode` | baseline: user's most frequent rating | 0.4113 | 1.0526 | 1.5682 |
| `user-mean` | baseline: user's rounded mean rating | 0.3241 | 0.9721 | 1.2933 |
| `knn-tmdb-only` | TMDB features only, learned weights, per-user $k$ | 0.4059 | 1.0282 | 1.5212 |
| `knn-equal-weights` | all features, equal weights, per-user $k$ | 0.4096 | 1.0074 | 1.4956 |
| `knn-shared-k` | learned weights, one $k$ and aggregation for all users | 0.4263 | 0.9757 | 1.4693 |
| **`knn-global-weights`** | **learned weights, per-user $k$ and aggregation (submitted)** | **0.4296** | **0.9251** | **1.3945** |
| `knn-per-user-weights` | per-user weights and per-user $k$ | 0.4224 | 0.9479 | 1.4184 |

Key takeaways ([report.tex:L124-L131](../../report/report.tex#L124-L131)):
- Content features alone (`knn-tmdb-only`) score $0.4059$, slightly below the `user-mode` baseline ($0.4113$); individual TMDB features each score $\approx 0.38\text{–}0.40$ in LOO validation.
- `rating_pattern` is by far the strongest signal (weight $4.0$).
- Tuning $k$ and aggregation per user beats sharing them globally (`0.4296` vs. `0.4263`), whereas also tuning feature weights per user (`knn-per-user-weights`, `0.4224`) overfits the $\sim 90$ ratings available per user.

---

## 3. File-by-File Map

All package code lives in `task_1/src/movie_knn/`, with unit tests in `task_1/tests/`.

| File | Responsibility | Key symbols |
|---|---|---|
| [config.py](../../task_1/src/movie_knn/config.py) | Paths (`movie/`, `resources/tmdb/`, `submission.csv`), rating scale (`0..5`), and RNG seed (`42`). | `PROJECT_ROOT`, `TMDB_CACHE_DIR`, `RATINGS`, `RANDOM_STATE` |
| [data.py](../../task_1/src/movie_knn/data.py) | Read `movie.csv`, `train.csv`, `task.csv` and write `submission.csv`. | `load_movies`, `load_ratings`, `load_train`, `load_task`, `save_submission` |
| [tmdb.py](../../task_1/src/movie_knn/tmdb.py) | TMDB v3/v4 API client with retry/backoff and local per-movie JSON cache. | `TMDBClient`, `fetch_movies`, `load_cached` |
| [features.py](../../task_1/src/movie_knn/features.py) | Declarative specification of the 16 TMDB features and builder for the standardized similarity tensor. | `FeatureSpec`, `FEATURES`, `extract_features`, `SimilarityTensor` |
| [similarity.py](../../task_1/src/movie_knn/similarity.py) | Pairwise similarity functions (Jaccard, equality, scaled L1, TF-IDF cosine) and off-diagonal z-score standardization. | `set_similarity`, `categorical_similarity`, `numeric_similarity`, `text_similarity`, `standardize` |
| [collaborative.py](../../task_1/src/movie_knn/collaborative.py) | Adjusted cosine rating-pattern similarity with fast rank-1 user exclusion. | `RatingPatternSimilarity` |
| [knn.py](../../task_1/src/movie_knn/knn.py) | Vectorized kNN prediction across all 6 methods and all $k = 1\dots\text{max\_k}$ simultaneously, LOO masking, objective, and smoothing. | `Method`, `METHODS`, `predict_all_k`, `leave_one_out_predictions`, `objective`, `smooth_over_k` |
| [model.py](../../task_1/src/movie_knn/model.py) | Core recommender: user batching, coordinate ascent for global/per-user weights, LOO selection of $(k, \text{method})$, prediction, and baselines. | `ModelConfig`, `UserParams`, `KNNRecommender`, `UserModeBaseline`, `UserMeanBaseline` |
| [evaluation.py](../../task_1/src/movie_knn/evaluation.py) | Accuracy/MAE/RMSE metrics and 5-fold per-user cross-validation. | `metrics`, `per_user_folds`, `cross_validate` |
| [__main__.py](../../task_1/src/movie_knn/__main__.py) | CLI entry point (`python3 -m movie_knn {fetch,evaluate,predict}`) and experiment registry. | `BASELINES`, `EXPERIMENTS`, `build_tensor`, `fetch`, `evaluate`, `predict` |
| [tests/](../../task_1/tests/) | Unit tests for similarities, collaborative exclusion, vectorized kNN, and end-to-end recommender/CV. | `test_similarity.py`, `test_collaborative.py`, `test_knn.py`, `test_model.py` |

---

## 4. Step-by-Step Code Walkthrough

### Step 1 — Configuration ([config.py](../../task_1/src/movie_knn/config.py))
- [`PROJECT_ROOT`](../../task_1/src/movie_knn/config.py#L3) resolves two directories up from `src/movie_knn/config.py` to `task_1/`.
- Anchors data files ([config.py:L5-L11](../../task_1/src/movie_knn/config.py#L5-L11)): `MOVIES_PATH`, `TRAIN_PATH`, `TASK_PATH`, `TMDB_CACHE_DIR`, and `SUBMISSION_PATH`.
- Defines [`RATINGS = (0, 1, 2, 3, 4, 5)`](../../task_1/src/movie_knn/config.py#L13) and [`RANDOM_STATE = 42`](../../task_1/src/movie_knn/config.py#L14).

### Step 2 — Reading & Writing CSVs ([data.py](../../task_1/src/movie_knn/data.py))
- [`load_movies()`](../../task_1/src/movie_knn/data.py#L10-L14): Normalizes line endings and splits each line with `line.split(";", 2)` (at most 2 splits so semicolons inside movie titles don't break parsing). Indexes by integer `movie_id`.
- [`load_ratings()`](../../task_1/src/movie_knn/data.py#L17-L25): Reads headerless `;`-separated files with columns `["id", "user_id", "movie_id", "rating"]`, treating `"NULL"` as missing and using pandas nullable `"Int64"`.
- [`load_train()`](../../task_1/src/movie_knn/data.py#L28-L29) casts `rating` to plain `int`; [`load_task()`](../../task_1/src/movie_knn/data.py#L32-L33) keeps missing ratings.
- [`save_submission()`](../../task_1/src/movie_knn/data.py#L36-L39): Aligns predictions to `task.index` via `predictions.reindex(submission.index).astype(int)` and writes a headerless `;`-separated CSV.

### Step 3 — TMDB API Client & Local Cache ([tmdb.py](../../task_1/src/movie_knn/tmdb.py))
- [`TMDBClient`](../../task_1/src/movie_knn/tmdb.py#L20-L50):
  - Accepts either a v4 Bearer token (detected via `credential.startswith("eyJ")`) or a v3 `api_key` query parameter ([tmdb.py:L25-L28](../../task_1/src/movie_knn/tmdb.py#L25-L28)), loaded from `.env` by [`from_env()`](../../task_1/src/movie_knn/tmdb.py#L30-L36).
  - [`movie_details(tmdb_id)`](../../task_1/src/movie_knn/tmdb.py#L38-L50) calls `/movie/{tmdb_id}?append_to_response=credits,keywords&language=en-US` with up to `5` retries and exponential backoff (`Retry-After` or `2**attempt`) on HTTP `429` or `5xx`.
- [`fetch_movies()`](../../task_1/src/movie_knn/tmdb.py#L57-L68): Downloads only uncached movies (unless `force=True`) into `resources/tmdb/{tmdb_id}.json`.
- [`load_cached()`](../../task_1/src/movie_knn/tmdb.py#L71-L78): Reads all 200 cached JSON files offline without needing an API key.

### Step 4 — Feature Extraction & Similarity Tensor ([features.py](../../task_1/src/movie_knn/features.py))
- [`FeatureSpec`](../../task_1/src/movie_knn/features.py#L12-L16) pairs each feature's `name`, `kind` (`"set"`, `"categorical"`, `"numeric"`, `"log_numeric"`, `"text"`), and extraction function.
- [`FEATURES`](../../task_1/src/movie_knn/features.py#L41-L58) declares all 16 TMDB features:
  - 8 set features (using `frozenset` of names; `cast` takes top `TOP_CAST = 8` sorted by billing `order`, `countries` uses `iso_3166_1`, `directors` filters `job == "Director"`, `writers` filters `department == "Writing"`, `composers` filters `job == "Original Music Composer"`).
  - 2 categorical features (`original_language`, `belongs_to_collection.name`).
  - 3 numeric (`year` parsed from first 4 digits of `release_date`, `runtime`, `vote_average`) and 2 log-numeric (`vote_count`, `budget`) — where [`_positive()`](../../task_1/src/movie_knn/features.py#L37-L38) maps `0`/missing to `np.nan` so unknown budgets/runtimes aren't treated as literal zeros.
  - 1 text feature joining non-empty `tagline` and `overview`.
- [`extract_features()`](../../task_1/src/movie_knn/features.py#L61-L66) builds a `200 × 16` DataFrame indexed by `movie_id`.
- [`SimilarityTensor`](../../task_1/src/movie_knn/features.py#L69-L88):
  - [`from_features()`](../../task_1/src/movie_knn/features.py#L75-L80) computes and standardizes each feature's $200 \times 200$ similarity matrix and stacks them into `values` of shape `(16, 200, 200)`.
  - [`positions(movie_ids)`](../../task_1/src/movie_knn/features.py#L86-L88) maps external `movie_id`s to `0..199` array indices.

### Step 5 — Per-Feature Similarities & Standardization ([similarity.py](../../task_1/src/movie_knn/similarity.py))
- [`set_similarity()`](../../task_1/src/movie_knn/similarity.py#L9-L14): Uses `MultiLabelBinarizer(sparse_output=True)` to build a binary incidence matrix $B$, computes intersections via $B B^\top$, unions via $|A_i| + |A_j| - |A_i \cap A_j|$, and divides safely (`where=union > 0`).
- [`categorical_similarity()`](../../task_1/src/movie_knn/similarity.py#L17-L20): Returns `1.0` where values are equal and both are non-`None` (so two movies with no collection do **not** match).
- [`numeric_similarity()`](../../task_1/src/movie_knn/similarity.py#L23-L33): Optionally applies `np.log1p(x)`, computes `low, high = np.nanpercentile(x, [5, 95])`, computes `1.0 - clip(|x_i - x_j| / spread, 0, 1)`, and fills any `NaN` entries with `np.nanmedian(similarity)`.
- [`text_similarity()`](../../task_1/src/movie_knn/similarity.py#L36-L38): `TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2)` followed by `cosine_similarity`, clipped to `[0, 1]`.

  > **How TF-IDF works here (`tagline + overview`):**
  > **TF-IDF** (*Term Frequency–Inverse Document Frequency*) converts each movie's text $d$ into a numeric vector over the vocabulary so that words distinctive to a few movies (e.g., `"spaceship"`, `"wizard"`) carry much more weight than generic words appearing in many descriptions (e.g., `"man"`, `"world"`):
  > - **Sublinear Term Frequency (`sublinear_tf=True`)**:
  >   $$\operatorname{tf}(t, d) = \begin{cases} 1 + \ln\bigl(\text{count}(t, d)\bigr) & \text{if } \text{count}(t, d) > 0 \\ 0 & \text{otherwise} \end{cases}$$
  >   Log-scaling dampens repetition so a word appearing 4 times doesn't outweigh a word appearing once by $4\times$.
  > - **Smooth Inverse Document Frequency** (scikit-learn default, $M = 200$ movies, $\operatorname{df}(t)$ = number of movies containing word $t$):
  >   $$\operatorname{idf}(t) = \ln\!\left(\frac{1 + M}{1 + \operatorname{df}(t)}\right) + 1$$
  >   Rare words get a large $\operatorname{idf}(t)$; words present in almost every movie shrink toward $1$.
  > - **$L_2$ normalization** (default `norm="l2"`): Each movie's vector $v_d$ with entries $\operatorname{tf}(t, d)\cdot\operatorname{idf}(t)$ is scaled to unit length ($\hat{v}_d = v_d / \|v_d\|_2$), so long descriptions don't overpower short ones.
  > - **Filtering parameters**:
  >   - `stop_words="english"` removes filler words (`"the"`, `"and"`, `"is"`, …).
  >   - `min_df=2` drops words that appear in only 1 movie (e.g., unique character names): a word in a single movie can never match another movie, and keeping it would only inflate that movie's norm $\|v_d\|_2$ and dilute real matches.
  > - **Pairwise similarity**: `cosine_similarity(tfidf)` computes $\hat{v}_i \cdot \hat{v}_j \in [0, 1]$ (since all TF-IDF weights are non-negative), and `np.clip(..., 0.0, 1.0)` guards against tiny floating-point overshoot (e.g. `1.0000000000000002`).

- [`standardize()`](../../task_1/src/movie_knn/similarity.py#L50-L55): Extracts off-diagonal entries `similarity[~np.eye(n, dtype=bool)]` and returns `(similarity - mean) / std` (or zeros if `std == 0`).

### Step 6 — Collaborative Rating-Pattern Similarity ([collaborative.py](../../task_1/src/movie_knn/collaborative.py))

[`RatingPatternSimilarity`](../../task_1/src/movie_knn/collaborative.py#L5-L40) computes the **adjusted cosine similarity** between movies while excluding the target user's own ratings.

#### Why `dot` and `squared_norm` are needed for cosine similarity
Recall the definition of cosine similarity between two movies $i$ and $j$, represented by their mean-centered rating vectors $c_i, c_j \in \mathbb{R}^U$ (where $c_{i, v} = r_{i, v} - \bar{r}_v$, or $0$ if user $v$ didn't rate movie $i$):

$$\cos(c_i, c_j) = \frac{c_i \cdot c_j}{\|c_i\|_2 \, \|c_j\|_2} = \frac{\overbrace{\sum_{v=1}^{U} c_{i, v}\, c_{j, v}}^{\text{dot product}}}{\sqrt{\underbrace{\sum_{v=1}^{U} c_{i, v}^2}_{\text{squared norm of } i} \;\cdot\; \underbrace{\sum_{v=1}^{U} c_{j, v}^2}_{\text{squared norm of } j}}}$$

Cosine similarity has **two ingredients**:
1. **The numerator (`dot`)**: the pairwise dot product $\sum_v c_{i, v} c_{j, v}$ between movie $i$ and movie $j$. In matrix form, $C C^\top$ (where $C$ is the $M \times U$ centered rating matrix) computes all $M \times M$ pairwise dot products at once.
2. **The denominator (from `squared_norm`)**: the product of Euclidean norms $\|c_i\|_2 \|c_j\|_2 = \sqrt{\|c_i\|_2^2 \cdot \|c_j\|_2^2}$. Notice that a movie's dot product with *itself* is its squared Euclidean norm: $(C C^\top)_{i, i} = \sum_v c_{i, v}^2 = \|c_i\|_2^2$, so `np.diag(self._dot)` gives all $M$ squared norms for free.

#### Why store `dot` and *squared* norm (instead of norms or final cosines)?
We need a slightly different cosine matrix for **each of the 358 users**, with that user $u$'s column removed. Naively dropping column $u$ and multiplying a $(200 \times 357) \times (357 \times 200)$ matrix 358 times is wasteful.

Because **sums are additive** (whereas square roots and quotients are not), storing the raw sums `self._dot` and `self._squared_norm` lets us remove user $u$ in a single subtraction:

$$\text{dot}^{(-u)}(i, j) = \sum_{v \ne u} c_{i, v}\, c_{j, v} = \underbrace{\sum_{v=1}^{U} c_{i, v}\, c_{j, v}}_{\text{\texttt{self.\_dot[i, j]}}} - \underbrace{c_{i, u}\, c_{j, u}}_{\text{\texttt{np.outer(own, own)}}}$$

$$\text{squared\_norm}^{(-u)}(i) = \sum_{v \ne u} c_{i, v}^2 = \underbrace{\sum_{v=1}^{U} c_{i, v}^2}_{\text{\texttt{self.\_squared\_norm[i]}}} - \underbrace{c_{i, u}^2}_{\text{\texttt{own**2}}}$$

Only **after** subtracting user $u$'s contribution do we take the square root and divide to get the exact user-excluded cosine similarity.

#### Line-by-line walkthrough
1. [`fit(train)`](../../task_1/src/movie_knn/collaborative.py#L9-L20):
   - Pivots `train` to a `(M, U)` table aligned to `self.movie_ids`, subtracts each user's mean rating (`ratings - ratings.mean(axis=0)`), and fills missing entries with `0.0` so unrated movies contribute $0$ to dot products and norms (`self._centered`, [collaborative.py:L10-L12](../../task_1/src/movie_knn/collaborative.py#L10-L12)).
   - Maps `user_id -> column index` in `self._user_column` ([collaborative.py:L13](../../task_1/src/movie_knn/collaborative.py#L13)).
   - Precomputes `self._dot = self._centered @ self._centered.T` (shape `(M, M)`) and `self._squared_norm = np.diag(self._dot).copy()` (shape `(M,)`) ([collaborative.py:L14-L15](../../task_1/src/movie_knn/collaborative.py#L14-L15)).
   - Computes the full cosine matrix once to extract global off-diagonal `self._mean` and `self._std` so every user's similarity matrix is z-score standardized on the same scale ([collaborative.py:L17-L19](../../task_1/src/movie_knn/collaborative.py#L17-L19)).
2. [`for_user(user_id, rows, columns)`](../../task_1/src/movie_knn/collaborative.py#L22-L29):
   - Fetches user `user_id`'s centered rating column `own` (or a zero vector for an unseen user via [`_own_ratings()`](../../task_1/src/movie_knn/collaborative.py#L31-L34)).
   - Slices only the requested `(rows, columns)` submatrix via `np.ix_(rows, columns)` (e.g., `90 × 90` during LOO validation or `30 × 90` during prediction) and subtracts user `user_id`'s rank-1 contribution ([collaborative.py:L26-L27](../../task_1/src/movie_knn/collaborative.py#L26-L27)):
     ```python
     dot = self._dot[np.ix_(rows, columns)] - np.outer(own[rows], own[columns])
     squared_norm = self._squared_norm - own**2
     ```
   - Calls [`_cosine(dot, squared_norm[rows], squared_norm[columns])`](../../task_1/src/movie_knn/collaborative.py#L36-L40), which computes `denominator = np.sqrt(np.outer(row_norm, column_norm))` and safely divides `dot / denominator` (`0.0` where `denominator == 0`).
   - Standardizes with `(similarity - self._mean) / self._std` ([collaborative.py:L29](../../task_1/src/movie_knn/collaborative.py#L29)).

### Step 7 — Vectorized kNN Prediction & LOO Objective ([knn.py](../../task_1/src/movie_knn/knn.py))
- [`METHODS`](../../task_1/src/movie_knn/knn.py#L19-L21): The 6 `(aggregation, weighting)` pairs in fixed order: `vote/uniform`, `vote/similarity`, `median/uniform`, `median/similarity`, `mean/uniform`, `mean/similarity`.
- [`predict_all_k(similarity, ratings, max_k)`](../../task_1/src/movie_knn/knn.py#L24-L49):
  Works on both single-user `(n_queries, n_train)` and batched `(n_users, n_queries, n_train)` arrays, computing predictions for **all 6 methods and every $k \in \{1, \dots, \text{max\_k}\}$ in one vectorized pass**:
  1. Stable-sorts neighbour indices by descending similarity (`np.argsort(-similarity, axis=-1, kind="stable")[..., :max_k]`) and gathers `neighbour_similarity` and `neighbour_ratings` ([knn.py:L26-L28](../../task_1/src/movie_knn/knn.py#L26-L28)).
  2. One-hot encodes neighbour ratings against `CLASSES = [0, 1, 2, 3, 4, 5]` ([knn.py:L29](../../task_1/src/movie_knn/knn.py#L29)).
  3. For each weighting (`uniform`: `1`, `similarity`: `exp(s - s_max)`), uses **`np.cumsum`** along the neighbour axis so slice `k - 1` holds the exact prefix sum for the top-$k$ neighbours ([knn.py:L33-L39](../../task_1/src/movie_knn/knn.py#L33-L39)):
     - `histogram`: cumulative weighted class counts for each $k$.
     - `total`: cumulative total weight $W$ for each $k$.
     - `mean`: cumulative weighted average rating $\bar{y}_w$ for each $k$.
  4. Computes the 3 aggregations ([knn.py:L40-L46](../../task_1/src/movie_knn/knn.py#L40-L46)):
     - **Vote**: `argmax(histogram - 1e-9 * |CLASSES - mean|)` — the tiny penalty breaks exact vote ties in favour of the class closest to $\bar{y}_w$.
     - **Median**: `argmax(cumsum(histogram) >= total / 2)` — first class where cumulative weight hits half of total weight.
     - **Mean**: `clip(floor(mean + 0.5), 0, 5)` — round-half-up.
  5. Stacks all 6 methods and moves the $k$-axis to position 1, returning shape `(6, max_k, ...)` ([knn.py:L48-L49](../../task_1/src/movie_knn/knn.py#L48-L49)).
- [`leave_one_out_predictions()`](../../task_1/src/movie_knn/knn.py#L52-L55): Masks the diagonal of the `(..., n, n)` similarity matrix with `-np.inf` so a movie can never be its own neighbour, then calls `predict_all_k(..., min(max_k, n - 1))`.
- [`objective()`](../../task_1/src/movie_knn/knn.py#L58-L61): Computes `accuracy - mae_penalty * mae` along the movie axis.
- [`smooth_over_k()`](../../task_1/src/movie_knn/knn.py#L64-L70): Edge-pads the $k$-axis by `window // 2` and applies a 1D uniform moving-average convolution (`window = 3`).

### Step 8 — Recommender, Batching & Coordinate Ascent ([model.py](../../task_1/src/movie_knn/model.py))
- [`ModelConfig`](../../task_1/src/movie_knn/model.py#L14-L26): Holds all knobs with defaults matching the submitted `knn-global-weights` model (`max_k=60`, `k_smoothing=3`, `mae_penalty=0.01`, `use_rating_pattern=True`, `learn_global_weights=True`, `weight_grid=(0.0, 0.5, 1.0, 2.0, 4.0)`, `global_passes=3`, `per_user_k=True`, `per_user_weights=False`, `per_user_passes=1`, `per_user_min_gain=0.02`).
- [`KNNRecommender.fit(train)`](../../task_1/src/movie_knn/model.py#L61-L83):
  1. If `use_rating_pattern` is `True`, fits `RatingPatternSimilarity` on `train` and appends `"rating_pattern"` to `feature_names_`.
  2. Groups users with identical training set size into rectangular [`_UserBatch`](../../task_1/src/movie_knn/model.py#L36-L45) objects via [`_make_batches()`](../../task_1/src/movie_knn/model.py#L109-L126) so all 358 users (each having 90 movies, or 72 in 5-fold CV) are evaluated in a single vectorized NumPy batch (`feature_similarity` shape `(F, U, N, N)` in `float32`).
  3. Saves each user's `(positions, ratings)` and the global mode `_fallback_rating` for cold-start users.
  4. Starts with uniform weights `np.ones(F)`; if `learn_global_weights` is `True`, runs [`_learn_global_weights()`](../../task_1/src/movie_knn/model.py#L153-L169):
     - Up to `global_passes = 3` sweeps over all features; for each feature tries every value in `(0.0, 0.5, 1.0, 2.0, 4.0)` (skipping unchanged or all-zero weight vectors) and accepts any improvement `> 1e-9` in [`_mean_best_score()`](../../task_1/src/movie_knn/model.py#L149-L151). Stops early if a full pass makes no improvement.
  5. Inside [`_validation_scores()`](../../task_1/src/movie_knn/model.py#L136-L141), combines features for the whole batch in one contraction: `np.einsum("uf,funm->unm", normalized, batch.feature_similarity)`, then runs LOO predictions, objective, and `smooth_over_k`.
  6. Optionally runs [`_learn_user_weights()`](../../task_1/src/movie_knn/model.py#L171-L184) (for `knn-per-user-weights`), accepting a per-user weight change only if it improves that user's score by at least `per_user_min_gain = 0.02`.
  7. Calls [`_select_neighbourhood()`](../../task_1/src/movie_knn/model.py#L186-L196) to store each user's winning `UserParams(method, k, weights)` — either per-user argmax (`per_user_k=True`) or global mean argmax (`per_user_k=False`).
- [`KNNRecommender.predict(queries)`](../../task_1/src/movie_knn/model.py#L85-L97):
  - Initializes predictions with `_fallback_rating` (global mode).
  - For each user in `queries`, computes the `(n_queries, n_train)` similarity matrix via [`_user_similarity()`](../../task_1/src/movie_knn/model.py#L128-L134) (using `tensordot` for content features + `rating_pattern.for_user(...)` if enabled), calls `predict_all_k(..., params.k)`, and extracts `[METHODS.index(params.method), params.k - 1]`.
- [`describe()`](../../task_1/src/movie_knn/model.py#L99-L107): Exports per-user `k`, `method`, and all 17 feature weights to a DataFrame (saved to `resources/user_params.csv`).
- Baselines ([model.py:L199-L214](../../task_1/src/movie_knn/model.py#L199-L214)):
  - [`UserModeBaseline`](../../task_1/src/movie_knn/model.py#L199-L205): Predicts each user's most frequent training rating (`mode().max()` breaks ties upward).
  - [`UserMeanBaseline`](../../task_1/src/movie_knn/model.py#L208-L214): Predicts each user's mean training rating rounded half-up.

### Step 9 — Per-User Cross-Validation ([evaluation.py](../../task_1/src/movie_knn/evaluation.py))
- [`metrics()`](../../task_1/src/movie_knn/evaluation.py#L16-L22): Computes `accuracy`, `mae`, and `rmse`.
- [`per_user_folds()`](../../task_1/src/movie_knn/evaluation.py#L25-L28): Permutes each user's rows with `RANDOM_STATE = 42` and assigns `shuffled_rank % n_folds`, giving every user **72 training and 18 test movies per fold**.
- [`cross_validate()`](../../task_1/src/movie_knn/evaluation.py#L31-L40): Fits a fresh recommender on each training fold (`folds != fold`) — including refitting `RatingPatternSimilarity`, global weights, and per-user `(k, method)` — and evaluates on the held-out fold (`folds == fold`), guaranteeing zero leakage from the outer test fold.

### Step 10 — CLI Entry Point ([__main__.py](../../task_1/src/movie_knn/__main__.py)) & [Makefile](../../task_1/Makefile)
Defines the 2 baselines ([__main__.py:L17-L20](../../task_1/src/movie_knn/__main__.py#L17-L20)) and 5 kNN experiments ([__main__.py:L22-L28](../../task_1/src/movie_knn/__main__.py#L22-L28)) via `dataclasses.replace(DEFAULT_MODEL, ...)`, and exposes three subcommands:
- [`fetch`](../../task_1/src/movie_knn/__main__.py#L37-L38) (`make fetch`): Downloads TMDB JSON files into `resources/tmdb/`.
- [`evaluate`](../../task_1/src/movie_knn/__main__.py#L41-L55) (`make evaluate`): Runs 5-fold CV across all baselines and experiments (or a subset via `--only`) and prints the summary table.
- [`predict`](../../task_1/src/movie_knn/__main__.py#L58-L66) (`make submission`): Fits `knn-global-weights` (or `--model`) on all of `train.csv`, writes `submission.csv`, and optionally exports `resources/user_params.csv` (`--params`).

### Step 11 — Unit Tests ([tests/](../../task_1/tests/))
- [test_similarity.py](../../task_1/tests/test_similarity.py): Verifies Jaccard values (including empty sets), `None`-ignoring categorical equality, numeric range/NaN imputation, TF-IDF shared-word ordering, and zero-mean/unit-std off-diagonal standardization.
- [test_collaborative.py](../../task_1/tests/test_collaborative.py): Verifies [`test_similarity_for_user_ignores_their_own_ratings()`](../../task_1/tests/test_collaborative.py#L16-L27) (flipping user 0's ratings leaves `for_user(0)` bit-for-bit identical up to `1e-12`) and unknown-user fallback.
- [test_knn.py](../../task_1/tests/test_knn.py): Verifies $k=1$ nearest-neighbour copying, `vote`/`median`/`mean` over 3 neighbours, LOO diagonal exclusion, equivalence of batched vs. single-user predictions, and shape/constant preservation in `smooth_over_k`.
- [test_model.py](../../task_1/tests/test_model.py): Builds a synthetic two-cluster dataset and verifies coordinate ascent assigns higher weight to the informative feature than noise, CV accuracy exceeds `95%`, per-user weights produce valid `0..5` predictions, and `per_user_folds` is perfectly balanced per user.

---

## 5. Quick Reference: Likely Questions & Answers

1. **Why standardize every per-feature similarity matrix over off-diagonal entries only?**
   Different similarity metrics have completely different scales and sparsity (e.g., `collection` equality is mostly $0$, while `year` similarity is mostly $0.5\text{–}0.9$). Z-scoring makes a weight of $w_f = 1$ mean the same contribution across features ([similarity.py:L50-L55](../../task_1/src/movie_knn/similarity.py#L50-L55)). Excluding the diagonal keeps self-similarities (`1.0`) from skewing the mean and standard deviation.

2. **Why use the 5th–95th percentile range instead of `max - min` for numeric features?**
   A single outlier movie (e.g., an unusually old film or huge blockbuster budget) would stretch `max - min` and squash all normal movies' similarities close to `1.0`. The 5th–95th percentile spread is robust to extreme values ([similarity.py:L27-L29](../../task_1/src/movie_knn/similarity.py#L27-L29)).

3. **How does `RatingPatternSimilarity` avoid leaking a user's own ratings — and how does it stay fast?**
   It precomputes the full Gram matrix `C @ C.T` and squared norms once in `fit()`. When computing similarity for user $u$, it subtracts user $u$'s rank-1 outer product `np.outer(own, own)` and `own**2` ([collaborative.py:L26-L27](../../task_1/src/movie_knn/collaborative.py#L26-L27)), mathematically identical to dropping user $u$'s column before computing adjusted cosine, verified by [`test_similarity_for_user_ignores_their_own_ratings()`](../../task_1/tests/test_collaborative.py#L16-L27).

4. **Why did `rating_pattern` get weight `4.0` while 14 of 16 TMDB features got weight `0.0`?**
   User taste on these 200 movies correlates much more strongly with how *other similar users* rated the movies than with static metadata like genre, cast, or release year. Content features alone (`knn-tmdb-only`, `0.4059`) couldn't beat `user-mode` (`0.4113`), whereas adding `rating_pattern` lifted CV accuracy to `0.4296`. (Note: using other users' ratings makes it a collaborative feature rather than pure content-based kNN, as acknowledged in [report.tex:L73-L78](../../report/report.tex#L73-L78).)

5. **Why smooth LOO scores over $k$ and subtract $0.01 \cdot \text{MAE}$?**
   With only 72–90 training movies per user, exact-match accuracy can fluctuate noisily from $k$ to $k+1$ and have many ties. A 3-point moving average ([knn.py:L64-L70](../../task_1/src/movie_knn/knn.py#L64-L70)) prevents picking an isolated lucky $k$, and the `- 0.01 * mae` term ([knn.py:L58-L61](../../task_1/src/movie_knn/knn.py#L58-L61)) breaks accuracy ties in favour of predictions closer to the true rating.

6. **Why did `knn-global-weights` (`0.4296`) beat `knn-per-user-weights` (`0.4224`)?**
   Selecting `(k, method)` per user fits only 2 discrete choices on 90 ratings (low variance, helpful because users differ in how consistent their ratings are). Tuning 17 feature weights per user adds too many degrees of freedom for 90 samples and overfits LOO validation, even with a `per_user_min_gain = 0.02` guard ([model.py:L171-L184](../../task_1/src/movie_knn/model.py#L171-L184)).

7. **How is the search over 6 methods × 60 values of $k$ × 358 users fast enough for coordinate ascent and 5-fold CV?**
   Users with the same number of training ratings are stacked into a single batch tensor `(F, U, N, N)` ([model.py:L109-L126](../../task_1/src/movie_knn/model.py#L109-L126)), combined via one `np.einsum` ([model.py:L138](../../task_1/src/movie_knn/model.py#L138)), sorted once per candidate weight vector, and evaluated for all $k = 1\dots 60$ and all 6 aggregation methods in parallel using `np.cumsum` ([knn.py:L24-L49](../../task_1/src/movie_knn/knn.py#L24-L49)).
