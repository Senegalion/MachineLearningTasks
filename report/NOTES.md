Explain

# Task 1 - KNN

1. Explain Jaccard index.
   - Measures the similarity between two finite sets $A$ and $B$ as the size of their intersection divided by the size of their union:
     $$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
   - Ranges from `0` (disjoint sets) to `1` (identical sets).
   - In Task 1, it compares set-valued movie metadata (genres, keywords, top-8 cast, directors, writers, composers, production companies, countries) — e.g., two movies sharing 2 out of 4 combined genres have a Jaccard similarity of `0.5`.

2. What is "s" in numeric similarity: "1 − min(1, |a − b|/s)"
   - $s$ is the **5th-to-95th percentile range** ($P_{95} - P_5$) of that numeric feature across all movies.
   - Dividing $|a - b|$ by $s$ scales the difference to $[0, 1]$ (clamped at `1` via $\min(1, \dots)$), and subtracting from `1` converts distance into similarity (`1` when $a = b$, `0` when $|a - b| \ge s$).
   - Using $P_{95} - P_5$ instead of $\max - \min$ makes the scaling **robust to extreme outliers** (e.g., an unusually large budget or very old release year does not compress all normal movies' similarities close to `1`).

3. Explain TF-IDF vectos.
   - **TF-IDF** (*Term Frequency – Inverse Document Frequency*) converts text (here: each movie's `tagline + overview`) into a numeric vector where each coordinate corresponds to a term:
     - **TF (Term Frequency):** how often a term appears in that movie's text.
     - **IDF (Inverse Document Frequency):** $\log(N / \text{df}_t)$ — downweights common words appearing in many movies (e.g., "life", "story") and upweights distinctive words (e.g., "wizard", "heist").
   - Taking the **cosine similarity** between two movies' TF-IDF vectors measures overlap in their distinctive vocabulary, independent of text length.

4. Explain adjusted cosine.
   - Standard cosine similarity between item rating vectors ignores that users have different rating baselines (harsh vs. generous raters).
   - **Adjusted cosine** first **mean-centers each user's ratings** (subtracts user $u$'s mean rating $\bar{r}_u$ from each rating $r_{u,i}$), then computes cosine similarity between the two movies' vectors of centered ratings across users who rated both:
     $$\operatorname{sim}(i, j) = \frac{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)}{\sqrt{\sum_{u \in U_{i,j}} (r_{u,i} - \bar{r}_u)^2}\sqrt{\sum_{u \in U_{i,j}} (r_{u,j} - \bar{r}_u)^2}}$$
   - It captures whether users tend to rate both movies above or below their own average (a collaborative signal). When predicting for a given user, that user's own ratings are excluded to avoid data leakage.

5. z-score over its off-diagonal entries.
   - Each feature $f$ produces an $N \times N$ similarity matrix $S_f$. Different features have very different raw distributions (e.g., binary `collection` equality is mostly `0`, whereas `runtime` similarity is clustered near `0.7–0.9`).
   - **z-score standardization** ($\tilde{S}_f(i, j) = (S_f(i, j) - \mu_f) / \sigma_f$) puts every feature on the same scale (mean `0`, std `1`) so the weighted average isn't dominated by features with larger raw spread or offset.
   - Computed over **off-diagonal entries only** ($i \neq j$) because diagonal entries are trivial self-similarities ($S_f(i, i) = 1$); including them would bias $\mu_f$ and $\sigma_f$, and self-similarity is never used for neighbour lookup anyway.

6. why exp(s - s_max) weight?
   - Assigns **exponentially decaying positive weights** based on how close each neighbour's similarity $s$ is to the closest neighbour's similarity $s_{\max}$: the closest neighbour gets weight $\exp(0) = 1$, while less similar neighbours ($s < s_{\max}$) get smaller weights in $(0, 1)$.
   - Two key reasons for this form:
     1. **Handles negative similarities:** Because similarities are z-scored, $s$ can be negative; raw $s$ cannot be used as a weight, whereas $\exp(\cdot)$ is always strictly positive.
     2. **Numerical stability (softmax trick):** Subtracting $s_{\max}$ keeps all exponents $\le 0$, preventing overflow while preserving the exact relative weight ratios between neighbours.

7. MAE - why used as tie-breaker?
   - Each user has only ~90 ratings, so **exact accuracy** changes in coarse steps ($\approx 1/90$) and frequently produces **ties** between candidate $k$ values or aggregation rules.
   - Exact accuracy also ignores how far off a wrong prediction is (being off by 1 star is penalized the same as being off by 4 stars).
   - Optimizing $\text{accuracy} - 0.01 \cdot \text{MAE}$ keeps exact accuracy as the primary criterion while breaking ties in favor of configurations whose errors are **smaller in magnitude**.

8. smoothed scores over 3 neighbours? why?
   - On ~90 ratings per user, the leave-one-out score curve as a function of $k \in [1, 60]$ is **noisy** — an isolated value of $k$ can spike purely by luck on a few samples.
   - Averaging the score over $(k-1, k, k+1)$ (a 3-point moving average) smooths out random spikes and selects a $k$ in a **stable region** of good performance, reducing hyperparameter overfitting.

9. Why leave-one-out is used to select k and later 5-fold cross-validation is used to evaluate the model?
   - This is **nested validation**, separating *hyperparameter tuning* from *model evaluation* so the reported score isn't optimistically biased:
     - **Outer 5-fold CV** gives an unbiased estimate of generalization performance by holding out 20% of each user's ratings as an untouched validation fold.
     - **Inner LOO (leave-one-out)** runs *inside the 80% training fold* to pick per-user $k$ and aggregation. With only ~72 training ratings per user in a fold, LOO preserves almost all data for neighbour lookup (71 of 72 movies) and is **fast for KNN** because the similarity matrix is precomputed once (leaving a movie out is just masking itself).
   - Reporting the LOO score used to pick $k$ as the final metric would leak validation information and overestimate true performance.

# Task 2 - Decision Trees

1. Explain how 626 tabular features were obtained.
   - Constructed in `TabularFeatures.from_raw` (`task_2/src/movie_dt/features.py`) from the TMDB metadata of all movies in the dataset by horizontally stacking two blocks:
     - **619 binary (one-hot / multi-hot) indicator columns:** every unique value across the movie catalog for three set-valued attributes — **genres**, **directors** (crew with `job == "Director"`), and **top-3 billed cast** (first 3 cast members sorted by billing `order`). Each unique name becomes a `0`/`1` column (`genre:...`, `director:...`, `cast:...`).
     - **7 numeric columns:** `year`, `runtime`, `vote_average`, `vote_count`, `revenue_budget_ratio` (`revenue / budget`), `budget`, and `revenue`, with missing values imputed by each feature's median across all movies.
   - Total: `619 binary indicators + 7 numeric features = 626` tabular features per movie.

2. What are one-hot indicators?
   - Binary (`0` or `1`) columns indicating the presence (`1`) or absence (`0`) of a categorical or set value.
   - For a single-valued categorical variable, *one-hot encoding* creates one column per category with exactly one `1` per row. For set-valued attributes like `genres`, `directors`, or `top-3 cast` (where a movie can have multiple entries), each unique value gets its own `0`/`1` indicator column (technically *multi-hot encoding*, commonly still referred to as one-hot indicators) — e.g., `genre:Action = 1` if the movie is an Action film and `0` otherwise.
   - Decision trees require numeric tabular features rather than raw string sets, so binary indicators allow splits like "Is this movie a Drama?" (`genre:Drama <= 0.5`).

3. What is a CART classifier? - Classification and Regression Trees. Is it valid to say that it is a CART classigier in this case if it isnt using Regression Trees?
   - **CART** (*Classification and Regression Trees*, Breiman et al., 1984) is a decision tree algorithm defined by strictly **binary splits** ($x_j \le t$) using **Gini impurity** for classification (or MSE/variance reduction for regression).
   - **Yes, it is completely valid and standard.** "CART" is the name of the algorithm family (distinguishing it from ID3, C4.5, or CHAID, which allow multi-way splits and use entropy/information gain). Calling it a **CART classifier** specifically denotes the classification mode of CART, not that regression trees are being used.

4. Explain "Split conditions: axis-aligned thresholds xj ≤ t, where t is the midpoint between consecutive distinct sorted values of feature j (t = 0.5 for binary indicators)."
   - **Axis-aligned:** Each split tests a **single feature** $x_j$ against a scalar threshold $t$ (as opposed to an oblique split combining multiple features), so the decision boundary is parallel to the coordinate axes.
   - **Midpoint between consecutive distinct sorted values:** For feature $j$, sort the values present in the current node: $v_1 \le v_2 \le \dots \le v_n$. Only points where $v_i \neq v_{i+1}$ can separate samples into different children, and choosing $t = (v_i + v_{i+1}) / 2$ places the threshold halfway between the two adjacent distinct values.
   - **$t = 0.5$ for binary indicators:** Binary features only take values `0` and `1`, so the only midpoint between consecutive distinct values is $(0 + 1)/2 = 0.5$. Thus $x_j \le 0.5$ routes all `0`s (absent) to the left child and all `1`s (present) to the right child.

5. confirm if Gini impurity equation in report is correct.
   - **Yes, it is completely correct:**
     $$\Delta G = G(S) - \frac{|S_L|}{|S|} G(S_L) - \frac{|S_R|}{|S|} G(S_R), \qquad G(S) = 1 - \sum_{c=0}^{5} p_c^2$$
   - $G(S)$ is the standard Gini impurity over the 6 rating classes $c \in \{0, \dots, 5\}$, where $p_c$ is the proportion of samples in node $S$ with class $c$ (`0` for a pure node, up to $1 - 1/6 \approx 0.833$ for an even 6-way mix).
   - $\Delta G$ is the parent impurity minus the size-weighted average impurity of the left and right children, matching the implementation in `task_2/src/movie_dt/tree.py`.

6. "every candidate split produces a child with fewer than min_samples_leaf = 16 movies" - shouldnt this be "any candidate..."?
   - **No — "every" is the logically correct phrasing.**
   - Many individual candidate splits will naturally violate `min_samples_leaf = 16` (for example, splitting on a rare director puts only 1–2 movies in the right child). Those invalid splits are simply skipped, not a reason to stop growing the node.
   - Growth stops only when **every** candidate split across all features and thresholds violates `min_samples_leaf = 16` — i.e., **no valid split exists** that leaves at least 16 movies in both children.

7. Why split into same classes in the image?
   - In `tree.png` (user 19), the node `vote_average <= 7.97` (`n=64`: `1:2, 2:6, 3:9, 4:8, 5:39`) splits into:
     - **Left leaf (`yes`, `n=42`):** `1:1, 2:5, 3:9, 4:6, 5:21` → majority class **`5`** (50.0% class 5)
     - **Right leaf (`no`, `n=22`):** `1:1, 2:1, 4:2, 5:18` → majority class **`5`** (81.8% class 5)
   - **Reason:** CART selects splits to maximize **Gini impurity decrease ($\Delta G$)**, not to force different majority classes in the two children.
     - Here, $G(S) \approx 0.588$, $G(S_L) \approx 0.675$, and $G(S_R) \approx 0.318$, giving a positive reduction $\Delta G = 0.588 - \frac{42}{64}(0.675) - \frac{22}{64}(0.318) \approx 0.036 > 10^{-4}$.
     - The split isolates a much purer high-confidence subset (82% class 5) from a mixed subset (50% class 5, 50% lower ratings), which improves class probability purity and would set up a useful further split at depth 3 — it only produces identical hard predictions because `max_depth = 2` stops growth immediately at those leaves.

# TASK 2 - Random forest

# TASK 3 - Person similarity

1. Explain Pearson similarity.
   - Measures the **linear correlation** between two users' ratings on the set $M_{u,v}$ of movies rated by both:
     $$\operatorname{pearson}(u, v) = \frac{\sum_{m \in M_{u,v}} (r_{u,m} - \bar{r}_u)(r_{v,m} - \bar{r}_v)}{\sqrt{\sum_{m \in M_{u,v}} (r_{u,m} - \bar{r}_u)^2}\sqrt{\sum_{m \in M_{u,v}} (r_{v,m} - \bar{r}_v)^2}}$$
     where $\bar{r}_u, \bar{r}_v$ are the users' mean ratings on $M_{u,v}$.
   - Lies in $[-1, 1]$: `+1` means ratings move together linearly, `0` means no linear relationship, `-1` means opposite tastes (in Task 3, non-positive similarities $\le 0$ are excluded).
   - Because it centers by the mean and divides by standard deviation, it is **invariant to shifts and scaling** (a user who always rates 1 star lower than another still has Pearson `1.0`). That is also why it underperforms `exact` here (`0.4449` vs `0.5511`): high Pearson correlation does not guarantee the two users give the *same* numeric rating, which hurts exact-match accuracy when directly aggregating raw neighbour ratings.

2. Is mode rating the median?
   - **No.**
     - **Mode** = the **most frequently occurring** rating given by the user (e.g., for `[1, 2, 3, 5, 5]`, the mode is `5`).
     - **Median** = the **middle value** when the ratings are sorted (for `[1, 2, 3, 5, 5]`, the median is `3`).
   - Using the **mode** as the fallback / tie-breaker is ideal when optimizing **exact accuracy**, because predicting a user's most frequent rating maximizes the chance of an exact match when neighbours tie or none rated the movie.

# TASK 4 - Matrix factorization

1. Explain "initialized from N (0, 0.1^2)"
   - **What it means:** $\mathcal{N}(0, 0.1^2)$ is a **normal (Gaussian) distribution** with mean $\mu = 0$ and variance $\sigma^2 = 0.1^2 = 0.01$ (standard deviation $\sigma = 0.1$). Every movie latent feature $x^m_i$ and user latent parameter $p^r_i$ ($i = 1, \dots, n$) is drawn independently from this distribution, so initial values are small random numbers centered around `0` (mostly within $[-0.2, 0.2]$).
   - **Why random ("to break symmetry"):** Because the prediction is a bilinear product $\sum_i p^r_i x^m_i$, the gradient for $p^r_i$ is proportional to $x^m_i$ and vice versa:
     - If initialized to **`0`**, all latent gradients are `0` and $x^m, p^r_{1..n}$ stay stuck at `0` forever (only the bias $p^r_0$ updates).
     - If initialized to the **same nonzero constant**, all $n$ latent dimensions receive identical gradients on every step and remain duplicate copies (effectively reducing the model to $n = 1$).
     - Random initialization gives each latent dimension a distinct starting point so they can specialize into different movie/taste factors.
   - **Why small ($\sigma = 0.1$):** Small values keep initial predictions close to `0`, avoiding large initial squared errors and unstable gradient steps (with $\alpha = 0.005$), while still cleanly breaking symmetry.
