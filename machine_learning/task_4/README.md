# Movie recommendations with collaborative filtering (matrix factorization)

Predicts how each person rates a movie (0–5) with the collaborative filtering algorithm from the lecture. Every movie gets `n` hidden features `x^m`, every person gets parameters `p^r`, and both are learned together from the existing ratings by gradient descent. Movie descriptions (`movie.csv`) are not used. The method is implemented from scratch in NumPy. No ready-made recommender library is used.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Usage

```bash
make evaluate    # 5-fold cross-validation of the selected model and two baselines
make tune        # grid-search n_features, regularization, and mean normalization
make submission  # fit on train.csv and write submission.csv
make test        # unit tests (including a numerical check of the gradients)
make zip         # build code.zip
```

`PYTHONPATH=src python3 -m movie_mf {evaluate,tune,predict} --help`.
Input files live in `movie/` (`train.csv`, `task.csv`).

## Method

`train.csv` has 358 people × 200 movies, with 90 known ratings per person. `task.csv` asks for 30 more per person. The ratings form the matrix `Y` (movies × people). `e^{r,m} = 1` when person `r` rated movie `m`. The NULL entries have `e = 0` and are never used in the cost or in the gradients.

### Model

```
f(x^m, p^r) = p^r_0 + p^r_1 x^m_1 + ... + p^r_n x^m_n
```

`x^m = (x^m_1 .. x^m_n)` are the features of movie `m` and `p^r = (p^r_0 .. p^r_n)` are the parameters of person `r`. As in the lecture, only the person has the free term `p^r_0`.

### Cost function

This is part 3 of the lecture: neither `x` nor `p` is known, so both are found together. The regularization of both `p` and `x` comes from the lecture remarks.

```
Q = 1/2 Σ_{r,m: e^{r,m}=1} (f(x^m, p^r) − y^{r,m})²  +  λ/2 ( Σ_r Σ_{i=1..n} (p^r_i)²  +  Σ_m Σ_{i=1..n} (x^m_i)² )
```

### Gradients

The gradients from parts 1 and 2 of the lecture, plus the regularization term:

```
∂Q/∂p^r_0 = Σ_{m: e=1} (f(x^m, p^r) − y^{r,m})
∂Q/∂p^r_i = Σ_{m: e=1} (f(x^m, p^r) − y^{r,m}) · x^m_i  + λ p^r_i
∂Q/∂x^m_i = Σ_{r: e=1} (f(x^m, p^r) − y^{r,m}) · p^r_i  + λ x^m_i
```

`tests/test_model.py` compares these analytic gradients with finite differences of `Q`.

### Optimization: alternating gradient descent

The lecture allows updating `x` and `p` either at the same time or alternately (one `x`, one `p`). This model alternates. Each iteration makes one gradient step on all `p^r` with `x` fixed (part 1), then one gradient step on all `x^m` with the new `p` fixed (part 2):

```
p ← p − α ∂Q/∂p
x ← x − α ∂Q/∂x
```

The simultaneous variant is available as `MatrixFactorization(update="simultaneous")`.

* The learning rate is `α = 0.005` and training runs for 5000 iterations of full-batch gradient descent. `Q` decreases in every iteration for all tested settings. The tests check this.
* `x` and `p_1..p_n` start from a normal distribution `N(0, 0.1²)` with seed 42, and `p_0` starts at 0. A random start is necessary: if every value starts at zero, all features get identical gradients and stay identical.

### Mean normalization

The lecture says this is used "sometimes". When it is enabled, each movie's average rating is subtracted from the known ratings before training and added back to the prediction. It is a hyperparameter here, so cross-validation decides whether to use it. The movie averages are computed only from the ratings given to `fit`. During cross-validation that means the training folds only.

### Prediction

The prediction is `f(x^m, p^r)`, plus the movie mean when mean normalization is on. It is rounded half up and clipped to 0–5.

### Assumptions (where the lecture notes leave a choice)

| Choice | Decision | Reason |
|--------|----------|--------|
| Regularize `p^r_0`? | no | It is a free term, like the intercept in linear regression, and shrinking it would only bias the person's average. The lecture's regularization note concerns the features `x` and the parameters that multiply them. |
| Which mean to subtract | the movie mean | The assignment hint says "subtraction of average movie evaluation". |
| Gradient form | full-batch sums, as in the notes | No stochastic or adaptive optimizer was added. |
| Selection metric | exact-match accuracy, with RMSE reported | This is the same criterion as in tasks 1–3. The submission is scored on integer ratings. |

## Validation and hyperparameters

`movie_mf tune` runs `sklearn.model_selection.GridSearchCV` with 5-fold cross-validation on `train.csv` over:

* `n_features ∈ {1, 2, 3, 5, 8, 10, 12, 15, 20, 50}`
* `λ ∈ {0, 0.5, 1, 2, 3, 5, 10, 20, 30}`
* `mean_normalization ∈ {True, False}`

That is 180 configurations. The folds are split inside each person, so every person keeps 72 ratings in every training split. There is no data leakage: the model, including the movie means, is fit only on the training folds and scored on the held-out ratings. `submission.csv` is fit on all of `train.csv`.

Cross-validated accuracy without mean normalization (rows `n`, columns `λ`):

| n \ λ | 0 | 0.5 | 1 | 2 | 3 | 5 | 10 | 20 | 30 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.351 | 0.349 | 0.348 | 0.344 | 0.344 | 0.342 | 0.339 | 0.331 | 0.326 |
| 2 | 0.360 | 0.355 | 0.355 | 0.353 | 0.353 | 0.352 | 0.344 | 0.333 | 0.328 |
| 3 | 0.369 | 0.367 | 0.366 | 0.365 | 0.364 | 0.361 | 0.351 | 0.336 | 0.328 |
| 5 | 0.389 | 0.388 | 0.386 | 0.384 | 0.384 | 0.379 | 0.363 | 0.337 | 0.328 |
| **8** | **0.396** | 0.395 | 0.393 | 0.393 | 0.393 | 0.390 | 0.369 | 0.341 | 0.328 |
| 10 | 0.391 | 0.391 | 0.394 | 0.393 | 0.392 | 0.389 | 0.371 | 0.341 | 0.328 |
| 12 | 0.387 | 0.386 | 0.390 | 0.391 | 0.392 | 0.391 | 0.371 | 0.341 | 0.328 |
| 15 | 0.376 | 0.381 | 0.385 | 0.386 | 0.392 | 0.386 | 0.371 | 0.340 | 0.328 |
| 20 | 0.357 | 0.360 | 0.372 | 0.378 | 0.378 | 0.383 | 0.372 | 0.340 | 0.328 |
| 50 | 0.281 | 0.333 | 0.345 | 0.366 | 0.371 | 0.373 | 0.363 | 0.340 | 0.328 |

The table shows both remarks from the lecture:

* **Small `n` underfits and large `n` overfits.** Without regularization, accuracy rises up to `n = 8` and then drops sharply, to 0.281 at `n = 50`.
* **A large `n` with regularization also works.** With `n = 50`, increasing `λ` restores accuracy from 0.281 to 0.373. Too much regularization underfits every model: at `λ = 30` everything collapses to about 0.328.

Mean normalization barely changes the result. The best configuration reaches 0.3931 with it and 0.3964 without it, which is within one standard deviation.

The selected configuration is the grid-search winner: **`n = 8`, `λ = 0`, no mean normalization** (`config.py`). This is the lecture's first option, a properly chosen feature dimension. The neighbouring configurations (`n = 8–12`, `λ = 0–3`) all score 0.391–0.396, so the choice is not a lucky spike. The full grid is in `resources/cv_grid.csv`.

## Results

5-fold cross-validation on `train.csv`, mean over folds (`python -m movie_mf evaluate`):

| Model | Accuracy | Accuracy std | Accuracy ±1 | MAE | RMSE |
|-------|----------|--------------|-------------|-----|------|
| matrix factorization (`n = 8`, `λ = 0`) | **0.3964** | 0.0055 | 0.7912 | 0.8821 | 1.2714 |
| baseline: movie's rounded mean | 0.2579 | 0.0070 | 0.6621 | 1.1329 | 1.4217 |
| baseline: person's rounded mean | 0.3241 | 0.0078 | 0.7533 | 0.9721 | 1.2933 |

## Project layout

```
src/movie_mf/
  __main__.py       command line
  config.py         paths, the rating scale, gradient descent settings, and the selected hyperparameters
  data.py           CSV input and the submission
  evaluation.py     metrics and per-person folds
  model.py          matrix factorization (cost, gradients, alternating gradient descent) and the baselines
  tuning.py         scikit-learn grid search
tests/test_model.py gradient check, masking of NULL ratings, convergence, reproducibility
movie/              train.csv and task.csv
resources/cv_grid.csv
```
