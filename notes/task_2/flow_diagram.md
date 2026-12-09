# Task 2 (Decision Trees & Random Forest) — Execution Flow Diagrams

These diagrams trace the exact step-by-step path the `movie_dt` program takes, using `file.py :: function()` labels so you can follow along in the source code during questioning.

---

## 1. CLI Entry Point & All Subcommands

Every `make` target runs `PYTHONPATH=src python3 -m movie_dt <command>`, which enters `__main__.py`.

```mermaid
flowchart TD
    CLI["CLI: python3 -m movie_dt (subcommand)"] --> MAIN["__main__.py :: main()"]
    MAIN --> PARSE["__main__.py :: parse_args()"]
    PARSE -->|"fetch"| F["__main__.py :: fetch()"]
    PARSE -->|"evaluate"| E["__main__.py :: evaluate()"]
    PARSE -->|"tune"| T["__main__.py :: tune()"]
    PARSE -->|"predict"| P["__main__.py :: predict()"]
    PARSE -->|"draw"| D["__main__.py :: draw()"]

    F --> FM["data.py :: load_movies()"]
    FM --> FT["tmdb.py :: fetch_movies()"]
    FT --> FC["tmdb.py :: TMDBClient.movie_details() -> resources/tmdb/*.json"]

    E --> EC["__main__.py :: load_content()"]
    E --> ET["data.py :: load_train()"]
    E --> ECV["evaluation.py :: cross_validate()"]

    T --> TC["__main__.py :: load_content()"]
    T --> TT["data.py :: load_train()"]
    T --> TS["tuning.py :: search() -> GridSearchCV"]
    TS --> TR["tuning.py :: results_table() -> cv_grid_*.csv"]

    P --> PT["data.py :: load_task()"]
    P --> PF1["__main__.py :: _fit('tree')"]
    P --> PF2["__main__.py :: _fit('forest')"]
    PF1 --> PS1["data.py :: save_submission() -> submission_tree.csv"]
    PF2 --> PS2["data.py :: save_submission() -> submission_forest.csv"]
    PF1 --> PIMG["__main__.py :: _save_tree_image() -> tree.png"]

    D --> DF["__main__.py :: _fit('tree')"]
    DF --> DIMG["__main__.py :: _save_tree_image() -> tree.png"]
```

---

## 2. Main Submission Pipeline (`make submission` / `predict`)

This is the main path that produces `submission_tree.csv`, `submission_forest.csv`, and `tree.png`.

```mermaid
flowchart TD
    START["__main__.py :: predict()"] --> LT["data.py :: load_task() -> task.csv (10,740 rows, NULL ratings)"]

    subgraph BUILD_FEATURES ["Step 1: Build Movie Feature Matrix (runs once via global CONTENT cache)"]
        LC["__main__.py :: load_content()"] --> LM["data.py :: load_movies() -> movie.csv (200 movies)"]
        LM --> LCACHE["tmdb.py :: load_cached() -> reads 200 JSON files"]
        LCACHE --> EF["features.py :: extract_features() -> runs 10 FeatureSpec extractors"]
        EF --> FR["features.py :: TabularFeatures.from_raw()"]
        FR --> OH["features.py :: _one_hot() -> genres (17), directors (130), cast (472)"]
        FR --> FN["features.py :: _fill_numeric() -> 7 numeric cols, median-imputed"]
        OH --> MAT["TabularFeatures.values: float64 matrix (200 x 626)"]
        FN --> MAT
    end

    START --> FIT_T["__main__.py :: _fit('tree')"]
    FIT_T --> LC
    FIT_T --> LTRAIN["data.py :: load_train() -> train.csv (32,220 rows = 358 users x 90 movies)"]
    FIT_T --> PUC_FIT_T["model.py :: PerUserClassifier.fit() (kind='tree')"]

    subgraph PER_USER_TRAIN ["Step 2: Train One Classifier Per User (358 users)"]
        PUC_FIT_T --> GRP1["groupby('user_id') -> 90 rows per user"]
        GRP1 --> ROWS1["features.py :: TabularFeatures.rows() -> x: (90, 626), y: (90,)"]
        ROWS1 --> MK1["model.py :: _make_estimator()"]
        MK1 -->|"kind='tree'"| DTFIT["tree.py :: DecisionTree.fit(x, y)"]
        MK1 -->|"kind='forest'"| RFFIT["tree.py :: RandomForest.fit(x, y)"]
    end

    START --> FIT_F["__main__.py :: _fit('forest') -> reuses cached CONTENT"]
    FIT_F --> PUC_FIT_F["model.py :: PerUserClassifier.fit() (kind='forest')"]
    PUC_FIT_F --> GRP1

    subgraph PER_USER_PRED ["Step 3: Predict Missing Ratings in task.csv"]
        DTFIT --> PUC_PRED["model.py :: PerUserClassifier.predict(task)"]
        RFFIT --> PUC_PRED
        PUC_PRED --> GRP2["groupby('user_id') -> 30 movies per user"]
        GRP2 --> ROWS2["features.py :: TabularFeatures.rows() -> x: (30, 626)"]
        ROWS2 --> EST_PRED["tree.py :: DecisionTree.predict() or RandomForest.predict()"]
        EST_PRED --> SAVE["data.py :: save_submission() -> submission_tree.csv & submission_forest.csv"]
    end

    subgraph DRAW_TREE ["Step 4: Draw One User's Decision Tree"]
        DTFIT --> SAVE_IMG["__main__.py :: _save_tree_image()"]
        SAVE_IMG --> CHOOSE["__main__.py :: _choose_user() -> picks non-leaf, most classes, deepest"]
        CHOOSE --> VIZ["visualize.py :: draw_tree()"]
        VIZ --> LAY["visualize.py :: _layout() -> post-order x,y coordinates"]
        VIZ --> LAB["visualize.py :: _label() -> node text boxes"]
        LAY --> PNG["Saves tree.png via matplotlib"]
        LAB --> PNG
    end
```

---

## 3. Deep Dive Inside `tree.py` (Training & Prediction)

### 3A. Training: `RandomForest.fit()` and `DecisionTree._grow()`

```mermaid
flowchart TD
    RF_IN["tree.py :: RandomForest.fit(x, y)"] --> RF_LOOP["Loop 40 times (n_estimators = 40)"]
    RF_LOOP --> BOOT["Bootstrap sample: sample = tree_rng.integers(0, n, size=n)"]
    BOOT --> DT_IN["tree.py :: DecisionTree.fit(x_sample, y_sample)"]

    SINGLE_IN["Single tree: tree.py :: DecisionTree.fit(x, y)"] --> GROW["tree.py :: DecisionTree._grow(x, y, depth=0)"]
    DT_IN --> GROW

    GROW --> CNT["counts = np.bincount(y, minlength=6)"]
    CNT --> NODE["Create Node with tree.py :: majority_from_counts(counts, y.mean())"]
    NODE --> STOP{"Stop? pure OR depth >= max_depth OR len(y) < min_samples_split"}
    STOP -->|"Yes"| RET_LEAF["Return leaf Node"]
    STOP -->|"No"| FEAT{"max_features == 'sqrt'?"}
    FEAT -->|"Yes (Forest)"| SUB_F["Randomly sample sqrt(626) = 25 features without replacement"]
    FEAT -->|"No (Single Tree)"| ALL_F["Consider all 626 features"]

    SUB_F --> BS["tree.py :: _best_split(x, y, features, min_leaf, min_decrease)"]
    ALL_F --> BS

    subgraph BEST_SPLIT ["Inside tree.py :: _best_split() — Vectorized CART Search"]
        BS --> BS1["1. parent_gini = tree.py :: gini(parent_counts)"]
        BS1 --> BS2["2. Sort every candidate column: argsort + take_along_axis + y[order]"]
        BS2 --> BS3["3. Cumulative class counts per cut via cumsum(axis=0): shape (6, N-1, F)"]
        BS3 --> BS4["4. Compute left_gini, right_gini, and Gini gain for all (cut, feature) pairs"]
        BS4 --> BS5["5. Mask invalid cuts (equal adjacent values or < min_leaf on either side) with -inf"]
        BS5 --> BS6["6. argmax + unravel_index -> best (row, col); midpoint threshold = 0.5*(v[r] + v[r+1])"]
    end

    BS6 --> FOUND{"Valid split with gain > min_impurity_decrease?"}
    FOUND -->|"No"| RET_LEAF
    FOUND -->|"Yes"| MASK["left_mask = x[:, feature] <= threshold"]
    MASK --> REC_L["node.left = _grow(x[left_mask], y[left_mask], depth + 1)"]
    MASK --> REC_R["node.right = _grow(x[~left_mask], y[~left_mask], depth + 1)"]
    REC_L --> RET_NODE["Return internal Node"]
    REC_R --> RET_NODE
```

### 3B. Prediction: `DecisionTree.predict()` and `RandomForest.predict()`

```mermaid
flowchart LR
    X_IN["Movie feature rows x: (n_queries, 626)"] --> DT_P["tree.py :: DecisionTree.predict(x)"]
    DT_P --> ONE["For each row: tree.py :: _predict_one(row)"]
    ONE --> WALK["While not node.is_leaf: go left if row[feature] <= threshold else right"]
    WALK --> LEAF_OUT["Return node.prediction (int 0..5)"]

    X_IN --> RF_P["tree.py :: RandomForest.predict(x)"]
    RF_P --> STACK["Run DecisionTree.predict(x) on all 40 trees -> stack into (40, n_queries)"]
    STACK --> VOTE["tree.py :: majority_vote(votes)"]
    VOTE --> TIE["Most frequent rating per query; ties broken by closest to mean vote"]
```

---

## 4. Validation & Hyperparameter Tuning (`evaluate` & `tune`)

```mermaid
flowchart TD
    subgraph EVAL ["make evaluate"]
        EV["__main__.py :: evaluate()"] --> CV["evaluation.py :: cross_validate()"]
        CV --> FOLDS["evaluation.py :: per_user_folds() -> 5 folds, 18 test / 72 train per user"]
        FOLDS --> LOOP["For fold in 0..4: fit on folds != fold, predict on folds == fold"]
        LOOP --> MODELS["Runs 4 models: UserModeBaseline, UserMeanBaseline, tree, forest"]
        MODELS --> MET["evaluation.py :: metrics() -> accuracy, accuracy_pm1, mae, rmse"]
    end

    subgraph TUNE ["make tune"]
        TU["__main__.py :: tune()"] --> SRCH["tuning.py :: search()"]
        SRCH --> GRID["tuning.py :: _tree_param_grid() or _forest_param_grid() (skips split < 2*leaf)"]
        SRCH --> SPLIT["tuning.py :: cross_validator() -> PredefinedSplit(per_user_folds)"]
        SRCH --> WRAP["tuning.py :: _PerUserEstimator (sklearn BaseEstimator wrapper around PerUserClassifier)"]
        GRID --> GSCV["sklearn GridSearchCV (n_jobs=-1, refit='accuracy')"]
        SPLIT --> GSCV
        WRAP --> GSCV
        GSCV --> TAB["tuning.py :: results_table() -> sorts by accuracy desc, mae asc, simpler first"]
        TAB --> CSV["Writes resources/cv_grid_tree.csv & resources/cv_grid_forest.csv"]
    end
```
