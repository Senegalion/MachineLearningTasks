"""Binary CART-style classifier: each node tests one feature with `x_j <= threshold`."""

from dataclasses import dataclass, field

import numpy as np

from movie_dt.config import N_CLASSES, RANDOM_STATE, RATINGS

CLASSES = np.asarray(RATINGS)


def gini(counts: np.ndarray) -> float:
    # counts is an array where counts[i] is the number of samples with class i
    total = counts.sum()
    if total <= 0:
        return 0.0
    probabilities = counts / total
    return float(1.0 - sum(p ** 2 for p in probabilities))


def majority_from_counts(counts: np.ndarray, mean: float) -> int:
    """Return the most frequent rating (0..5), breaking ties by closeness to `mean`."""
    max_count = max(counts)
    tied = [rating for rating, count in enumerate(counts) if count == max_count]
    return min(tied, key=lambda rating: abs(rating - mean))



@dataclass
class Node:
    prediction: int
    n_samples: int
    class_counts: np.ndarray
    feature_index: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


@dataclass(frozen=True)
class TreeConfig:
    max_depth: int = 2
    min_samples_split: int = 32
    min_samples_leaf: int = 16
    min_impurity_decrease: float = 1e-4
    max_features: str | None = None
    random_state: int = RANDOM_STATE


def _sort_feature(values: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return one feature column and its labels sorted by ascending feature value."""
    order = np.argsort(values, kind="mergesort")
    return values[order], y[order]


def _gini_gain(
    parent_gini: float,
    left_counts: list[int],
    right_counts: list[int],
    n_left: int,
    n_right: int,
) -> float:
    """Weighted Gini impurity decrease for a split with given left/right class counts."""
    n_total = n_left + n_right
    left_gini = 1.0 - sum((c / n_left) ** 2 for c in left_counts)
    right_gini = 1.0 - sum((c / n_right) ** 2 for c in right_counts)
    w_left = n_left / n_total
    w_right = n_right / n_total
    return parent_gini - (w_left * left_gini + w_right * right_gini)


def _best_split_for_feature(
    values: np.ndarray,
    y: np.ndarray,
    parent_counts: list[int],
    parent_gini: float,
    min_leaf: int,
) -> tuple[float, float] | None:
    """Scan all valid thresholds for a single feature and return the best (gain, threshold)."""
    sorted_values, sorted_y = _sort_feature(values, y)
    n_samples = len(sorted_y)

    # All samples have the same value for this feature, so no split can separate them.
    if sorted_values[0] == sorted_values[-1]:
        return None

    sorted_values_list = sorted_values.tolist()
    sorted_y_list = sorted_y.tolist()

    # Start with every sample on the right, then slide the split point left-to-right.
    left_counts = [0] * N_CLASSES
    right_counts = parent_counts.copy()

    best_gain = -np.inf
    best_threshold = 0.0

    for i in range(n_samples - 1):
        label = sorted_y_list[i]
        left_counts[label] += 1
        right_counts[label] -= 1

        n_left = i + 1
        n_right = n_samples - n_left

        # Enforce minimum leaf size on both sides.
        if n_left < min_leaf:
            continue
        if n_right < min_leaf:
            break

        # Cannot split between two samples with identical feature values.
        if sorted_values_list[i] == sorted_values_list[i + 1]:
            continue

        gain = _gini_gain(parent_gini, left_counts, right_counts, n_left, n_right)
        if gain > best_gain:
            best_gain = gain
            # Midpoint threshold between adjacent sorted values (gives 0.5 for 0/1 features).
            best_threshold = 0.5 * (sorted_values_list[i] + sorted_values_list[i + 1])

    if not np.isfinite(best_gain):
        return None
    return best_gain, best_threshold


def _best_split(
    x: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    min_leaf: int,
    min_decrease: float,
) -> tuple[int, float] | None:
    """Try every candidate feature and return (feature_index, threshold) with the highest Gini gain."""
    if len(y) < 2 * min_leaf:
        return None

    parent_counts = np.bincount(y, minlength=N_CLASSES)
    parent_gini = gini(parent_counts)
    parent_counts_list = parent_counts.tolist()

    best_gain = -np.inf
    best_feature = -1
    best_threshold = 0.0

    for feature_idx in feature_indices:
        result = _best_split_for_feature(
            x[:, feature_idx],
            y,
            parent_counts_list,
            parent_gini,
            min_leaf,
        )
        if result is None:
            continue

        gain, threshold = result
        if gain > best_gain:
            best_gain = gain
            best_feature = int(feature_idx)
            best_threshold = threshold

    if not np.isfinite(best_gain) or best_gain <= min_decrease:
        return None
    return best_feature, best_threshold


class DecisionTree:
    def __init__(self, config: TreeConfig, rng: np.random.Generator | None = None) -> None:
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.random_state)
        self.root_: Node | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DecisionTree":
        y = np.asarray(y, dtype=int)
        self.root_ = self._grow(x, y, depth=0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.fromiter((self._predict_one(row) for row in x), dtype=int, count=len(x))

    def _predict_one(self, row: np.ndarray) -> int:
        node = self.root_
        if node is None:
            return 0
        while not node.is_leaf:
            node = node.left if row[node.feature_index] <= node.threshold else node.right
        return node.prediction

    def _grow(self, x: np.ndarray, y: np.ndarray, depth: int) -> Node:
        counts = np.bincount(y, minlength=N_CLASSES)
        node = Node(majority_from_counts(counts, y.mean()), len(y), counts)
        # Stop if node is pure, reached max_depth, or has too few samples to split.
        pure = counts.max() == len(y)
        if pure or depth >= self.config.max_depth or len(y) < self.config.min_samples_split:
            return node

        # Single tree inspects all features; random forest samples sqrt(p) features without replacement.
        n_features = x.shape[1]
        n_consider = max(1, int(np.sqrt(n_features))) if self.config.max_features == "sqrt" else n_features
        # features = indexes of picked features
        if n_consider < n_features:
            features = self.rng.choice(x.shape[1], size=n_consider, replace=False)
        else:
            features = np.arange(n_features)

        split = _best_split(x, y, features, self.config.min_samples_leaf, self.config.min_impurity_decrease)
        if split is None:
            return node

        feature, threshold = split
        left_mask = x[:, feature] <= threshold
        node.feature_index = feature
        node.threshold = threshold
        node.left = self._grow(x[left_mask], y[left_mask], depth + 1)
        node.right = self._grow(x[~left_mask], y[~left_mask], depth + 1)
        return node

    def depth(self) -> int:
        def walk(node: Node | None) -> int:
            if node is None or node.is_leaf:
                return 0
            return 1 + max(walk(node.left), walk(node.right))

        return walk(self.root_)


@dataclass(frozen=True)
class ForestConfig(TreeConfig):
    max_depth: int = 4
    min_samples_split: int = 8
    min_samples_leaf: int = 4
    n_estimators: int = 40
    max_features: str | None = "sqrt"


@dataclass
class RandomForest:
    config: ForestConfig
    trees_: list[DecisionTree] = field(default_factory=list)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RandomForest":
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.config.random_state)
        self.trees_ = []
        n = len(y)
        for _ in range(self.config.n_estimators):
            tree_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
            # Bootstrap sample: draw n indices with replacement from 0..n-1.
            sample = tree_rng.integers(0, n, size=n)
            tree = DecisionTree(self.config, rng=tree_rng)
            tree.fit(x[sample], y[sample])
            self.trees_.append(tree)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        votes = np.array([tree.predict(x) for tree in self.trees_])
        return majority_vote(votes)


def majority_vote(predictions: np.ndarray) -> np.ndarray:
    """Majority class for each sample across trees; ties go to the label closest to the mean prediction."""
    n_samples = predictions.shape[1]
    result = []
    for i in range(n_samples):
        # All trees' predicted ratings for sample i.
        sample_votes = predictions[:, i]
        counts = np.bincount(sample_votes, minlength=N_CLASSES)
        result.append(majority_from_counts(counts, float(sample_votes.mean())))
    return np.array(result, dtype=int)
