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
    # Gini = 1 - sum(p_c^2); dot(p, p) computes sum of squared probabilities.
    return float(1.0 - np.dot(probabilities, probabilities))


def majority_from_counts(counts: np.ndarray, mean: float) -> int:
    # Indices equal class labels (0..5); break ties by choosing the label closest to `mean`.
    tied = np.flatnonzero(counts == counts.max())
    return int(tied[np.argmin(np.abs(tied - mean))])


def majority_vote(predictions: np.ndarray) -> np.ndarray:
    """Majority class along axis 0; ties go to the label closest to the mean prediction."""
    # predictions: (n_trees, n_samples) -> counts: (n_classes, n_samples)
    counts = np.stack([(predictions == label).sum(axis=0) for label in CLASSES])
    means = predictions.mean(axis=0)
    best = counts.max(axis=0)
    # Broadcast CLASSES (6, 1) against means (n_samples,); eliminate non-winners with -inf.
    scores = np.where(counts == best, -np.abs(CLASSES[:, None] - means), -np.inf)
    return CLASSES[scores.argmax(axis=0)]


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


def _best_split(
    x: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    min_leaf: int,
    min_decrease: float,
) -> tuple[int, float] | None:
    n_samples = len(y)
    if n_samples < 2 * min_leaf:
        return None

    parent_counts = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    parent_gini = gini(parent_counts)
    # Sort each candidate feature column independently and reorder y to match: shape (n_samples, n_features).
    subset = x[:, feature_indices]
    order = np.argsort(subset, axis=0, kind="mergesort")
    sorted_values = np.take_along_axis(subset, order, axis=0)
    sorted_y = y[order]

    # Cumulative class counts along each sorted column -> shape (n_classes, n_samples, n_features).
    left = np.stack([(sorted_y == label).cumsum(axis=0) for label in CLASSES], axis=0)
    n_left = np.arange(1, n_samples, dtype=np.float64)[:, None]
    n_right = n_samples - n_left
    # Slice [:, :-1, :] drops the last row (cannot split after the final sample).
    left_at_cut = left[:, :-1, :]
    right_at_cut = parent_counts[:, None, None] - left_at_cut
    # Vectorized Gini impurity and weighted impurity decrease for all (cut, feature) pairs at once.
    left_gini = 1.0 - np.sum((left_at_cut / n_left) ** 2, axis=0)
    right_gini = 1.0 - np.sum((right_at_cut / n_right) ** 2, axis=0)
    gain = parent_gini - (n_left * left_gini + n_right * right_gini) / n_samples

    # Only allow cuts between distinct feature values that leave at least min_leaf samples on each side.
    valid = sorted_values[:-1] != sorted_values[1:]
    valid[: min_leaf - 1] = False
    valid[n_samples - min_leaf :] = False
    gain = np.where(valid, gain, -np.inf)
    # argmax returns a flat index; unravel_index maps it back to (cut_row, feature_col).
    index = np.unravel_index(int(np.argmax(gain)), gain.shape)
    best_gain = float(gain[index])
    if not np.isfinite(best_gain) or best_gain <= min_decrease:
        return None
    row, column = (int(index[0]), int(index[1]))
    # Midpoint threshold between adjacent sorted values (gives 0.5 for 0/1 binary features).
    threshold = 0.5 * (sorted_values[row, column] + sorted_values[row + 1, column])
    return int(feature_indices[column]), float(threshold)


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
        if left_mask.sum() < self.config.min_samples_leaf or (~left_mask).sum() < self.config.min_samples_leaf:
            return node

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
        votes = np.stack([tree.predict(x) for tree in self.trees_])
        return majority_vote(votes)
