import numpy as np
from collections import Counter
from math import ceil
from numbers import Integral, Real

from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    r"""
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух соседних (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    values = np.asarray(feature_vector, dtype=float)
    targets = np.asarray(target_vector)
    order = np.argsort(values, kind="stable")
    values = values[order]
    boundaries = np.flatnonzero(values[1:] != values[:-1])
    if not boundaries.size:
        return np.array([]), np.array([]), None, None

    lower, upper = values[boundaries], values[boundaries + 1]
    thresholds = lower / 2 + upper / 2
    # Если середина округлилась до нижней границы, используем верхнюю.
    thresholds = np.where(thresholds > lower, thresholds, upper)
    positive = np.cumsum(targets[order] == 1)
    left_size = boundaries + 1
    right_size = len(values) - left_size
    left_positive = positive[boundaries]
    right_positive = positive[-1] - left_positive

    # Общий знаменатель позволяет сравнивать разбиения без потери
    # точности из-за вычитания близких значений.
    numerator = (
        left_positive * (left_size - left_positive) * right_size
        + right_positive * (right_size - right_positive) * left_size
    )
    ginis = -2.0 * numerator / (left_size * right_size * float(len(values)))
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(kind not in ("real", "categorical") for kind in feature_types):
            raise ValueError("There is unknown feature type")
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_count(value, n_samples, minimum):
        if value is None:
            return minimum
        if isinstance(value, Integral) and value >= minimum:
            return value
        if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
            return max(minimum, ceil(value * n_samples))
        raise ValueError("Invalid minimum sample count")

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]
        self.depth_ = max(self.depth_, depth)
        if (
            np.all(sub_y == sub_y[0])
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(sub_y) < max(self._split_size, 2 * self._leaf_size)
        ):
            return

        best_feature, best_gini = None, -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "categorical":
                categories, inverse, counts = np.unique(
                    column, return_inverse=True, return_counts=True
                )
                positives = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                ranks = np.argsort(positives / counts, kind="stable")
                categories = categories[ranks]
                feature_vector = np.argsort(ranks)[inverse]
            else:
                feature_vector = column.astype(float, copy=False)

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            sorted_values = np.sort(feature_vector)
            left_sizes = np.searchsorted(sorted_values, thresholds)
            valid = np.flatnonzero(
                (left_sizes >= self._leaf_size) & (len(sub_y) - left_sizes >= self._leaf_size)
            )
            if not valid.size:
                continue
            best = valid[np.argmax(ginis[valid])]
            if ginis[best] > best_gini:
                best_feature, best_gini = feature, ginis[best]
                threshold = thresholds[best]
                split = feature_vector < threshold
                if feature_type == "categorical":
                    split_rule = {"categories_split": frozenset(categories[:ceil(threshold)])}
                else:
                    split_rule = {"threshold": threshold}

        if best_feature is None:
            return

        node.update(type="nonterminal", feature_split=best_feature, **split_rule)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                goes_left = float(x[feature]) < node["threshold"]
            else:
                goes_left = x[feature] in node["categories_split"]
            node = node["left_child"] if goes_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if (X.ndim != 2 or X.shape[1] != len(self.feature_types)
                or y.ndim != 1 or len(X) != len(y) or not len(y)):
            raise ValueError("X and y must match the feature types and contain the same nonzero number of rows")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        self._split_size = self._sample_count(self.min_samples_split, len(y), 2)
        self._leaf_size = self._sample_count(self.min_samples_leaf, len(y), 1)
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("DecisionTree supports binary classification")
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self.depth_ = 0
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        encoded = np.array([self._predict_node(x, self._tree) for x in np.asarray(X)], dtype=int)
        return self.classes_[encoded]
