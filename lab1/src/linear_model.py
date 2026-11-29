"""Линейная регрессия со сплайнами, порогами и попарными взаимодействиями."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from .constants import TARGET_NAME, TEST_PATH, TRAIN_PATH
from .evaluation import k_fold, mse
from .preprocessing import erase_invalid_riskscores
from .regression import LinearRegression, Scaler

BASE_CORE = [
    "MonthlyIncome",
    "CreditScore",
    "NetWorth",
    "BankruptcyHistory",
    "TotalDebtToIncomeRatio",
    "InterestRate",
    "DebtToIncomeRatio",
    "PreviousLoanDefaults",
]

THRESHOLDS: dict[str, list[float]] = {
    "CreditScore": [400, 450, 500, 550, 600, 650, 700, 750, 800],
    "MonthlyIncome": [
        1_500, 2_000, 2_500, 3_000, 4_000, 5_000, 6_000, 7_500,
        8_000, 10_000, 12_500, 15_000, 20_000,
    ],
    "NetWorth": [
        5_000, 10_000, 25_000, 50_000, 75_000, 100_000,
        200_000, 250_000, 500_000, 1_000_000,
    ],
    "TotalDebtToIncomeRatio": [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0,
    ],
    "DebtToIncomeRatio": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "InterestRate": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
}

# Равномерные сетки для отдельных признаков, без попарных произведений.
STEP_SIZES = {
    "AnnualIncome": 10_000,
    "LengthOfCreditHistory": 1,
    "CreditCardUtilizationRate": 0.1,
    "NetWorth": 50_000,
}

MONEY_COLUMNS = [
    "AnnualIncome", "LoanAmount", "MonthlyDebtPayments",
    "SavingsAccountBalance", "CheckingAccountBalance", "TotalAssets",
    "TotalLiabilities", "MonthlyIncome", "NetWorth", "MonthlyLoanPayment",
]

RATIO_COLUMNS = [
    ("LoanAmount", "AnnualIncome"),
    ("MonthlyDebtPayments", "MonthlyIncome"),
    ("MonthlyLoanPayment", "MonthlyIncome"),
    ("TotalLiabilities", "TotalAssets"),
    ("NetWorth", "AnnualIncome"),
    ("TotalAssets", "AnnualIncome"),
    ("SavingsAccountBalance", "MonthlyIncome"),
    ("CheckingAccountBalance", "MonthlyIncome"),
]


def clean_train(train: pd.DataFrame) -> pd.DataFrame:
    return erase_invalid_riskscores(train).dropna().drop_duplicates().reset_index(drop=True)


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Только «обычные» признаки: логи, отношения, квадраты."""
    frame = data.drop(columns=["ApplicationDate", TARGET_NAME, "ID"], errors="ignore").copy()

    for column in MONEY_COLUMNS:
        frame[f"log_{column}"] = np.log1p(frame[column].clip(lower=0))

    for numerator, denominator in RATIO_COLUMNS:
        frame[f"{numerator}_over_{denominator}"] = (
            frame[numerator] / (frame[denominator] + 1e-9)
        )

    frame["Interest_noise"] = frame["InterestRate"] / (frame["BaseInterestRate"] + 1e-9)
    frame["score_gap"] = 850 - frame["CreditScore"]
    frame["score_sq"] = frame["CreditScore"] ** 2
    frame["util_sq"] = frame["CreditCardUtilizationRate"] ** 2
    frame["tdti_log"] = np.log1p(frame["TotalDebtToIncomeRatio"])
    frame["dti_log"] = np.log1p(frame["DebtToIncomeRatio"])
    frame["tdti_inv"] = 1.0 / (1.0 + frame["TotalDebtToIncomeRatio"])
    return frame


class SplineInteractionMap(BaseEstimator, TransformerMixin):
    """Сплайны по всем числовым признакам + пороги и произведения core-блоков."""

    def __init__(
        self,
        n_knots: int = 4,
        core: list[str] | None = None,
        thresholds: dict[str, list[float]] | None = None,
    ):
        self.n_knots = n_knots
        self.core = core
        self.thresholds = thresholds

    def fit(self, data: pd.DataFrame, y=None):
        self.numeric_ = [
            column
            for column in data.select_dtypes(include="number").columns
            if column not in (TARGET_NAME, "ID")
        ]
        self.categorical_ = [
            column
            for column in data.select_dtypes(exclude="number").columns
            if column != "ApplicationDate"
        ]
        self.core_ = list(self.core) if self.core is not None else BASE_CORE
        self.thresholds_ = (
            self.thresholds if self.thresholds is not None else THRESHOLDS
        )

        numeric = data[self.numeric_]
        self.lower_ = numeric.quantile(0.005)
        self.upper_ = numeric.quantile(0.995)
        self.spline_ = SplineTransformer(
            n_knots=self.n_knots,
            degree=3,
            include_bias=False,
            extrapolation="constant",
        ).fit(numeric.clip(self.lower_, self.upper_, axis=1))
        self.encoder_ = (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                data[self.categorical_]
            )
            if self.categorical_
            else None
        )
        self.n_splines_ = self.spline_.n_features_out_ // len(self.numeric_)
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        numeric = data[self.numeric_].clip(self.lower_, self.upper_, axis=1)
        splines = self.spline_.transform(numeric)

        blocks = {
            column: splines[
                :, index * self.n_splines_ : (index + 1) * self.n_splines_
            ]
            for index, column in enumerate(self.numeric_)
        }

        parts = [splines]
        core_blocks: dict[str, np.ndarray] = {}
        for column in self.core_:
            if column not in blocks:
                continue
            block = blocks[column]
            if column in self.thresholds_:
                thresholds = np.asarray(self.thresholds_[column])
                indicators = (
                    data[column].to_numpy()[:, None] > thresholds
                ).astype(float)
                block = np.c_[block, indicators]
            core_blocks[column] = block
            parts.append(block)

        for first, second in itertools.combinations(self.core_, 2):
            if first in core_blocks and second in core_blocks:
                product = (
                    core_blocks[first][:, :, None]
                    * core_blocks[second][:, None, :]
                )
                parts.append(product.reshape(len(data), -1))

        if self.encoder_ is not None:
            parts.append(self.encoder_.transform(data[self.categorical_]))

        return np.concatenate(parts, axis=1)


def load_train() -> pd.DataFrame:
    return clean_train(pd.read_csv(TRAIN_PATH))


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH)


def cross_validate(
    train: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    data = clean_train(train)
    target = data[TARGET_NAME].to_numpy()
    folds = k_fold(len(data), n_splits, random_state)

    predictions = np.zeros(len(data))
    fold_mse: list[float] = []
    for train_index, valid_index in folds:
        predictions[valid_index], _ = fit_predict(data.iloc[train_index], data.iloc[valid_index])
        fold_mse.append(
            mse(target[valid_index], predictions[valid_index])
        )

    return {
        "mse": mse(target, predictions),
        "fold_mse": fold_mse,
        "correlation": float(np.corrcoef(target, predictions)[0, 1]),
        "n_rows": int(len(data)),
        "oof": predictions,
        "target": target,
    }


def fit_predict(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, dict]:
    data = clean_train(train)
    target = data[TARGET_NAME].to_numpy()

    feature_map = SplineInteractionMap()
    alpha = 3000
    regressor = LinearRegression(l2=alpha / len(data))
    train_frame = add_features(data)
    test_frame = add_features(test)

    train_matrix = feature_map.fit_transform(train_frame)
    test_matrix = feature_map.transform(test_frame)
    scaler = Scaler(min_scale=0.01).fit(train_matrix)
    train_matrix = scaler.transform(train_matrix)
    test_matrix = scaler.transform(test_matrix)

    # Границы определяются на обучающей части каждого разбиения.
    grids = {
        col: np.arange(step, min(step * 40, train_frame[col].max()), step)
        for col, step in STEP_SIZES.items()
    }

    def indicators(frame):
        return np.column_stack([
            frame[col].to_numpy()[:, None] >= grid for col, grid in grids.items()
        ])

    steps = indicators(train_frame)
    step_scaler = Scaler(min_scale=0.05).fit(steps)
    # Увеличение масштаба в 5 раз ослабляет L2-штраф на эти эффекты в 25 раз.
    train_matrix = np.column_stack((train_matrix, 5 * step_scaler.transform(steps)))
    test_matrix = np.column_stack((test_matrix, 5 * step_scaler.transform(indicators(test_frame))))
    regressor.fit(train_matrix, target)
    predictions = regressor.predict(test_matrix)
    metadata = {
        "alpha": alpha,
        "n_features": int(train_matrix.shape[1]),
        "n_rows": int(len(data)),
    }
    return predictions, metadata


def write_submission(
    test: pd.DataFrame, predictions: np.ndarray, path: str | Path = "submission.csv"
) -> pd.DataFrame:
    submission = pd.DataFrame({"ID": test["ID"].to_numpy(), TARGET_NAME: predictions})
    submission.to_csv(path, index=False)
    return submission


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = load_test()

    validation = cross_validate(train)
    print(f"Cleaned train rows: {validation['n_rows']}")
    print(f"5-fold CV MSE: {validation['mse']:.4f}")
    print(f"Fold MSE: {[round(float(value), 4) for value in validation['fold_mse']]}")
    print(f"Correlation: {validation['correlation']:.4f}")

    predictions, metadata = fit_predict(train, test)
    print(f"\nModel metadata: {metadata}")
    submission = write_submission(test, predictions)
    print(f"Saved submission.csv: {submission.shape}")
    print(submission.head())


if __name__ == "__main__":
    main()
