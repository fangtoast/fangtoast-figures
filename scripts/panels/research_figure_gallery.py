"""Reproduce common research-result figures with the contest house style.

All built-in examples use deterministic synthetic data.  Public plotting
functions accept arrays or prediction mappings so that later contest results
can replace the demo data without changing the visual grammar.
"""

# Purpose: Provide reusable research-result figure recipes and verified demos.
# Author: fangtoast
# Copyright (c) 2026 fangtoast. Licensed under MIT.

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy import stats
from scipy.stats import gaussian_kde
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from mathmodel_plot_style import (  # noqa: E402
    add_demo_note,
    clean_axis,
    get_color_scheme,
    save_figure,
)

SEED = 20260922
DEFAULT_FORMATS = ("png", "pdf", "svg")
FIGURE_KEYS = (
    "shap_pdp",
    "model_grid",
    "threshold_grid",
    "segmented_joint",
    "marginal_scatter",
    "timeseries",
    "trend_bars",
    "seasonal_box",
    "isotope",
)


@dataclass(frozen=True)
class RegressionMetrics:
    r2: float
    rmse: float
    mae: float
    slope: float
    intercept: float


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    return RegressionMetrics(
        r2=float(r2_score(y_true, y_pred)),
        rmse=float(mean_squared_error(y_true, y_pred) ** 0.5),
        mae=float(mean_absolute_error(y_true, y_pred)),
        slope=float(slope),
        intercept=float(intercept),
    )


def _stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def _safe_kde(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size < 3 or np.ptp(values) <= np.finfo(float).eps:
        return np.ones(values.size)
    try:
        return gaussian_kde(values)(values)
    except np.linalg.LinAlgError:
        return np.ones(values.size)


def _density_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.vstack([x, y])
    try:
        return gaussian_kde(points)(points)
    except np.linalg.LinAlgError:
        return np.ones_like(x, dtype=float)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _best_threshold(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    candidates = np.quantile(x, np.linspace(0.2, 0.8, 31))
    best = float(np.median(x))
    best_sse = math.inf
    for threshold in np.unique(candidates):
        low = x < threshold
        high = ~low
        if low.sum() < 8 or high.sum() < 8:
            continue
        sse = 0.0
        for mask in (low, high):
            coef = np.polyfit(x[mask], y[mask], 1)
            residual = y[mask] - np.polyval(coef, x[mask])
            sse += float(np.dot(residual, residual))
        if sse < best_sse:
            best_sse = sse
            best = float(threshold)
    return best


def approximate_shap_values(
    model,
    x_eval: np.ndarray,
    baseline: np.ndarray,
    *,
    n_permutations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Approximate interventional Shapley values by feature permutations.

    This dependency-free estimator uses one fixed reference vector.  For formal
    publication work, increase ``n_permutations`` and compare with a
    background-distribution TreeSHAP implementation.
    """

    x_eval = np.asarray(x_eval, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    if x_eval.ndim != 2 or baseline.shape != (x_eval.shape[1],):
        raise ValueError("x_eval必须为二维数组，baseline长度必须等于特征数。")
    values = np.zeros_like(x_eval)
    n_features = x_eval.shape[1]
    for _ in range(n_permutations):
        order = rng.permutation(n_features)
        current = np.broadcast_to(baseline, x_eval.shape).copy()
        previous = model.predict(current)
        for feature in order:
            current[:, feature] = x_eval[:, feature]
            updated = model.predict(current)
            values[:, feature] += updated - previous
            previous = updated
    return values / float(n_permutations)


def _make_rf_demo_data(rng: np.random.Generator, n: int = 460):
    names = np.array(["AA", "BB", "CC", "DD", "EE", "FF", "GG", "HH"])
    x = rng.normal(size=(n, len(names)))
    x[:, 6] = rng.gamma(2.0, 0.7, n) - 1.4
    x[:, 7] = rng.uniform(-1.2, 1.5, n)
    y = (
        21.8
        - 0.52 * np.tanh(1.4 * x[:, 7])
        + 0.34 * np.maximum(x[:, 6] - 0.1, 0.0) ** 2
        - 0.28 * x[:, 4]
        + 0.18 * x[:, 2] * x[:, 3]
        - 0.22 * np.sin(1.7 * x[:, 1])
        + 0.09 * x[:, 0]
        + rng.normal(0.0, 0.14, n)
    )
    return x, y, names


def _pdp_values(model, x_reference: np.ndarray, feature: int, grid: np.ndarray):
    curves = []
    work = np.asarray(x_reference, dtype=float).copy()
    for value in grid:
        work[:, feature] = value
        curves.append(float(np.mean(model.predict(work))))
    return np.asarray(curves)


def _bootstrap_pdp(
    base_model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_reference: np.ndarray,
    features: Sequence[int],
    grids: Mapping[int, np.ndarray],
    *,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    draws = {feature: [] for feature in features}
    n = len(x_train)
    for _ in range(n_bootstrap):
        sample = rng.integers(0, n, n)
        model = clone(base_model)
        model.set_params(n_estimators=max(45, base_model.n_estimators // 2))
        model.fit(x_train[sample], y_train[sample])
        for feature in features:
            draws[feature].append(
                _pdp_values(model, x_reference, feature, grids[feature])
            )
    result = {}
    for feature in features:
        values = np.asarray(draws[feature])
        result[feature] = (
            np.mean(values, axis=0),
            np.quantile(values, 0.025, axis=0),
            np.quantile(values, 0.975, axis=0),
        )
    return result


def plot_rf_shap_pdp(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    """Fit a real random forest and draw SHAP + PDP + histogram + 95% CI."""

    scheme = get_color_scheme(palette)
    x, y, names = _make_rf_demo_data(rng)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.34, random_state=SEED
    )
    model = RandomForestRegressor(
        n_estimators=120 if fast else 220,
        min_samples_leaf=4,
        max_features=0.85,
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    baseline = np.median(x_train, axis=0)
    x_explain = x_test[: min(len(x_test), 150 if fast else 260)]
    shap_values = approximate_shap_values(
        model,
        x_explain,
        baseline,
        n_permutations=8 if fast else 24,
        rng=rng,
    )
    importance = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(importance)
    top_features = list(np.argsort(importance)[-6:][::-1])
    grids = {
        j: np.linspace(*np.quantile(x_train[:, j], [0.02, 0.98]), 42)
        for j in top_features
    }
    pdp = _bootstrap_pdp(
        model,
        x_train,
        y_train,
        x_test,
        top_features,
        grids,
        n_bootstrap=8 if fast else 28,
        rng=rng,
    )

    fig = plt.figure(figsize=(20.0, 13.5))
    outer = fig.add_gridspec(
        3, 3, width_ratios=[1.16, 1.0, 1.0], wspace=0.52, hspace=0.42
    )
    ax_shap = fig.add_subplot(outer[:, 0])
    ax_imp = ax_shap.twiny()
    ypos = np.arange(len(names))
    ax_imp.barh(
        ypos,
        importance[order],
        color=scheme.pastels[0],
        alpha=0.32,
        height=0.66,
        zorder=0,
    )
    ax_imp.set_xlabel("Mean |SHAP| (importance)")
    ax_imp.set_ylim(-0.6, len(names) - 0.4)
    ax_imp.grid(False)
    ax_imp.spines["top"].set_visible(True)
    ax_imp.spines["right"].set_visible(False)

    for row, feature in enumerate(order):
        feature_values = x_explain[:, feature]
        norm = (feature_values - feature_values.min()) / max(
            np.ptp(feature_values), 1e-12
        )
        jitter = rng.normal(0.0, 0.085, len(feature_values))
        ax_shap.scatter(
            shap_values[:, feature],
            row + jitter,
            c=norm,
            cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
                "feature_value", [scheme.negative, "#F0F0F0", scheme.positive]
            ),
            s=13,
            alpha=0.78,
            edgecolors="none",
            rasterized=True,
            zorder=3,
        )
    ax_shap.axvline(0.0, color="#666666", linestyle="--", linewidth=1.1)
    ax_shap.set_yticks(ypos, names[order])
    ax_shap.set_xlabel("SHAP value (impact on model output)")
    ax_shap.set_ylabel("Feature")
    ax_shap.set_ylim(-0.6, len(names) - 0.4)
    clean_axis(ax_shap, grid="x")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "feature_value", [scheme.negative, "#F0F0F0", scheme.positive]
    )
    cbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        ax=ax_shap,
        pad=0.02,
        fraction=0.035,
    )
    cbar.set_label("Feature value (normalized)")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])

    pdp_records = []
    base_prediction = float(model.predict(baseline.reshape(1, -1))[0])
    for panel, feature in enumerate(top_features):
        row, col = divmod(panel, 2)
        sub = GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=outer[row, col + 1],
            height_ratios=[4.6, 0.75],
            hspace=0.08,
        )
        ax = fig.add_subplot(sub[0])
        ax_hist = fig.add_subplot(sub[1], sharex=ax)
        grid = grids[feature]
        mean, low, high = pdp[feature]
        threshold = _best_threshold(grid, mean)
        median = float(np.median(x_train[:, feature]))
        ax.fill_between(
            grid, low, high, color=scheme.neutral, alpha=0.7, label="95% CI"
        )
        ax.plot(grid, mean, color="#202020", linewidth=2.0, label="PDP trend")
        ax.scatter(
            x_explain[:, feature],
            base_prediction + shap_values[:, feature],
            c=shap_values[:, feature],
            cmap=cmap,
            s=12,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )
        ax.axvline(
            median,
            color="#777777",
            linestyle="--",
            linewidth=1.1,
            label=f"Median: {median:.2f}",
        )
        ax.axvline(
            threshold,
            color=scheme.positive,
            linestyle=":",
            linewidth=1.6,
            label=f"Threshold: {threshold:.2f}",
        )
        ax.set_ylabel("")
        ax.legend(loc="best", fontsize=9)
        clean_axis(ax, grid="y")
        plt.setp(ax.get_xticklabels(), visible=False)
        ax_hist.hist(
            x_train[:, feature],
            bins=22,
            color=scheme.pastels[2 % len(scheme.pastels)],
            edgecolor="white",
            linewidth=0.5,
        )
        ax_hist.set_ylabel("")
        ax_hist.text(
            -0.075,
            0.5,
            "Count",
            transform=ax_hist.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8,
        )
        ax_hist.set_xlabel(str(names[feature]))
        clean_axis(ax_hist, grid=None)
        for g, m, lo, hi in zip(grid, mean, low, high, strict=True):
            pdp_records.append(
                {
                    "feature": str(names[feature]),
                    "grid": float(g),
                    "pdp_mean": float(m),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "threshold": threshold,
                }
            )

    fig.text(0.345, 0.51, "Predicted response", rotation=90, ha="center", va="center")
    fig.suptitle(
        "Random Forest + Shapley attribution + PDP + distribution + 95% CI", y=0.995
    )
    add_demo_note(fig)
    saved = save_figure(
        fig,
        output / f"01_RF_SHAP_PDP_{palette}",
        formats=formats,
        dpi=300,
    )
    np.savez_compressed(
        output / f"01_RF_SHAP_PDP_{palette}_data.npz",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        x_explain=x_explain,
        shap_values=shap_values,
        feature_names=names,
    )
    pd.DataFrame(pdp_records).to_csv(
        output / f"01_RF_SHAP_PDP_{palette}_pdp.csv", index=False, encoding="utf-8-sig"
    )
    metadata = {
        "model": "RandomForestRegressor",
        "metrics": asdict(_metrics(y_test, model.predict(x_test))),
        "shap_estimator": "permutation Shapley with fixed median baseline",
        "bootstrap_replicates": 8 if fast else 28,
        "top_features": [str(names[j]) for j in top_features],
    }
    return saved, metadata


def _benchmark_models(seed: int) -> dict[str, object]:
    models: dict[str, object] = {
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=seed
        ),
        "GBDT": GradientBoostingRegressor(
            n_estimators=120, max_depth=2, random_state=seed
        ),
        "KNN": make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=9, weights="distance")
        ),
        "AdaBoost": AdaBoostRegressor(
            n_estimators=100, learning_rate=0.045, random_state=seed
        ),
        "SVR": make_pipeline(StandardScaler(), SVR(C=8.0, epsilon=0.08, gamma="scale")),
        "ElasticNet": make_pipeline(
            StandardScaler(), ElasticNet(alpha=0.025, l1_ratio=0.35, max_iter=8000)
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.012, max_iter=8000)),
        "MLR": make_pipeline(StandardScaler(), LinearRegression()),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(48, 24),
                alpha=0.002,
                max_iter=1200,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }
    try:
        from catboost import CatBoostRegressor

        models["CatBoost"] = CatBoostRegressor(
            iterations=160,
            depth=5,
            learning_rate=0.045,
            loss_function="RMSE",
            verbose=False,
            allow_writing_files=False,
            random_seed=seed,
        )
    except ImportError as error:
        raise RuntimeError("生成14模型实测图需要catboost。") from error
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=seed,
        )
    except ImportError as error:
        raise RuntimeError("生成14模型实测图需要xgboost。") from error
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=160,
            num_leaves=24,
            learning_rate=0.045,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            verbosity=-1,
        )
    except ImportError as error:
        raise RuntimeError("生成14模型实测图需要lightgbm。") from error
    desired = [
        "ExtraTrees",
        "RandomForest",
        "CatBoost",
        "XGBoost",
        "GBDT",
        "LightGBM",
        "KNN",
        "AdaBoost",
        "SVR",
        "ElasticNet",
        "Ridge",
        "Lasso",
        "MLR",
        "MLP",
    ]
    return {name: models[name] for name in desired}


def _make_benchmark_data(rng: np.random.Generator, n: int = 620):
    x = rng.normal(size=(n, 10))
    y = (
        25.0
        + 1.15 * x[:, 0]
        - 0.8 * x[:, 1]
        + 0.7 * np.sin(1.5 * x[:, 2])
        + 0.65 * x[:, 3] * x[:, 4]
        + 0.35 * x[:, 5] ** 2
        - 0.25 * np.maximum(x[:, 6], 0) ** 2
        + rng.normal(0, 0.45, n)
    )
    return x, y


def plot_prediction_joint_grid(
    y_true: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    output_stem: Path,
    *,
    palette: str,
    formats: Sequence[str],
) -> tuple[list[Path], pd.DataFrame]:
    """Plot measured-vs-predicted density panels for any model mapping."""

    scheme = get_color_scheme(palette)
    names = list(predictions)
    ncols = 3
    nrows = math.ceil(len(names) / ncols)
    fig = plt.figure(figsize=(15.8, 4.45 * nrows))
    outer = fig.add_gridspec(nrows, ncols, wspace=0.28, hspace=0.34)
    metric_rows = []
    limits = [
        float(min(y_true.min(), *(np.min(v) for v in predictions.values()))),
        float(max(y_true.max(), *(np.max(v) for v in predictions.values()))),
    ]
    margin = 0.035 * (limits[1] - limits[0])
    limits = [limits[0] - margin, limits[1] + margin]
    for index, name in enumerate(names):
        row, col = divmod(index, ncols)
        sub = GridSpecFromSubplotSpec(
            2,
            2,
            subplot_spec=outer[row, col],
            width_ratios=[5.0, 0.9],
            height_ratios=[0.9, 5.0],
            wspace=0.06,
            hspace=0.06,
        )
        ax_top = fig.add_subplot(sub[0, 0])
        ax = fig.add_subplot(sub[1, 0])
        ax_right = fig.add_subplot(sub[1, 1], sharey=ax)
        y_pred = np.asarray(predictions[name], dtype=float)
        density = _density_xy(y_true, y_pred)
        order = np.argsort(density)
        color = scheme.colors[index % len(scheme.colors)]
        pastel = scheme.pastels[index % len(scheme.pastels)]
        scatter_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            f"density_{index}", ["#ECECEC", pastel, color]
        )
        ax.scatter(
            y_true[order],
            y_pred[order],
            c=density[order],
            cmap=scatter_cmap,
            s=20,
            alpha=0.83,
            edgecolors="none",
            rasterized=True,
        )
        ax.plot(limits, limits, color="#111111", linewidth=1.5, label="1:1")
        coef = np.polyfit(y_true, y_pred, 1)
        ax.plot(
            limits,
            np.polyval(coef, limits),
            color=scheme.positive,
            linestyle="--",
            linewidth=1.6,
            label="fit",
        )
        metric = _metrics(y_true, y_pred)
        metric_rows.append({"model": name, **asdict(metric)})
        ax.text(
            0.97,
            0.05,
            f"$R^2$={metric.r2:.3f}\nRMSE={metric.rmse:.3f}\nMAE={metric.mae:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.5,
        )
        ax.set(
            xlim=limits, ylim=limits, xlabel="Measured value", ylabel="Predicted value"
        )
        ax.set_title(name, pad=5)
        clean_axis(ax, grid="both")
        bins = np.linspace(limits[0], limits[1], 23)
        ax_top.hist(
            y_true,
            bins=bins,
            density=True,
            color=pastel,
            edgecolor="white",
            linewidth=0.45,
        )
        kde_x = np.linspace(limits[0], limits[1], 180)
        ax_top.plot(kde_x, gaussian_kde(y_true)(kde_x), color=color, linewidth=1.5)
        ax_top.set_xlim(limits)
        ax_top.axis("off")
        ax_right.hist(
            y_pred,
            bins=bins,
            density=True,
            orientation="horizontal",
            color=scheme.pastels[1 % len(scheme.pastels)],
            edgecolor="white",
            linewidth=0.45,
        )
        ax_right.plot(
            gaussian_kde(y_pred)(kde_x), kde_x, color=scheme.positive, linewidth=1.5
        )
        ax_right.set_ylim(limits)
        ax_right.axis("off")
    for index in range(len(names), nrows * ncols):
        ax_empty = fig.add_subplot(outer[index // ncols, index % ncols])
        ax_empty.axis("off")
    fig.suptitle(
        "Fourteen-model regression validation: density scatter and marginal distributions",
        y=0.997,
    )
    add_demo_note(fig)
    saved = save_figure(fig, output_stem, formats=formats, dpi=300)
    return saved, pd.DataFrame(metric_rows)


def plot_model_grid(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    x, y = _make_benchmark_data(rng, n=430 if fast else 620)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.28, random_state=SEED
    )
    predictions = {}
    for name, model in _benchmark_models(SEED).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_train, y_train)
        predictions[name] = np.asarray(model.predict(x_test), dtype=float)
    saved, metrics = plot_prediction_joint_grid(
        y_test,
        predictions,
        output / f"02_14模型实测预测密度图_{palette}",
        palette=palette,
        formats=formats,
    )
    prediction_frame = pd.DataFrame({"measured": y_test, **predictions})
    prediction_frame.to_csv(
        output / f"02_14模型预测值_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    metrics.to_csv(
        output / f"02_14模型指标_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {
        "models": list(predictions),
        "best_r2_model": str(metrics.loc[metrics.r2.idxmax(), "model"]),
    }


def _poly_smooth_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    *,
    rng: np.random.Generator,
    n_bootstrap: int,
    degree: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    degree = min(degree, max(1, len(x) - 1))
    mean = np.polyval(np.polyfit(x, y, degree), grid)
    draws = []
    for _ in range(n_bootstrap):
        sample = rng.integers(0, len(x), len(x))
        draws.append(np.polyval(np.polyfit(x[sample], y[sample], degree), grid))
    draws = np.asarray(draws)
    return mean, np.quantile(draws, 0.025, axis=0), np.quantile(draws, 0.975, axis=0)


def _piecewise_lines(x: np.ndarray, y: np.ndarray, threshold: float):
    results = []
    for mask in (x < threshold, x >= threshold):
        fit = stats.linregress(x[mask], y[mask])
        grid = np.linspace(x[mask].min(), x[mask].max(), 60)
        results.append((grid, fit.intercept + fit.slope * grid, fit))
    return results


def _make_threshold_data(rng: np.random.Generator, n: int = 320):
    names = ["AA", "BB", "CC", "DD", "EE", "FF", "GG", "HH"]
    thresholds = [0.8, 0.1, -0.1, -0.1, -0.8, 0.0, 0.6, -0.5]
    ranges = [
        (-0.8, 2.1),
        (-1.3, 1.0),
        (-1.5, 1.0),
        (-0.8, 0.75),
        (-1.1, 3.0),
        (-1.5, 1.0),
        (-9.0, 2.2),
        (-0.9, 1.2),
    ]
    datasets = []
    for index, (name, threshold, bounds) in enumerate(
        zip(names, thresholds, ranges, strict=True)
    ):
        x = rng.uniform(*bounds, n)
        if index % 4 == 0:
            signal = (
                22.0
                + 0.34 * np.tanh(1.2 * (x - threshold))
                - 0.12 * (x - threshold) ** 2
            )
        elif index % 4 == 1:
            signal = 22.1 - 0.28 * x + 0.18 * (x - threshold) ** 2
        elif index % 4 == 2:
            signal = 21.6 + 0.12 * x + 0.13 * np.maximum(x - threshold, 0)
        else:
            signal = 21.8 + 0.22 * np.sin(2.2 * x) - 0.16 * np.maximum(x - threshold, 0)
        y = signal + rng.normal(0, 0.42, n)
        datasets.append((name, x, y, threshold))
    return datasets


def plot_threshold_grid(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    scheme = get_color_scheme(palette)
    datasets = _make_threshold_data(rng)
    fig, axes = plt.subplots(4, 2, figsize=(14.5, 18.0))
    records = []
    for index, (ax, (name, x, y, reference_threshold)) in enumerate(
        zip(axes.flat, datasets, strict=True)
    ):
        threshold = _best_threshold(x, y)
        grid = np.linspace(x.min(), x.max(), 220)
        mean, low, high = _poly_smooth_with_ci(
            x, y, grid, rng=rng, n_bootstrap=25 if fast else 100
        )
        ax.scatter(
            x,
            y,
            s=18,
            color=scheme.pastels[1],
            alpha=0.7,
            edgecolors="none",
            rasterized=True,
        )
        ax.fill_between(grid, low, high, color=scheme.neutral, alpha=0.55)
        ax.plot(grid, mean, color="#111111", linewidth=2.0, label="global smooth")
        segments = _piecewise_lines(x, y, threshold)
        for seg_index, (seg_x, seg_y, fit) in enumerate(segments):
            ax.plot(
                seg_x,
                seg_y,
                color=scheme.negative,
                linestyle="--",
                linewidth=2.0,
                label="piecewise fit" if seg_index == 0 else None,
            )
        ax.axvline(threshold, color=scheme.positive, linestyle=":", linewidth=1.8)
        total_r2 = r2_score(y, np.interp(x, grid, mean))
        left_fit, right_fit = segments[0][2], segments[1][2]
        ax.text(
            0.08,
            0.89,
            f"Total $R^2$ = {total_r2:.2f}",
            transform=ax.transAxes,
            fontsize=15,
        )
        ax.text(
            0.04,
            0.66,
            f"Low: $R^2$={left_fit.rvalue**2:.2f}{_stars(left_fit.pvalue)}",
            color=scheme.negative,
            transform=ax.transAxes,
        )
        ax.text(
            0.55,
            0.66,
            f"High: $R^2$={right_fit.rvalue**2:.2f}{_stars(right_fit.pvalue)}",
            color=scheme.negative,
            transform=ax.transAxes,
        )
        ax.text(
            0.04,
            0.08,
            f"Threshold = {threshold:.2f}",
            color=scheme.positive,
            transform=ax.transAxes,
            fontsize=14,
        )
        ax.set(xlabel=name, ylabel="Response")
        clean_axis(ax, grid="both")
        if index == 0:
            ax.legend(loc="lower right", fontsize=9)
        records.append(
            {
                "feature": name,
                "estimated_threshold": threshold,
                "reference_demo_threshold": reference_threshold,
                "total_r2": total_r2,
                "low_slope": left_fit.slope,
                "low_p": left_fit.pvalue,
                "high_slope": right_fit.slope,
                "high_p": right_fit.pvalue,
            }
        )
    fig.suptitle(
        "Smooth nonlinear trend + automatic segmented regression + 95% CI", y=0.995
    )
    fig.tight_layout(rect=(0, 0.018, 1, 0.985))
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"03_阈值效应与分段回归_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"03_阈值回归统计_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"panels": len(records)}


def _bootstrap_slopes(
    x: np.ndarray, y: np.ndarray, threshold: float, rng: np.random.Generator, n: int
):
    result = [[], []]
    masks = [x < threshold, x >= threshold]
    for group, mask in enumerate(masks):
        xg, yg = x[mask], y[mask]
        fallback = stats.linregress(xg, yg).slope
        for _ in range(n):
            slope = fallback
            for _attempt in range(10):
                idx = rng.integers(0, len(xg), len(xg))
                if np.ptp(xg[idx]) > np.finfo(float).eps:
                    slope = stats.linregress(xg[idx], yg[idx]).slope
                    break
            result[group].append(slope)
    return [np.asarray(values) for values in result]


def _make_joint_threshold_data(rng: np.random.Generator, n: int = 210):
    specs = [
        (-1.8, 1.4, -0.7, 0.25),
        (-0.9, 1.1, 0.25, 0.6),
        (-2.1, 0.7, 0.05, 0.75),
        (-0.8, 0.9, 0.35, -1.1),
    ]
    datasets = []
    for index, (lo, hi, threshold, slope_after) in enumerate(specs, 1):
        x = rng.uniform(lo, hi, n)
        before = [1.25, -0.12, 0.22, 0.55][index - 1]
        y = (
            18.0
            + before * np.minimum(x - threshold, 0)
            + slope_after * np.maximum(x - threshold, 0)
            + rng.normal(0, 0.48, n)
        )
        datasets.append((f"IV{index}", x, y, threshold))
    return datasets


def plot_segmented_joint(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    scheme = get_color_scheme(palette)
    fig = plt.figure(figsize=(17.0, 11.8))
    outer = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.24)
    records = []
    for panel, (name, x, y, threshold) in enumerate(_make_joint_threshold_data(rng)):
        sub = GridSpecFromSubplotSpec(
            2,
            2,
            subplot_spec=outer[panel // 2, panel % 2],
            width_ratios=[5.0, 1.35],
            height_ratios=[1.15, 5.0],
            wspace=0.06,
            hspace=0.06,
        )
        ax_top = fig.add_subplot(sub[0, 0])
        ax = fig.add_subplot(sub[1, 0])
        ax_right = fig.add_subplot(sub[1, 1], sharey=ax)
        masks = [x < threshold, x >= threshold]
        for group, mask in enumerate(masks):
            color = scheme.colors[group]
            label = "Before threshold" if group == 0 else "After threshold"
            ax.scatter(
                x[mask],
                y[mask],
                s=31,
                color=color,
                alpha=0.62,
                edgecolor="#333333",
                linewidth=0.45,
                label=label,
                rasterized=True,
            )
            fit = stats.linregress(x[mask], y[mask])
            line_x = np.linspace(x[mask].min(), x[mask].max(), 80)
            ax.plot(
                line_x,
                fit.intercept + fit.slope * line_x,
                color="#202020",
                linewidth=1.7,
            )
            anchor_x = float(np.median(line_x))
            anchor_y = float(fit.intercept + fit.slope * anchor_x)
            ax.annotate(
                f"Slope={fit.slope:.2f}",
                xy=(anchor_x, anchor_y),
                xytext=(0, 9 if group else -13),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8,
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.72,
                },
            )
            records.append(
                {
                    "panel": name,
                    "group": label,
                    "slope": fit.slope,
                    "p_value": fit.pvalue,
                    "r2": fit.rvalue**2,
                }
            )
        ax.axvline(threshold, color="#222222", linestyle="--", linewidth=1.35)
        ax.text(
            threshold,
            ax.get_ylim()[1],
            f"Threshold={threshold:.2f}",
            ha="left",
            va="top",
            fontsize=9,
        )
        ax.set(xlabel=name, ylabel="Response")
        clean_axis(ax, grid="both")
        ax_top.hist(
            x, bins=18, density=True, color=scheme.neutral, edgecolor="white", alpha=0.8
        )
        xx = np.linspace(x.min(), x.max(), 180)
        ax_top.plot(
            xx, gaussian_kde(x)(xx), color="#666666", linestyle="--", linewidth=1.5
        )
        ax_top.axis("off")
        ax_right.hist(
            y,
            bins=18,
            density=True,
            orientation="horizontal",
            color=scheme.neutral,
            edgecolor="white",
            alpha=0.8,
        )
        yy = np.linspace(y.min(), y.max(), 180)
        ax_right.plot(
            gaussian_kde(y)(yy), yy, color="#666666", linestyle="--", linewidth=1.5
        )
        ax_right.axis("off")
        inset = ax.inset_axes([0.055, 0.055, 0.27, 0.26])
        inset.set_facecolor("white")
        inset.patch.set_alpha(0.94)
        inset.set_zorder(10)
        slopes = _bootstrap_slopes(x, y, threshold, rng, 80 if fast else 320)
        parts = inset.violinplot(slopes, positions=[1, 2], showmeans=True, widths=0.75)
        for body in parts["bodies"]:
            body.set_facecolor(scheme.pastels[0])
            body.set_edgecolor("none")
            body.set_alpha(0.82)
        inset.set_xticks([1, 2], ["Before", "After"], fontsize=7)
        inset.tick_params(axis="y", labelsize=7)
        inset.set_title("Bootstrap slopes", fontsize=8)
        inset.grid(axis="y", linestyle="--", alpha=0.35)
        if panel == 0:
            ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Segmented regression + marginal density + slope bootstrap", y=0.995)
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"04_分段回归边缘密度与小提琴_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"04_分段斜率统计_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"panels": 4}


def plot_marginal_scatter(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    del fast
    scheme = get_color_scheme(palette)
    fig = plt.figure(figsize=(15.0, 15.0))
    outer = fig.add_gridspec(3, 3, wspace=0.22, hspace=0.25)
    records = []
    slopes = [0.26, 0.10, 0.33, 0.58, -0.26, 0.31, -0.29, -0.27, 0.09]
    for panel, slope in enumerate(slopes):
        sub = GridSpecFromSubplotSpec(
            2,
            2,
            subplot_spec=outer[panel // 3, panel % 3],
            width_ratios=[5.0, 1.15],
            height_ratios=[1.15, 5.0],
            wspace=0.04,
            hspace=0.04,
        )
        ax_top = fig.add_subplot(sub[0, 0])
        ax = fig.add_subplot(sub[1, 0])
        ax_right = fig.add_subplot(sub[1, 1], sharey=ax)
        x = rng.normal(0.1 * (panel % 3), 0.65 + 0.08 * (panel % 2), 240)
        if panel == 8:
            x = rng.gamma(1.3, 0.75, 240) - 1.0
        y = 18.1 + slope * x + rng.normal(0, 0.38, len(x))
        outlier = rng.choice(len(x), 24, replace=False)
        y[outlier] -= rng.uniform(0.8, 2.1, len(outlier))
        fit = stats.linregress(x, y)
        grid = np.linspace(x.min(), x.max(), 160)
        mean, low, high = _poly_smooth_with_ci(
            x, y, grid, rng=rng, n_bootstrap=45, degree=1
        )
        ax.fill_between(grid, low, high, color=scheme.pastels[0], alpha=0.55)
        ax.scatter(
            x,
            y,
            s=22,
            color=scheme.colors[0],
            alpha=0.56,
            edgecolor="#333333",
            linewidth=0.35,
            rasterized=True,
        )
        ax.plot(grid, mean, color=scheme.colors[0], linestyle="--", linewidth=1.7)
        ax.text(
            0.06,
            0.08,
            f"y={fit.slope:.3f}x+{fit.intercept:.3f}\n$R^2$={fit.rvalue**2:.3f}",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set(xlabel=f"IV{panel + 1}", ylabel="DV")
        clean_axis(ax, grid="both")
        ax_top.hist(
            x, bins=20, density=True, color=scheme.pastels[1], edgecolor="white"
        )
        gx = np.linspace(x.min(), x.max(), 150)
        ax_top.plot(
            gx,
            gaussian_kde(x)(gx),
            color=scheme.colors[1],
            linestyle="--",
            linewidth=1.4,
        )
        ax_top.axis("off")
        ax_right.hist(
            y,
            bins=20,
            density=True,
            orientation="horizontal",
            color=scheme.pastels[1],
            edgecolor="white",
        )
        gy = np.linspace(y.min(), y.max(), 150)
        ax_right.plot(
            gaussian_kde(y)(gy),
            gy,
            color=scheme.colors[1],
            linestyle="--",
            linewidth=1.4,
        )
        ax_right.axis("off")
        records.append(
            {
                "feature": f"IV{panel + 1}",
                "slope": fit.slope,
                "intercept": fit.intercept,
                "r2": fit.rvalue**2,
                "p_value": fit.pvalue,
            }
        )
    fig.suptitle("Nine-variable scatter regression with marginal histograms", y=0.995)
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"05_九变量散点回归与边缘直方_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"05_九变量回归统计_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"panels": 9}


def plot_timeseries(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    del fast
    scheme = get_color_scheme(palette)
    years = np.arange(1985, 2020)
    labels = ["dHD", "nHD", "dnHD", "HW"]
    base_slopes = np.array([0.24, 0.20, 0.12, 0.015])
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 11.5), sharex=True, sharey=True)
    records = []
    for panel, ax in enumerate(axes.flat):
        panel_scale = 0.72 + 0.09 * (panel % 4)
        for series, label in enumerate(labels):
            slope = base_slopes[series] * panel_scale * (0.9 + 0.2 * rng.random())
            intercept = [6.0, 5.0, 2.2, 1.0][series] + rng.uniform(-0.5, 0.5)
            noise = [2.3, 1.9, 1.25, 0.22][series]
            values = np.maximum(
                0,
                intercept
                + slope * (years - years[0])
                + rng.normal(0, noise, len(years)),
            )
            color = scheme.colors[series % len(scheme.colors)]
            ax.plot(
                years,
                values,
                marker="o",
                markersize=3.4,
                linewidth=1.6,
                color=color,
                alpha=0.88,
                label=label,
            )
            fit = stats.linregress(years, values)
            ax.plot(
                years,
                fit.intercept + fit.slope * years,
                color=color,
                linestyle="--",
                linewidth=1.25,
                alpha=0.8,
            )
            records.append(
                {
                    "region": panel + 1,
                    "series": label,
                    "slope": fit.slope,
                    "p_value": fit.pvalue,
                }
            )
        summary = records[-4:]
        ax.text(
            0.5,
            0.97,
            "   ".join(
                f"{r['series']}={r['slope']:.3f}{_stars(r['p_value'])}"
                for r in summary[:2]
            ),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
        )
        ax.text(
            0.5,
            0.88,
            "   ".join(
                f"{r['series']}={r['slope']:.3f}{_stars(r['p_value'])}"
                for r in summary[2:]
            ),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
        )
        ax.text(
            0.02,
            0.96,
            f"({chr(97 + panel)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
        )
        clean_axis(ax, grid="both")
        if panel == 0:
            ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0.12, 1.05), fontsize=8)
    fig.supxlabel("Year")
    fig.supylabel("Frequency / events")
    fig.suptitle("Annual frequency trends across nine regions", y=0.995)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.975))
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"06_九区域多序列时间趋势_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"06_时间趋势统计_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"panels": 9, "years": [int(years[0]), int(years[-1])]}


def plot_trend_bars(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    del fast
    scheme = get_color_scheme(palette)
    regions = ["NASR", "NEC", "LP", "HHHP", "MLYP", "SC", "SCBR", "YGP", "QTP"]
    labels = ["dHD", "nHD", "dnHD", "HW"]
    duration = rng.normal(
        [0.0014, 0.0027, 0.0055, 0.0004],
        [0.0009, 0.0010, 0.0016, 0.0005],
        (len(regions), 4),
    )
    severity = rng.normal(
        [0.0010, 0.0019, 0.0041, 0.012],
        [0.0010, 0.0014, 0.0022, 0.009],
        (len(regions), 4),
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.1))
    width = 0.19
    x = np.arange(len(regions))
    records = []
    for panel, (ax, values, ylabel) in enumerate(
        zip(
            axes,
            [duration, severity],
            [
                "Slope of duration / days event$^{-1}$ yr$^{-1}$",
                "Slope of severity / event$^{-1}$ yr$^{-1}$",
            ],
            strict=True,
        )
    ):
        for series, label in enumerate(labels):
            bars = ax.bar(
                x + (series - 1.5) * width,
                values[:, series],
                width,
                label=label,
                color=scheme.colors[series],
                edgecolor="#333333",
                linewidth=0.65,
            )
        ax.axhline(0, color="#222222", linewidth=1.1)
        ax.set_xticks(x, regions, rotation=20)
        ax.set_ylabel(ylabel)
        ax.text(
            0.02,
            0.96,
            f"({chr(97 + panel)})",
            transform=ax.transAxes,
            va="top",
            fontsize=13,
        )
        clean_axis(ax, grid="y")
        if panel == 0:
            ax.legend(ncol=2, fontsize=9)
        for region_index, region in enumerate(regions):
            for series, label in enumerate(labels):
                records.append(
                    {
                        "panel": "duration" if panel == 0 else "severity",
                        "region": region,
                        "event": label,
                        "slope": float(values[region_index, series]),
                    }
                )
    fig.suptitle("Regional trend slopes", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"07_区域趋势斜率分组柱图_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"07_区域趋势斜率_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"regions": len(regions), "series": len(labels)}


def plot_seasonal_box(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    del fast
    scheme = get_color_scheme(palette)
    seasons = ["Spring", "Summer", "Autumn", "Growing"]
    regions = ["NASR", "NEC", "LP", "HHHP", "MLYP", "SC", "SCBR", "YGP"]
    fig, ax = plt.subplots(figsize=(15.5, 6.6))
    records = []
    positions = []
    data = []
    colors = []
    width = 0.075
    for season_index, season in enumerate(seasons):
        center = season_index + 1
        for region_index, region in enumerate(regions):
            shape = 1.4 + 0.3 * (region_index % 3)
            scale = 2.0 + 0.8 * (season_index % 2) + 0.35 * region_index
            values = np.clip(rng.gamma(shape, scale, 55), 0, 60)
            pos = center + (region_index - 3.5) * width
            positions.append(pos)
            data.append(values)
            colors.append(scheme.colors[region_index % len(scheme.colors)])
            records.extend(
                {"season": season, "region": region, "loss": float(value)}
                for value in values
            )
    boxes = ax.boxplot(
        data,
        positions=positions,
        widths=width * 0.82,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "o",
            "markerfacecolor": "#FFFFFF",
            "markeredgecolor": "#333333",
            "markersize": 3.5,
        },
        flierprops={"marker": "+", "markersize": 3.0, "alpha": 0.35},
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.38)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.1)
    for component in ("whiskers", "caps", "medians"):
        for line in boxes[component]:
            line.set_color("#555555")
            line.set_linewidth(0.85)
    ax.set_xticks(np.arange(1, len(seasons) + 1), seasons)
    ax.set(xlabel="Season", ylabel="Loss / g C m$^{-2}$ per month", ylim=(0, 60))
    handles = [
        patches.Patch(
            facecolor=scheme.colors[i],
            alpha=0.38,
            edgecolor=scheme.colors[i],
            label=region,
        )
        for i, region in enumerate(regions)
    ]
    ax.legend(handles=handles, ncol=4, loc="upper center", fontsize=9)
    clean_axis(ax, grid="y")
    fig.suptitle("Seasonal grouped boxplots across regions", y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"08_季节区域分组箱线图_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"08_季节区域箱线数据_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"seasons": seasons, "regions": regions}


def _draw_process_boxes(ax: plt.Axes) -> None:
    box_specs = [
        (-9, 25, 18, 45, "AD", "--"),
        (-3.8, 15, 13, 9, "CF(NO$_3^-$)", "--"),
        (-9, -9, 10, 20, "CF(NH$_4^+$)", "--"),
        (0, -9, 8.5, 20, "SN", "-"),
        (8.5, -9, 11.5, 20, "SW", "-"),
    ]
    for x0, y0, width, height, label, linestyle in box_specs:
        rect = patches.Rectangle(
            (x0, y0),
            width,
            height,
            fill=False,
            linestyle=linestyle,
            linewidth=1.2,
            edgecolor="#333333",
        )
        ax.add_patch(rect)
        ax.text(
            x0 + width / 2,
            y0 + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=10,
        )
    ax.annotate(
        "denitrification\n1.3:1",
        xy=(20, 13),
        xytext=(11.5, 16),
        arrowprops={"arrowstyle": "->", "color": "#B64342", "linestyle": "--"},
        color="#B64342",
        fontsize=8,
    )
    ax.annotate(
        "2.1:1",
        xy=(20, 8),
        xytext=(16.5, 5.5),
        arrowprops={"arrowstyle": "->", "color": "#B64342", "linestyle": "--"},
        color="#B64342",
        fontsize=8,
    )


def plot_isotope(
    output: Path,
    *,
    palette: str,
    formats: Sequence[str],
    rng: np.random.Generator,
    fast: bool,
) -> tuple[list[Path], dict[str, object]]:
    del fast
    scheme = get_color_scheme(palette)
    fig, axes = plt.subplots(4, 2, figsize=(14.8, 18.5))
    months = ["March", "May", "July", "September"]
    markers = ["o", "D", "^", "s"]
    sites = ["Pingqiao", "Xiasong", "Zhongtian"]
    records = []
    for panel, ax in enumerate(axes[:2].flat):
        n = 42
        x = rng.normal(4.0 + 0.6 * panel, 3.3, n)
        y = 8.0 - 0.35 * x + rng.normal(0, 2.4, n)
        site_idx = rng.integers(0, 3, n)
        for site in range(3):
            mask = site_idx == site
            ax.scatter(
                x[mask],
                y[mask],
                s=35,
                marker="o",
                color=scheme.colors[site],
                alpha=0.72,
                edgecolor="#333333",
                linewidth=0.45,
                label=sites[site] if panel == 0 else None,
            )
        _draw_process_boxes(ax)
        ax.axhspan(-10, 12, color="#E8E8E8", alpha=0.7, zorder=-1)
        ax.set(
            xlim=(-10, 21),
            ylim=(-12, 82),
            xlabel=r"$\delta^{15}$N (‰)",
            ylabel=r"$\delta^{18}$O (‰)",
        )
        ax.set_title(months[panel], loc="left")
        clean_axis(ax, grid="both")
        if panel == 0:
            ax.legend(fontsize=8, loc="upper right")
        records.extend(
            {
                "panel": months[panel],
                "x": float(xv),
                "y": float(yv),
                "site": sites[int(si)],
            }
            for xv, yv, si in zip(x, y, site_idx, strict=True)
        )
    for panel, ax in enumerate(axes[2:].flat):
        n = 82
        site_idx = rng.integers(0, 3, n)
        month_idx = rng.integers(0, 4, n)
        if panel == 0:
            x = rng.gamma(1.6, 1.25, n)
            y = 3.2 + 0.35 * x + rng.normal(0, 2.1, n)
            xlabel, ylabel = "1 / NO$_3^-$", r"$\delta^{15}$N-NO$_3^-$ (‰)"
        elif panel == 1:
            x = rng.normal(-0.6, 1.15, n)
            y = 4.8 - 1.25 * x + rng.normal(0, 2.0, n)
            xlabel, ylabel = "lnNO$_3^-$", r"$\delta^{15}$N-NO$_3^-$ (‰)"
        elif panel == 2:
            x = rng.gamma(2.2, 2.2, n)
            y = np.maximum(0, 5.4 * np.exp(-0.22 * x) + rng.normal(0, 0.9, n))
            xlabel, ylabel = "Cl$^-$", "[NO$_3^-$ / Cl$^-$]"
        else:
            x = rng.gamma(1.8, 31.0, n)
            y = np.maximum(0, 6.0 * np.exp(-0.025 * x) + rng.normal(0, 0.75, n))
            xlabel, ylabel = "[SO$_4^{2-}$]", "[NO$_3^-$ / Cl$^-$]"
        for site in range(3):
            for month in range(4):
                mask = (site_idx == site) & (month_idx == month)
                if not np.any(mask):
                    continue
                ax.scatter(
                    x[mask],
                    y[mask],
                    s=44,
                    marker=markers[month],
                    color=scheme.colors[site],
                    alpha=0.7,
                    edgecolor="#333333",
                    linewidth=0.45,
                )
        fit = stats.linregress(x, y)
        grid = np.linspace(x.min(), x.max(), 120)
        ax.plot(
            grid,
            fit.intercept + fit.slope * grid,
            color=scheme.colors[panel % len(scheme.colors)],
            linestyle="--",
            linewidth=1.5,
        )
        ax.text(
            0.05,
            0.9,
            f"$R^2$={fit.rvalue**2:.2f}, {_stars(fit.pvalue)}",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.set(xlabel=xlabel, ylabel=ylabel)
        clean_axis(ax, grid="both")
        records.extend(
            {
                "panel": f"relationship_{panel + 1}",
                "x": float(xv),
                "y": float(yv),
                "site": sites[int(si)],
                "month": months[int(mi)],
            }
            for xv, yv, si, mi in zip(x, y, site_idx, month_idx, strict=True)
        )
    fig.suptitle("Isotope process zones and multi-source relationship panels", y=0.997)
    fig.tight_layout(rect=(0, 0.02, 1, 0.985))
    add_demo_note(fig)
    saved = save_figure(
        fig, output / f"09_同位素过程分区与关系图_{palette}", formats=formats
    )
    pd.DataFrame(records).to_csv(
        output / f"09_同位素演示数据_{palette}.csv", index=False, encoding="utf-8-sig"
    )
    return saved, {"process_panels": 4, "relationship_panels": 4}


FIGURE_BUILDERS: dict[str, Callable[..., tuple[list[Path], dict[str, object]]]] = {
    "shap_pdp": plot_rf_shap_pdp,
    "model_grid": plot_model_grid,
    "threshold_grid": plot_threshold_grid,
    "segmented_joint": plot_segmented_joint,
    "marginal_scatter": plot_marginal_scatter,
    "timeseries": plot_timeseries,
    "trend_bars": plot_trend_bars,
    "seasonal_box": plot_seasonal_box,
    "isotope": plot_isotope,
}
