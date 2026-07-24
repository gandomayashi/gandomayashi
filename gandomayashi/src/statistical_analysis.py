"""Group-comparison statistical tests (ANOVA family) with effect sizes and
post-hoc/multiple-comparison correction, plus correlation analysis and VIF.

Built on scipy + statsmodels only. Welch's ANOVA and Games-Howell are
implemented directly (well-known closed-form formulas) rather than via
pingouin, whose dependency chain (pandas_flavor -> xarray, seaborn) failed
to install cleanly in this sandbox; statsmodels alone provides everything
else needed (Tukey HSD, the studentized range distribution for Games-Howell).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.libqsturng import psturng
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from src.config import setup_logging

logger = setup_logging()


def welch_anova(groups: list[np.ndarray]) -> tuple[float, float]:
    """Welch's ANOVA برای مقایسه‌ی میانگین چند گروه با واریانس‌های نابرابر."""
    k = len(groups)
    ni = np.array([len(g) for g in groups], dtype=float)
    mi = np.array([g.mean() for g in groups])
    vi = np.array([g.var(ddof=1) for g in groups])

    wi = ni / vi
    w_sum = wi.sum()
    grand_mean = (wi * mi).sum() / w_sum

    numerator = ((wi * (mi - grand_mean) ** 2).sum()) / (k - 1)
    term = (((1 - wi / w_sum) ** 2) / (ni - 1)).sum()
    denominator = 1 + (2 * (k - 2) / (k ** 2 - 1)) * term

    f_stat = numerator / denominator
    df2 = (k ** 2 - 1) / (3 * term)
    p_value = 1 - stats.f.cdf(f_stat, k - 1, df2)

    return float(f_stat), float(p_value)


def run_tukey_hsd(df: pd.DataFrame, value_column: str, group_column: str) -> pd.DataFrame:
    """Tukey HSD (برای واریانس‌های تقریباً برابر) با statsmodels."""
    result = pairwise_tukeyhsd(df[value_column], df[group_column])
    table = result._results_table.data
    return pd.DataFrame(data=table[1:], columns=table[0])


def games_howell(df: pd.DataFrame, value_column: str, group_column: str) -> pd.DataFrame:
    """Games-Howell (برای واریانس‌های نابرابر) - پیاده‌سازی مستقیم با توزیع
    studentized range از statsmodels."""
    groups = {name: g[value_column].dropna().values for name, g in df.groupby(group_column)}
    names = list(groups.keys())
    rows = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = groups[names[i]], groups[names[j]]
            na, nb = len(a), len(b)
            ma, mb = a.mean(), b.mean()
            va, vb = a.var(ddof=1), b.var(ddof=1)

            se = np.sqrt(va / na + vb / nb)
            mean_diff = ma - mb
            t_stat = mean_diff / se if se > 0 else 0.0

            df_welch = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
            q_stat = abs(t_stat) * np.sqrt(2)
            p_value = float(np.atleast_1d(psturng(q_stat, len(names), df_welch))[0])

            rows.append({
                "group_a": names[i], "group_b": names[j],
                "mean_diff": round(float(mean_diff), 3),
                "se": round(float(se), 3),
                "t_stat": round(float(t_stat), 3),
                "df": round(float(df_welch), 1),
                "p_value": round(p_value, 5),
                "significant": p_value < 0.05,
            })

    return pd.DataFrame(rows)


def run_dunn_test(df: pd.DataFrame, value_column: str, group_column: str) -> pd.DataFrame:
    """آزمون Dunn (تقریب با Mann-Whitney زوجی + اصلاح Bonferroni) برای مقایسه‌ی
    دوبه‌دوی گروه‌ها بعد از یک Kruskal-Wallis معنادار."""
    groups = {name: g[value_column].dropna().values for name, g in df.groupby(group_column)}
    names = list(groups.keys())
    n_comparisons = max(1, len(names) * (len(names) - 1) // 2)

    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = groups[names[i]], groups[names[j]]
            stat_value, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
            p_adjusted = min(p_value * n_comparisons, 1.0)
            rows.append({
                "group_a": names[i], "group_b": names[j],
                "u_statistic": round(float(stat_value), 3),
                "p_value": round(float(p_value), 5),
                "p_value_bonferroni": round(float(p_adjusted), 5),
                "significant": p_adjusted < 0.05,
            })

    return pd.DataFrame(rows)


def compare_groups(df: pd.DataFrame, value_column: str, group_column: str, min_group_size: int = 2) -> dict:
    """میانگین یک شاخص عددی را بین چند گروه مقایسه می‌کند: Levene برای همگنی
    واریانس تعیین می‌کند که ANOVA معمولی یا Welch ANOVA گزارش شود؛
    Kruskal-Wallis (ناپارامتری) همیشه به‌عنوان تقاطع گزارش می‌شود. اگر تفاوت
    معنادار بود، آزمون تعقیبی (Tukey HSD یا Games-Howell) + Dunn هم اجرا می‌شود.
    """
    work = df[[value_column, group_column]].dropna()
    group_sizes = work.groupby(group_column).size()
    valid_groups = group_sizes[group_sizes >= min_group_size].index
    work = work[work[group_column].isin(valid_groups)]

    group_arrays = [g[value_column].values for _, g in work.groupby(group_column)]
    group_names = [name for name, _ in work.groupby(group_column)]

    if len(group_arrays) < 2:
        return {"test": "insufficient_groups", "p_value": np.nan}

    levene_stat, levene_p = stats.levene(*group_arrays)
    equal_variance = levene_p >= 0.05

    if equal_variance:
        f_stat, p_value = stats.f_oneway(*group_arrays)
        test_name = "ANOVA"
    else:
        f_stat, p_value = welch_anova(group_arrays)
        test_name = "Welch ANOVA"

    kruskal_stat, kruskal_p = stats.kruskal(*group_arrays)

    grand_mean = work[value_column].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in group_arrays)
    ss_total = ((work[value_column] - grand_mean) ** 2).sum()
    eta_squared = ss_between / ss_total if ss_total else np.nan

    result = {
        "test": test_name,
        "statistic": round(float(f_stat), 3),
        "p_value": round(float(p_value), 5),
        "significant": bool(p_value < 0.05),
        "eta_squared": round(float(eta_squared), 4),
        "kruskal_statistic": round(float(kruskal_stat), 3),
        "kruskal_p_value": round(float(kruskal_p), 5),
        "n_groups": len(group_arrays),
        "group_names": group_names,
        "equal_variance": bool(equal_variance),
        "levene_p_value": round(float(levene_p), 5),
    }

    if p_value < 0.05:
        if equal_variance:
            result["posthoc_method"] = "Tukey HSD"
            result["posthoc"] = run_tukey_hsd(work, value_column, group_column)
        else:
            result["posthoc_method"] = "Games-Howell"
            result["posthoc"] = games_howell(work, value_column, group_column)
        result["posthoc_dunn"] = run_dunn_test(work, value_column, group_column)

    logger.info(
        "مقایسه‌ی گروهی «%s» بر اساس «%s»: %s (p=%.5f، معنادار=%s)",
        value_column, group_column, test_name, p_value, p_value < 0.05,
    )
    return result


def correlation_matrix(df: pd.DataFrame, columns: list[str], method: str = "pearson") -> pd.DataFrame:
    """ماتریس همبستگی (پیرسون یا اسپیرمن) بین چند ستون عددی."""
    numeric_df = df[columns].apply(pd.to_numeric, errors="coerce")
    return numeric_df.corr(method=method).round(3)


def correlation_with_target(df: pd.DataFrame, feature_columns: list[str], target_column: str) -> pd.DataFrame:
    """همبستگی پیرسون و اسپیرمن هر ویژگی با یک متغیر هدف (مثلاً overall_rating)."""
    if target_column not in df.columns:
        return pd.DataFrame()

    target = pd.to_numeric(df[target_column], errors="coerce")
    rows = []

    for column in feature_columns:
        if column not in df.columns:
            continue
        feature = pd.to_numeric(df[column], errors="coerce")
        paired = pd.DataFrame({"x": feature, "y": target}).dropna()
        if len(paired) < 3 or paired["x"].nunique() < 2:
            continue

        pearson_r, pearson_p = stats.pearsonr(paired["x"], paired["y"])
        spearman_r, spearman_p = stats.spearmanr(paired["x"], paired["y"])
        rows.append({
            "feature": column,
            "pearson_r": round(float(pearson_r), 3), "pearson_p": round(float(pearson_p), 5),
            "spearman_r": round(float(spearman_r), 3), "spearman_p": round(float(spearman_p), 5),
            "n": len(paired),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def compute_vif(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Variance Inflation Factor برای بررسی هم‌خطی چندگانه بین ویژگی‌ها (پیش از رگرسیون)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    work = df[feature_columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(work) < len(feature_columns) + 2:
        return pd.DataFrame()

    rows = []
    for i, column in enumerate(feature_columns):
        try:
            vif = variance_inflation_factor(work.values, i)
        except Exception:
            vif = np.nan
        rows.append({"feature": column, "vif": round(float(vif), 2) if pd.notna(vif) else np.nan})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "rating": np.concatenate([
            rng.normal(4.2, 0.5, 40),  # Business
            rng.normal(3.0, 0.5, 40),  # Solo Leisure
        ]),
        "traveller_type": ["Business"] * 40 + ["Solo Leisure"] * 40,
    })
    result = compare_groups(df, "rating", "traveller_type")
    for key, value in result.items():
        if isinstance(value, pd.DataFrame):
            print(f"\n{key}:\n{value.to_string(index=False)}")
        else:
            print(f"{key}: {value}")
