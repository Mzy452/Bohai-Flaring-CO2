import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

from . import OVERLAP
from .inputs import project
from .statistics import mann_kendall


def optimal_pairs(distances, radius=1000):
    n, m = distances.shape
    penalty = (min(n, m) + 1) * radius
    costs = np.zeros((n + m, n + m))
    costs[:n, :m] = np.where(distances <= radius, distances, 4 * penalty)
    costs[n:, :m] = costs[:n, m:] = penalty
    left, right = linear_sum_assignment(costs)
    return [
        (i, j)
        for i, j in zip(left, right)
        if i < n and j < m and distances[i, j] <= radius
    ]


def agreement(wb, liu):
    diff = wb - liu
    ratio = wb / liu.replace(0, np.nan)
    return {
        "n": len(wb),
        "pearson": pearsonr(wb, liu).statistic,
        "spearman": spearmanr(wb, liu).statistic,
        "mae": diff.abs().mean(),
        "rmse": np.sqrt((diff**2).mean()),
        "bias": diff.mean(),
        "median_bias": diff.median(),
        "ratio_q25": ratio.quantile(0.25),
        "ratio_median": ratio.median(),
        "ratio_q75": ratio.quantile(0.75),
    }


def pair_records(wb, liu):
    matrix = cdist(project(liu).get_coordinates(), project(wb).get_coordinates())
    pairs = []
    details = []
    for i, j in optimal_pairs(matrix):
        x = wb.loc[j, OVERLAP].astype(float)
        y = liu.loc[i, OVERLAP].astype(float)
        common = x.notna() & y.notna()
        ids = {"liu_id": liu.at[i, "liu_id"], "site_id": wb.at[j, "site_id"]}
        for year in OVERLAP:
            details.append(
                dict(
                    **ids,
                    year=year,
                    wb_bcm=x[year],
                    liu_bcm=y[year],
                    valid=common[year],
                )
            )
        record = dict(
            **ids,
            distance_m=matrix[i, j],
            valid_years=common.sum(),
            wb_missing=x.isna().sum(),
            liu_missing=y.isna().sum(),
            wb_zeros=x.eq(0).sum(),
            liu_zeros=y.eq(0).sum(),
        )
        x, y = x[common], y[common]
        valid = len(x) >= 5 and x.nunique() > 1 and y.nunique() > 1
        pairs.append(
            dict(
                **record,
                wb_total=x.sum(min_count=1),
                liu_total=y.sum(min_count=1),
                wb_mean=x.mean(),
                liu_mean=y.mean(),
                pearson=pearsonr(x, y).statistic if valid else np.nan,
                spearman=spearmanr(x, y).statistic if valid else np.nan,
            )
        )
    frame = pd.DataFrame(pairs)
    frame["ratio"] = frame.wb_total / frame.liu_total.replace(0, np.nan)
    return frame, pd.DataFrame(details)


def compare(wb, liu, raw):
    pairs, detail = pair_records(wb, liu)
    stats = pd.DataFrame(
        [
            dict(metric=k, **agreement(pairs[f"wb_{k}"], pairs[f"liu_{k}"]))
            for k in ["total", "mean"]
        ]
    )
    bands = []
    for name, size in {
        "liu": pairs.liu_total,
        "geometric_mean": np.sqrt(pairs.liu_total * pairs.wb_total),
    }.items():
        for band, grp in pairs.groupby(
            pd.qcut(size, 3, labels=["small", "middle", "large"]), observed=True
        ):
            bands.append(
                {
                    "basis": name,
                    "band": band,
                    "n": len(grp),
                    "median": grp.ratio.median(),
                    "q25": grp.ratio.quantile(0.25),
                    "q75": grp.ratio.quantile(0.75),
                }
            )
    panel = pd.DataFrame(
        {
            "wb_all": wb[OVERLAP].sum(),
            "wb_associated": wb.loc[wb.au_id.notna(), OVERLAP].sum(),
            "liu_all": liu[OVERLAP].sum(),
            "liu_unscaled": raw,
        }
    )
    panel.index.name = "year"
    panel = panel.join(
        detail.loc[detail.valid]
        .groupby("year")[["wb_bcm", "liu_bcm"]]
        .sum()
        .rename(columns={"wb_bcm": "wb_paired", "liu_bcm": "liu_paired"})
    )
    trends = [
        dict(
            series=name,
            **mann_kendall(values, OVERLAP),
            change_2023_2024_pct=100 * (values[2024] / values[2023] - 1),
        )
        for name, values in panel.items()
    ]
    summary = (
        pairs[["distance_m", "pearson", "spearman", "ratio"]]
        .quantile([0.25, 0.5, 0.75, 0.95])
        .rename_axis("quantile")
    )
    return {
        "matched_sites": pairs,
        "paired_years": detail,
        "agreement": stats,
        "volume_thirds": pd.DataFrame(bands),
        "overlap_annual": panel.reset_index(),
        "overlap_trends": pd.DataFrame(trends),
        "pair_quantiles": summary.reset_index(),
    }
