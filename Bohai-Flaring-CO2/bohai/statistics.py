import math

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm, spearmanr, theilslopes

from . import SEED, YEARS


def bohai_cve(n_samples: int = 200_000) -> dict[str, float]:
    x = 0.04475
    y_co2, y_ch4, y_c2h6, y_c3h8 = 0.03177, 0.85606, 0.05673, 0.02476
    fe = 0.9785
    molar_density, m_co2 = 42.3, 44.011

    def factor(
        v_scale: np.ndarray | float,
        x_: np.ndarray | float,
        fe_: np.ndarray | float,
        co2: np.ndarray | float,
        ch4: np.ndarray | float,
        c2: np.ndarray | float,
        c3: np.ndarray | float,
    ) -> np.ndarray:
        vent = x_ / (1 - x_) * m_co2 * co2 * molar_density * 1e3
        flare = fe_ * m_co2 * molar_density * (co2 + ch4 + 2 * c2 + 3 * c3) * 1e3
        return np.asarray(v_scale * (vent + flare))

    reference = float(factor(1.0, x, fe, y_co2, y_ch4, y_c2h6, y_c3h8))
    rng = np.random.default_rng(SEED)
    v = np.clip(rng.normal(1.0, 0.10, n_samples), 0, None)
    xs = np.clip(rng.normal(x, x * 0.25, n_samples), 0, 0.99)
    fes = np.clip(rng.normal(fe, 0.011, n_samples), 0, 1)
    co2s = np.clip(rng.normal(y_co2, y_co2 * 1.00, n_samples), 0, None)
    ch4s = np.clip(rng.normal(y_ch4, y_ch4 * 0.10, n_samples), 0, None)
    c2s = np.clip(rng.normal(y_c2h6, y_c2h6 * 0.40, n_samples), 0, None)
    c3s = np.clip(rng.normal(y_c3h8, y_c3h8 * 0.60, n_samples), 0, None)
    sims = factor(v, xs, fes, co2s, ch4s, c2s, c3s)
    low, high = np.quantile(sims, [0.025, 0.975])
    return {
        "low_t_per_bcm": float(low),
        "ref_t_per_bcm": reference,
        "high_t_per_bcm": float(high),
    }


def mann_kendall(values: np.ndarray, years: np.ndarray) -> dict[str, float | str]:
    values = np.asarray(values, dtype=float)
    years = np.asarray(years, dtype=float)
    mask = np.isfinite(values) & np.isfinite(years)
    values, years = values[mask], years[mask]
    n = len(values)
    if n < 3:
        return {
            "n": n,
            "S": np.nan,
            "Z": np.nan,
            "p_value": np.nan,
            "sen_slope_per_year": np.nan,
            "linear_slope_per_year": np.nan,
            "trend": "insufficient",
        }
    s = sum(
        np.sign(values[j] - values[i]) for i in range(n - 1) for j in range(i + 1, n)
    )
    _, tie_counts = np.unique(values, return_counts=True)
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in tie_counts if t > 1)
    variance = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if variance == 0:
        z = 0.0
    elif s > 0:
        z = (s - 1) / math.sqrt(variance)
    elif s < 0:
        z = (s + 1) / math.sqrt(variance)
    else:
        z = 0.0
    p = 2 * norm.sf(abs(z))
    slope = float(theilslopes(values, years).slope)
    linear_slope = float(np.polyfit(years, values, 1)[0])
    trend = (
        "increasing"
        if z > 0 and p < 0.05
        else "decreasing"
        if z < 0 and p < 0.05
        else "no_significant_trend"
    )
    return {
        "n": n,
        "S": float(s),
        "Z": float(z),
        "p_value": float(p),
        "sen_slope_per_year": slope,
        "linear_slope_per_year": linear_slope,
        "trend": trend,
    }


def conversion_factors():
    cve = bohai_cve()
    factors = {
        f"cve_{level}": cve[f"{level}_t_per_bcm"] / 1e6
        for level in ("low", "ref", "high")
    }
    factors.update(
        ncv_ef_low=35 * 54.3 / 1000,
        ncv_ef_ref=37 * 56.1 / 1000,
        ncv_ef_high=40 * 58.3 / 1000,
    )
    factors["no_vent"] = (
        factors["cve_ref"] - 0.04475 / (1 - 0.04475) * 44.011 * 0.03177 * 42.3 / 1000
    )
    return pd.Series(factors, name="mt_per_bcm")


def gini(values):
    x = np.sort(np.asarray(values, dtype=float), axis=-1)
    n = x.shape[-1]
    return (2 * (x * np.arange(1, n + 1)).sum(axis=-1) / x.sum(axis=-1) - n - 1) / n


def concentration(values, replicates=5000):
    n = len(values)
    rng = np.random.default_rng(SEED)
    samples = values[rng.integers(0, n, size=(replicates, n))]
    ordered = np.sort(np.vstack([values, samples]), axis=1)
    metrics = {"gini": gini(ordered)}
    for percent in (5, 10, 20, 25):
        k = math.ceil(percent * n / 100)
        metrics[f"top_{percent}"] = ordered[:, -k:].sum(axis=1) / ordered.sum(axis=1)
    return pd.DataFrame(
        [
            {
                "metric": name,
                "estimate": v[0],
                "lower": np.quantile(v[1:], 0.025),
                "upper": np.quantile(v[1:], 0.975),
                "replicates": replicates,
            }
            for name, v in metrics.items()
        ]
    )


def persistence(volumes):
    rows = []
    for unit, series in volumes.iterrows():
        active = series.index[series > 0].to_numpy(dtype=int)
        first, last = active[0], active[-1]
        span = last - first + 1
        longest = max(map(len, np.split(active, np.where(np.diff(active) > 1)[0] + 1)))
        before, after = series[2023], series[2025]
        delta = after - before
        denominator = abs(before) + abs(after)
        spc = 2 * delta / denominator if denominator else np.nan
        category = (
            "inactive_both"
            if not denominator
            else "declining"
            if spc <= -0.1
            else "increase_or_rebound"
            if spc >= 0.1
            else "stable"
        )
        rows.append(
            {
                "au_id": unit,
                "active_years": len(active),
                "active_fraction": len(active) / len(YEARS),
                "first_year": first,
                "last_year": last,
                "span": span,
                "activity_density": len(active) / span,
                "longest_run": longest,
                "recency": YEARS[-1] - last,
                "delta_bcm": delta,
                "spc": spc,
                "change_class": category,
            }
        )
    return pd.DataFrame(rows).set_index("au_id")


def activity_thresholds(volumes):
    rows = []
    for threshold in (0, 0.001, 0.003):
        n = (volumes > 0 if threshold == 0 else volumes >= threshold).sum(axis=1)
        rows.append(
            {
                "threshold_bcm": threshold,
                "years_10_14": (n >= 10).sum(),
                "years_6_9": n.between(6, 9).sum(),
                "years_3_5": n.between(3, 5).sum(),
                "years_1_2": n.between(1, 2).sum(),
                "years_0": n.eq(0).sum(),
                "total": len(n),
            }
        )
    return pd.DataFrame(rows)


def screening(units):
    rows = []
    for p in (0.5, 0.6):
        for q in (0.7, 0.75, 0.8):
            x = units.active_fraction.quantile(p)
            y = units.co2_mt.quantile(q)
            persistent = units.active_fraction >= x
            high = units.co2_mt >= y
            selected = persistent & high
            count = selected.sum()
            mt = units.loc[selected, "co2_mt"].sum()
            rows.append(
                {
                    "activity_quantile": p,
                    "co2_quantile": q,
                    "activity_cut": x,
                    "co2_cut_mt": y,
                    "n_active": persistent.sum(),
                    "n_high": high.sum(),
                    "n_selected": count,
                    "mt": mt,
                    "share": mt / units.co2_mt.sum(),
                    "expected": persistent.sum() * high.mean(),
                    "p": hypergeom.sf(
                        count - 1, len(units), persistent.sum(), high.sum()
                    ),
                }
            )
            if (p, q) == (0.5, 0.75):
                units["selected"] = selected
    return pd.DataFrame(rows)


def associations(units):
    rows = []
    for field in ["active_fraction", "longest_run", "recency", "activity_density"]:
        rho, p = spearmanr(units[field], units.co2_mt)
        rows.append(
            {
                "metric": field,
                "median": units[field].median(),
                "q25": units[field].quantile(0.25),
                "q75": units[field].quantile(0.75),
                "rho": rho,
                "p": p,
            }
        )
    return pd.DataFrame(rows)
