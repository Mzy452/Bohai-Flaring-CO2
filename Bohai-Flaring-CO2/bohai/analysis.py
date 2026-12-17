import numpy as np
import pandas as pd

from . import YEARS
from .attribution import assign, distances, sensitivity, structures
from .comparison import compare
from .inputs import read_platforms, read_sentinel, read_world_bank
from .statistics import (
    activity_thresholds,
    associations,
    concentration,
    conversion_factors,
    mann_kendall,
    persistence,
    screening,
)


def analyse(data):
    platforms = read_platforms(data)
    sites = read_world_bank(data)
    liu, raw = read_sentinel(data)
    matrix = distances(sites, platforms)
    sites = sites.join(assign(matrix, platforms.index))
    sites["missing_years"] = sites[YEARS].isna().sum(axis=1)
    radius, margins = sensitivity(sites, platforms, matrix)
    grouped = sites.groupby("au_id", sort=True)
    volumes = grouped[YEARS].sum()
    units = grouped[["platforms", "n_candidates", "longitude", "latitude"]].first()
    units["site_ids"] = grouped.site_id.agg(";".join)
    units["missing_site_years"] = grouped.missing_years.sum()
    concordance = structures(units, platforms)
    factors = conversion_factors()
    units = units.join(persistence(volumes))
    units["volume_bcm"] = volumes.sum(axis=1)
    units["co2_mt"] = units.volume_bcm * factors.cve_ref
    units["emission_share"] = units.co2_mt / units.co2_mt.sum()
    priority = screening(units)
    stats = concentration(units.co2_mt.to_numpy())
    annual = volumes.sum().rename_axis("year").rename("volume_bcm").to_frame()
    detail = (
        volumes.rename_axis(columns="year").stack().rename("volume_bcm").reset_index()
    )
    detail = detail.merge(
        grouped[YEARS]
        .count()
        .rename_axis(columns="year")
        .stack()
        .rename("numeric_sites")
        .reset_index(),
        on=["au_id", "year"],
        validate="one_to_one",
    )
    for name, value in factors.items():
        annual[f"{name}_mt"] = annual.volume_bcm * value
        detail[f"{name}_mt"] = detail.volume_bcm * value
    cumulative = annual.volume_bcm.sum()
    scenarios = factors.rename_axis("conversion").reset_index()
    scenarios["co2_mt"] = scenarios.mt_per_bcm * cumulative
    scenarios["change_pct"] = 100 * (scenarios.mt_per_bcm / factors.cve_ref - 1)
    trend = mann_kendall(annual.volume_bcm, YEARS)
    peak = annual.volume_bcm.idxmax()
    start, end = annual.volume_bcm.loc[[2023, 2025]]
    summary = {
        "platforms": len(platforms),
        "offshore_sites": len(sites),
        "associated_sites": int(sites.au_id.count()),
        "unmatched": int(sites.au_id.isna().sum()),
        "aus": len(units),
        "groups": int((units.n_candidates > 1).sum()),
        "volume_bcm": cumulative,
        "co2_mt": units.co2_mt.sum(),
        "positive_aus": int(units.any_positive.sum()),
        "gini": stats.estimate.iloc[0],
        "top20_pct": 100 * stats.set_index("metric").at["top_20", "estimate"],
        "peak_year": peak,
        "peak_bcm": annual.volume_bcm.max(),
        "end_bcm": end,
        "delta_bcm": end - start,
        "change_pct": 100 * (end / start - 1),
        "trend_p": trend["p_value"],
        "sen_bcm_per_year": trend["sen_slope_per_year"],
    }
    comparison = compare(sites, liu, raw)
    np.testing.assert_allclose(
        annual.volume_bcm, sites.loc[sites.au_id.notna(), YEARS].sum()
    )
    tables = dict(
        table2_summary=pd.DataFrame([summary]),
        table3_radius=radius,
        table_s1_activity=activity_thresholds(volumes),
        table_s2_screening=priority,
        distance_margins=margins,
        world_bank=sites,
        units=units.reset_index(),
        unit_years=detail,
        annual=annual.reset_index(),
        conversion=scenarios,
        concentration=stats,
        persistence=associations(units),
        structures=concordance,
        sentinel=liu,
        **comparison,
    )
    return platforms, tables
