import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from . import CRS, YEARS
from .inputs import project
from .statistics import gini


def distances(sites, platforms):
    polygons = platforms.to_crs(CRS).geometry
    return np.vstack([polygons.distance(p).to_numpy() for p in project(sites)])


def assign(matrix, platform_ids, inner=500, outer=1000):
    if not 0 < inner <= outer:
        raise ValueError("Invalid matching radii")
    names = np.asarray(platform_ids)
    keys = [";".join(sorted(names[d <= outer])) for d in matrix]
    groups = sorted({key for key in keys if ";" in key})
    group_ids = {key: f"AU_LG{i:03d}" for i, key in enumerate(groups, 1)}
    rows = []
    for key, d in zip(keys, matrix, strict=True):
        if not key:
            label, unit = "unmatched_offshore", None
        elif key in group_ids:
            label, unit = "local_group", group_ids[key]
        else:
            label = (
                "individual_high_confidence"
                if d.min() <= inner
                else "individual_extended"
            )
            unit = f"AU_{key}"
        rows.append(
            {
                "au_id": unit,
                "assignment": label,
                "platforms": key,
                "nearest_m": d.min(),
                "n_candidates": (d <= outer).sum(),
            }
        )
    return pd.DataFrame(rows)


def sensitivity(sites, platforms, matrix):
    rows = []
    for inner, outer in [
        (300, 1000),
        (500, 1000),
        (700, 1000),
        (500, 750),
        (500, 1250),
        (500, 1500),
    ]:
        sample = assign(matrix, platforms.index, inner, outer)
        v = sites[YEARS].sum(axis=1).groupby(sample.au_id).sum()
        counts = sample.assignment.value_counts()
        rows.append(
            {
                "inner": inner,
                "outer": outer,
                "high_sites": counts.get("individual_high_confidence", 0),
                "extended_sites": counts.get("individual_extended", 0),
                "group_sites": counts.get("local_group", 0),
                "associated_sites": sample.au_id.count(),
                "aus": len(v),
                "group_aus": v.index.str.startswith("AU_LG").sum(),
                "bcm": v.sum(),
                "gini": gini(v),
                "top20_percent": 100
                * v.nlargest(math.ceil(0.2 * len(v))).sum()
                / v.sum(),
            }
        )
    margins = [
        {"radius": r, "margin": m, "sites": (np.abs(matrix - r) <= m).any(axis=1).sum()}
        for r in (500, 1000)
        for m in (100, 200)
    ]
    return pd.DataFrame(rows), pd.DataFrame(margins)


def structures(units, platforms):
    positive = platforms.Flare > 0
    linked = set()
    counts = []
    for key in units.platforms:
        candidates = key.split(";")
        linked.update(candidates)
        counts.append(positive.loc[candidates].sum())
    units["n_positive"] = counts
    units["any_positive"] = units.n_positive.gt(0)
    units["all_positive"] = units.n_positive.eq(units.n_candidates)
    group = units.n_candidates.gt(1)
    mask = platforms.index.isin(linked)
    contingency = [[positive[m].sum(), (~positive[m]).sum()] for m in (mask, ~mask)]
    odds, p = fisher_exact(contingency, alternative="two-sided")
    return pd.DataFrame(
        [
            {
                "structures": platforms.Flare.sum(),
                "positive": positive.sum(),
                "linked": mask.sum(),
                "linked_positive": positive[mask].sum(),
                "unlinked": (~mask).sum(),
                "unlinked_positive": positive[~mask].sum(),
                "positive_aus": units.any_positive.sum(),
                "groups_any": units.loc[group, "any_positive"].sum(),
                "groups_all": units.loc[group, "all_positive"].sum(),
                "odds_ratio": odds,
                "fisher_p": p,
            }
        ]
    )
