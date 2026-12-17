import math

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D

from . import CRS

mpl.use("Agg")
import matplotlib.pyplot as plt


def rgb(code):
    return tuple(channel / 255 for channel in bytes.fromhex(code))


def save(fig, directory, stem):
    bounds = None if stem.startswith(("Fig02", "Fig05")) else "tight"
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", bbox_inches=bounds, dpi=350)
    plt.close(fig)


def base():
    fig = plt.figure(figsize=(8.8, 6.8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([117.35, 122.25, 37.20, 41.05], crs=ccrs.PlateCarree())
    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor=".95",
        edgecolor=".27",
        linewidth=0.65,
        zorder=0,
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"), edgecolor=".27", linewidth=0.65, zorder=1
    )
    grid = ax.gridlines(
        draw_labels=True, linewidth=0.35, color=".74", alpha=0.65, linestyle="--"
    )
    grid.top_labels = grid.right_labels = False
    return fig, ax


def maps(platforms, sites, units, directory):
    fig, ax = base()
    pc = platforms.to_crs(CRS).centroid.to_crs(4326)
    ax.scatter(
        pc.x,
        pc.y,
        s=7,
        color=".68",
        alpha=0.42,
        linewidths=0,
        zorder=2,
        label=f"Mapped platforms (n={len(pc)})",
    )
    styles = [
        (
            "individual_high_confidence",
            "High-confidence individual",
            rgb("2C7FB8"),
            "o",
            48,
        ),
        ("individual_extended", "Extended individual", rgb("F28E2B"), "^", 72),
        ("local_group", "Local multi-platform group", rgb("7A4E9D"), "s", 66),
        ("unmatched_offshore", "Unmatched offshore", rgb("D84A5A"), "X", 68),
    ]
    for assignment, label, color, marker, size in styles:
        part = sites.loc[sites.assignment == assignment]
        ax.scatter(
            part.longitude,
            part.latitude,
            color=color,
            marker=marker,
            s=size,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
            label=f"{label} (n={len(part)})",
        )
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.96)
    save(fig, directory, "Fig02_StudyArea")
    fig, ax = base()
    norm = Normalize(vmin=units.co2_mt.min(), vmax=units.co2_mt.max())
    cmap = ListedColormap(plt.colormaps["YlOrRd"](np.linspace(0.22, 1, 256)))
    handles = []
    for group, marker, label in [
        (False, "o", "Individual AU"),
        (True, "D", "Local multi-platform AU"),
    ]:
        part = units.loc[units.n_candidates.gt(1) == group]
        sizes = 36 + 174 * np.sqrt(part.co2_mt / units.co2_mt.max())
        ax.scatter(
            part.longitude,
            part.latitude,
            c=part.co2_mt,
            s=sizes,
            marker=marker,
            norm=norm,
            cmap=cmap,
            edgecolors=".13",
            linewidths=0.85 if group else 0.5,
            alpha=0.96,
            zorder=5,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker=marker,
                color="none",
                markerfacecolor=rgb("f46d43"),
                markeredgecolor=".13",
                markersize=6,
                label=label,
            )
        )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.68, pad=0.03
    )
    bar.set_label("Cumulative flaring-related CO$_2$ (Mt), 2012–2025", fontsize=8)
    ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.95)
    save(fig, directory, "Fig05_SpatialCO2")


def annual_trend(annual, summary, directory):
    fig, ax = plt.subplots(figsize=(3.50, 2.90))
    ax.plot(
        annual["year"],
        annual["volume_bcm"],
        color=rgb("0F4D92"),
        linewidth=1.5,
        marker="o",
        markersize=3.7,
        markerfacecolor="white",
        markeredgewidth=0.8,
    )
    peak = annual.loc[annual["volume_bcm"].idxmax()]
    ax.scatter(
        [peak["year"]], [peak["volume_bcm"]], color=rgb("B64342"), s=25, zorder=3
    )
    ax.set_xticks(annual["year"].astype(int))
    ax.tick_params(axis="x", rotation=45)
    ax.set_xlabel("Year")
    ax.set_ylabel("Annual flare volume (bcm)")
    ax.text(
        0.03,
        0.97,
        f"Mann–Kendall p = {summary.trend_p:.3f}\n"
        f"Sen slope = {summary.sen_bcm_per_year:.4f} bcm yr$^{{-1}}$\n"
        f"{int(summary.peak_year)} peak = {summary.peak_bcm:.3f} bcm\n"
        f"2025 = {summary.end_bcm:.3f} bcm",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
    )
    save(fig, directory, "Fig04_AnnualTrend")


def persistence(data, corr, shares, directory):
    g = shares.loc["gini"]
    figure, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.15), dpi=300, constrained_layout=True
    )

    axis = axes[0]
    is_group = data.n_candidates.gt(1)
    axis.scatter(
        data.loc[~is_group, "active_fraction"],
        data.loc[~is_group, "co2_mt"],
        s=24,
        color=rgb("2878b5"),
        edgecolors="white",
        linewidths=0.35,
        label="Individual-platform AU",
    )
    axis.scatter(
        data.loc[is_group, "active_fraction"],
        data.loc[is_group, "co2_mt"],
        s=28,
        marker="s",
        color=rgb("d17a22"),
        edgecolors="white",
        linewidths=0.35,
        label="Local multi-platform AU",
    )
    axis.set(
        xlabel="Active-year fraction",
        ylabel="Cumulative flaring-related CO$_2$\n(Mt; Bohai-CVE)",
        xlim=(-0.03, 1.03),
    )
    axis.legend(loc="upper left", fontsize=6.4)
    axis.text(
        0.60,
        0.88,
        f"Spearman $\\rho$ = {corr.rho:.3f}\n$p$ = {corr.p:.5f}\n$n$ = {len(data)}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": ".72",
            "linewidth": 0.45,
            "alpha": 0.94,
        },
        zorder=6,
    )
    axis.text(-0.16, 1.04, "(A)", transform=axis.transAxes, weight="bold", fontsize=10)

    values = np.sort(data["co2_mt"])
    cumulative = np.r_[0, np.cumsum(values) / values.sum()]
    share = np.linspace(0, 1, len(cumulative))
    axis = axes[1]
    axis.plot(share, share, "--", color=".55", linewidth=1, label="Equality line")
    axis.plot(
        share,
        cumulative,
        color=rgb("2878b5"),
        linewidth=2,
        label="Observed Lorenz curve",
    )
    axis.fill_between(share, share, cumulative, color=rgb("b9d6eb"), alpha=0.5)
    axis.set(
        xlabel="Cumulative share of AUs",
        ylabel="Cumulative share of CO$_2$",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(loc="upper left", fontsize=6.5)
    axis.text(
        0.54,
        0.82,
        f"Gini = {g.estimate:.3f}\n95% bootstrap CI = {g.lower:.3f}–{g.upper:.3f}\n"
        f"Top 10% ({math.ceil(0.1 * len(data))} AUs) = {shares.at['top_10', 'estimate']:.1%}\n"
        f"Top 20% ({math.ceil(0.2 * len(data))} AUs) = {shares.at['top_20', 'estimate']:.1%}",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": ".72",
            "linewidth": 0.45,
            "alpha": 0.94,
        },
        zorder=6,
    )
    axis.text(-0.16, 1.04, "(B)", transform=axis.transAxes, weight="bold", fontsize=10)
    save(figure, directory, "Fig06_PersistenceConcentration")


def comparison(pairs, stats, directory):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)
    x, y = pairs.liu_total, pairs.wb_total
    slope, intercept = np.polyfit(x, y, 1)
    lim = max(x.max(), y.max()) * 1.04
    left, right = axes
    left.scatter(x, y, s=22, color=rgb("2878b5"), alpha=0.78, ec="white", lw=0.3)
    left.plot([0, lim], [0, lim], "--", c=".45", lw=1, label="1:1 line")
    left.plot(
        [0, lim],
        [intercept, slope * lim + intercept],
        color=rgb("d04a3a"),
        lw=1.5,
        label="OLS line",
    )
    left.set(
        xlabel="Liu cumulative flare volume (bcm)",
        ylabel="World Bank cumulative flare volume (bcm)",
        xlim=(0, lim),
        ylim=(0, lim),
    )
    left.legend(fontsize=6.5, loc="upper left")
    labels = ["Pearson", "Spearman"]
    series = [pairs[k.lower()].dropna() for k in labels]
    right.boxplot(
        series,
        tick_labels=labels,
        showfliers=False,
        medianprops={"color": rgb("d04a3a")},
    )
    rng = np.random.default_rng(7)
    for i, col in enumerate(series, 1):
        right.scatter(
            rng.normal(i, 0.045, len(col)), col, s=11, color=rgb("2878b5"), alpha=0.55
        )
    right.axhline(0, c=".7", lw=0.8)
    right.set(ylabel="Within-site temporal correlation", ylim=(-1.05, 1.05))
    notes = [
        f"Pearson $r$ = {stats.pearson:.3f}\nSpearman $\\rho$ = {stats.spearman:.3f}\n$n$ = {int(stats.n)}\nMedian WB/Liu = {stats.ratio_median:.3f}",
        f"Median Pearson $r$ = {series[0].median():.3f}\nMedian Spearman $\\rho$ = {series[1].median():.3f}\n$n$ = {len(series[0])}",
    ]
    for ax, letter, note in zip(axes, "AB", notes):
        ax.text(
            0.97,
            0.05,
            note,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.8,
            bbox={"fc": "white", "ec": "none", "alpha": 0.85},
        )
        ax.text(
            -0.16,
            1.04,
            f"({letter})",
            transform=ax.transAxes,
            weight="bold",
            fontsize=10,
        )
    save(fig, directory, "Fig07_CrossInventory")


def draw(platforms, tables, directory):
    directory.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    maps(platforms, tables["world_bank"], tables["units"], directory)
    mpl.rcParams.update(
        {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}
    )
    annual_trend(tables["annual"], tables["table2_summary"].iloc[0], directory)
    persistence(
        tables["units"],
        tables["persistence"].iloc[0],
        tables["concentration"].set_index("metric"),
        directory,
    )
    comparison(tables["matched_sites"], tables["agreement"].iloc[0], directory)
