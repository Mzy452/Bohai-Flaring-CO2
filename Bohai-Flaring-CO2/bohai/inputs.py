import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
from pypdf import PdfReader
from shapely import make_valid

from . import CRS, OVERLAP, YEARS
from .fetch import MANIFEST


def read_platforms(data):
    source = gpd.read_file(data / "platform/platform.shp", engine="pyogrio")
    if (
        source.crs.to_epsg() != 4326
        or source.geometry.is_empty.any()
        or source.geometry.isna().any()
    ):
        raise ValueError("Unexpected platform coordinates or geometry")
    platforms = source[["Flare", "geometry"]].copy()
    invalid = ~platforms.geometry.is_valid
    platforms.loc[invalid, "geometry"] = platforms.loc[invalid, "geometry"].apply(
        make_valid
    )
    points = platforms.to_crs(CRS).representative_point().to_crs(source.crs)
    order = pd.DataFrame(
        {
            "lon": points.x,
            "lat": points.y,
            "key": platforms.geometry.normalize().to_wkb(hex=True),
        }
    )
    platforms = platforms.loc[
        order.sort_values(["lon", "lat", "key"]).index
    ].reset_index(drop=True)
    platforms.index = pd.Index(
        [f"P{i + 1:03d}" for i in range(len(platforms))], name="platform_id"
    )
    return platforms


def read_world_bank(data):
    workbook = next(p for p in json.loads(MANIFEST.read_text()) if p.endswith(".xlsx"))
    with pd.ExcelFile(data / workbook, engine="openpyxl") as book:
        if "Pivot" in book.sheet_names:
            frame = book.parse("Pivot", header=3).rename(
                columns={"id": "site_id", "lat": "latitude", "lon": "longitude"}
            )
        else:
            frame = book.parse("2012-2025-Flare-Volume-Estimate").rename(
                columns={
                    "Flare id": "site_id",
                    "Longitude": "longitude",
                    "Latitude": "latitude",
                }
            )
    roi = frame.longitude.between(116.5, 123) & frame.latitude.between(36.5, 41.5)
    offshore = frame.loc[
        roi & frame.Location.eq("OFFSHORE"),
        ["site_id", "longitude", "latitude", *YEARS],
    ].copy()
    if (
        offshore.site_id.duplicated().any()
        or offshore[YEARS].isna().all(axis=1).any()
        or (offshore[YEARS] < 0).any().any()
    ):
        raise ValueError("Unexpected World Bank site IDs or annual volumes")
    return offshore.sort_values("site_id").reset_index(drop=True)


def read_sentinel(data):
    pdf = PdfReader(data / "external/liu2026/ez6c00344_si_001.pdf")
    rows = []
    for page in pdf.pages[17:20]:
        for line in page.extract_text().splitlines():
            cells = line.split()
            if len(cells) == 15 and cells[0].isdigit():
                rows.append([int(cells[0]), *map(float, cells[2:13])])
    sites = pd.DataFrame(rows, columns=["liu_id", "latitude", "longitude", *OVERLAP])
    if sites.liu_id.tolist() != list(range(1, 74)):
        raise ValueError("Failed to read Table S3")
    ref = {
        int(y): float(v)
        for y, v in re.findall(
            r"(?m)^(20\d\d)\s+([\d.]+)\s*\[", pdf.pages[20].extract_text()
        )
    }
    if sorted(ref) != OVERLAP or "5.9197" not in pdf.pages[16].extract_text():
        raise ValueError("Unexpected Tables S2 or S4")
    weights = sites[OVERLAP]
    if weights.isna().any().any() or (weights < 0).any().any():
        raise ValueError("Invalid Table S3 radiance")
    raw = (29011.76 * weights + 2413170.0).where(weights > 0, 0.0) / 1e9
    targets = pd.Series(ref) * 5.9197 / sum(ref.values())
    sites[OVERLAP] = raw.mul(targets / raw.sum(), axis=1)
    np.testing.assert_allclose(sites[OVERLAP].sum(), targets)
    return sites, raw.sum()


def project(frame):
    points = gpd.GeoSeries(
        gpd.points_from_xy(frame.longitude, frame.latitude), crs=4326
    )
    return points.to_crs(CRS)
