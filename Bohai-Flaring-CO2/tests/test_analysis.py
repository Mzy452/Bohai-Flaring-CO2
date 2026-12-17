import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bohai import YEARS
from bohai.analysis import analyse
from bohai.attribution import assign
from bohai.comparison import optimal_pairs
from bohai.fetch import verify
from bohai.statistics import gini, mann_kendall, persistence


class MethodTests(unittest.TestCase):
    def test_group_precedence_and_boundaries(self):
        d = np.array([[100, 1000], [500, 1001], [1000, 1500], [1001, 1500], [900, 100]])
        a = assign(d, ["P002", "P001"])
        self.assertEqual(
            a.assignment.tolist(),
            [
                "local_group",
                "individual_high_confidence",
                "individual_extended",
                "unmatched_offshore",
                "local_group",
            ],
        )
        self.assertEqual(a.au_id.iloc[0], a.au_id.iloc[4])
        self.assertTrue(pd.isna(a.au_id.iloc[3]))

    def test_maximum_cardinality(self):
        costs = np.array([[1, 900], [800, 1200], [1600, 1700]])
        self.assertEqual(optimal_pairs(costs), [(0, 1), (1, 0)])
        self.assertEqual(
            optimal_pairs(np.array([[200, 100], [100, 400]])), [(0, 1), (1, 0)]
        )

    def test_inactive_endpoints(self):
        v = pd.DataFrame(0.0, index=["AU"], columns=YEARS)
        v.loc["AU", [2016, 2017, 2019]] = 1
        row = persistence(v).loc["AU"]
        self.assertTrue(np.isnan(row.spc))
        self.assertEqual(row.change_class, "inactive_both")
        self.assertEqual(row.longest_run, 2)
        self.assertEqual(row.recency, 6)

    def test_constant_series(self):
        self.assertEqual(gini([1, 1, 1]), 0.0)
        self.assertEqual(mann_kendall([1, 1, 1], [2012, 2013, 2014])["p_value"], 1.0)


DATA = Path(os.environ.get("BOHAI_DATA_DIR", "data"))


@unittest.skipUnless(
    DATA.is_dir(), "Run python -m bohai.fetch for the manuscript tests"
)
class ManuscriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before = verify(DATA)
        cls.platforms, cls.tables = analyse(DATA)
        if before != verify(DATA):
            raise RuntimeError("Input files changed")

    def test_assignment(self):
        s = self.tables["world_bank"]
        self.assertEqual(len(self.platforms), 264)
        self.assertEqual(s.site_id.nunique(), 72)
        self.assertEqual(
            s.assignment.value_counts().to_dict(),
            {
                "individual_high_confidence": 55,
                "individual_extended": 4,
                "local_group": 6,
                "unmatched_offshore": 7,
            },
        )
        self.assertEqual(s.au_id.nunique(), 62)
        self.assertEqual(self.tables["unit_years"].shape[0], 62 * 14)
        self.assertEqual(
            self.tables["table3_radius"].aus.tolist(), [62, 62, 62, 61, 63, 62]
        )
        self.assertEqual(self.tables["distance_margins"].sites.tolist(), [1, 2, 4, 6])

    def test_structures(self):
        r = self.tables["structures"].iloc[0]
        self.assertEqual(
            (r.structures, r.positive, r.positive_aus, r.groups_all), (168, 156, 50, 3)
        )
        self.assertAlmostEqual(r.odds_ratio, 3.1, places=2)
        self.assertAlmostEqual(r.fisher_p, 0.000316, places=6)

    def test_emissions(self):
        r = self.tables["table2_summary"].iloc[0]
        self.assertAlmostEqual(r.volume_bcm, 4.223, places=3)
        self.assertAlmostEqual(r.change_pct, -39.5, places=1)
        self.assertAlmostEqual(r.trend_p, 0.125, places=3)
        v = self.tables["conversion"].set_index("conversion").co2_mt
        np.testing.assert_allclose(
            v.loc[["cve_low", "cve_ref", "cve_high", "ncv_ef_ref"]],
            [6.113, 8.285, 10.774, 8.765],
            rtol=0,
            atol=0.0005,
        )

    def test_concentration(self):
        c = self.tables["concentration"].set_index("metric")
        np.testing.assert_allclose(
            c.loc["gini", ["estimate", "lower", "upper"]],
            [0.687, 0.585, 0.746],
            rtol=0,
            atol=0.0005,
        )
        self.assertAlmostEqual(c.loc["top_20", "estimate"], 0.718, places=3)
        self.assertEqual(
            self.tables["table_s1_activity"].years_10_14.tolist(), [41, 19, 13]
        )
        self.assertEqual(
            self.tables["table_s2_screening"].n_selected.tolist(),
            [13, 11, 8, 13, 11, 8],
        )
        u = self.tables["units"]
        self.assertAlmostEqual(u.loc[u.selected, "co2_mt"].sum(), 4.433, places=3)

    def test_comparison(self):
        a = self.tables["agreement"].iloc[0]
        self.assertEqual(a.n, 55)
        self.assertAlmostEqual(a.pearson, 0.887, places=3)
        self.assertAlmostEqual(a.spearman, 0.570, places=3)
        p = self.tables["matched_sites"]
        self.assertTrue(p.site_id.is_unique and p.liu_id.is_unique)
        self.assertEqual(self.tables["paired_years"].valid.sum(), 495)
        np.testing.assert_allclose(
            self.tables["volume_thirds"]["median"],
            [0.590, 0.196, 0.459, 0.071, 0.232, 0.469],
            rtol=0,
            atol=0.0005,
        )
