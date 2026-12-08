"""Regression checks for the bundled data and all rendered publication panels."""

import ast  # Inspect the plotting code independently of execution.
import csv  # Read the authoritative figure manifest.
import hashlib  # Compare text annotations to the original saved SVGs.
import json  # Serialize ordered SVG labels consistently.
from pathlib import Path  # Resolve the release independently of the working directory.
import unittest  # Keep verification separate from the plotting entry points.
from xml.etree import ElementTree as ET  # Parse generated SVG documents.

import numpy as np  # Compare numerical arrays and group means.
import pandas as pd  # Read patient and benchmark tables.
from scipy.stats import wilcoxon  # Independently recompute paired patient tests.

ROOT = Path(__file__).resolve().parents[1]  # Locate the scripts, inputs, and rendered figures.
SVG = "{http://www.w3.org/2000/svg}"  # Select SVG elements without relying on namespace prefixes.
with (ROOT / "figure_manifest.csv").open(newline="") as handle:  # Load panel-level expectations.
    MANIFEST = list(csv.DictReader(handle))  # Reuse the same map across tests.


class FigureTests(unittest.TestCase):
    """Check publication coverage, source annotations, and numerical consistency."""

    def test_panel_coverage(self):
        """Verify every in-scope panel is mapped, excluding documented schematics."""
        main = {1: "de", 2: "bde", 3: "bc", 4: "abcdegh", 5: "bcd", 6: "bcde"}
        supp = {1: "abc", 3: "abcd", 4: "", 5: "cde", 6: "abcd", 7: "abcdefg", 8: "abc"}
        expected = {
            f"Main Fig. {number}{panel}" for number, panels in main.items() for panel in panels
        }
        expected |= {
            f"Supp Fig. {number}{panel}"
            for number, panels in supp.items()
            for panel in (panels or [""])
        }
        actual = {
            row["figure"].split(" (")[0] for row in MANIFEST
        }  # Combine components belonging to the same lettered panel.
        self.assertEqual(actual, expected)
        self.assertEqual(len(MANIFEST), 55)

    def test_data_inventory(self):
        """Verify the manifest uses every local input and NPZ arrays need no pickle."""
        used = {ROOT / name for row in MANIFEST for name in row["data"].split(";")}
        bundled = {path for path in (ROOT / "data").rglob("*") if path.is_file()}
        self.assertEqual(used, bundled)
        self.assertEqual(len(bundled), 30)
        for path in (ROOT / "data").rglob("*.npz"):
            with self.subTest(file=path.name), np.load(path) as bundle:
                for name in bundle.files:
                    self.assertFalse(bundle[name].dtype.hasobject)

    def test_all_rendered_svg_annotations(self):
        """Verify all 55 outputs and their complete original label/statistic text."""
        expected = {ROOT / row["output"] for row in MANIFEST}
        self.assertEqual(set((ROOT / "figures").rglob("*.svg")), expected)
        for row in MANIFEST:
            with self.subTest(panel=row["figure"], output=row["output"]):
                svg = ET.parse(ROOT / row["output"]).getroot()
                self.assertEqual(svg.tag, SVG + "svg")
                labels = ["".join(node.itertext()).strip() for node in svg.iter(SVG + "text")]
                digest = hashlib.sha256(json.dumps(labels, ensure_ascii=False).encode()).hexdigest()
                self.assertEqual(digest, row["svg_text_sha256"])
                self.assertGreater(len(list(svg.iter(SVG + "path"))), 0)
                for old_name in ["ours-", "linear_probe", "RNA Only", "STPNet", "SPATCH2"]:
                    self.assertNotIn(old_name, "\n".join(labels))

    def test_benchmark_summary(self):
        """Recompute in-sample medians and transfer Top-10 means from protein rows."""
        proteins = pd.read_csv(
            ROOT / "data/benchmark/protein_metrics.csv", float_precision="round_trip"
        )
        summary = pd.read_csv(ROOT / "data/benchmark/summary.csv", float_precision="round_trip")
        for row in summary.itertuples(index=False):
            with self.subTest(experiment=row.experiment, method=row.method_dir, metric=row.metric):
                values = proteins.loc[
                    proteins["experiment"].eq(row.experiment)
                    & proteins["method_dir"].eq(row.method_dir),
                    row.metric,
                ]
                estimate = (
                    values.nlargest(10).mean() if "_to_" in row.experiment else values.median()
                )
                self.assertAlmostEqual(estimate, row.value, places=12)

    def test_manuscript_sample_sizes(self):
        """Verify observation counts, the nine-team ranking, and SPATCH pair counts."""
        counts = {
            "challenge_train": 166186,
            "challenge_test": 84386,
            "xenium": 465534,
        }
        for dataset, count in counts.items():
            with self.subTest(dataset=dataset), np.load(
                ROOT / "data/abundance" / f"{dataset}.npz"
            ) as abundance, np.load(ROOT / "data/overview" / f"{dataset}.npz") as overview:
                self.assertEqual(abundance["values"].shape, (count, 2))
                self.assertEqual(overview["coords"].shape, (count, 2))
        leaderboard = pd.read_csv(ROOT / "data/leaderboard/leaderboard.csv")
        np.testing.assert_array_equal(
            leaderboard["TOP10 SCC Mean"], [0.58, 0.56, 0.54, 0.47, 0.43, 0.41, 0.39, 0.34, 0.24]
        )
        pairs = pd.read_csv(ROOT / "data/spatch/pretrained_pair_medians.csv")
        self.assertEqual(
            pairs.groupby("transfer_type").size().to_dict(),
            {
                "same_technology_cross_tissue": 30,
                "same_tissue_cross_technology": 60,
                "cross_technology_cross_tissue": 120,
            },
        )

    def test_tls_patient_statistics(self):
        """Recompute 14-patient means and paired tests without changing cached CIs."""
        scores = pd.read_csv(
            ROOT / "data/tls/lopo_patient_scores.csv", float_precision="round_trip"
        )
        statistics = pd.read_csv(
            ROOT / "data/tls/lopo_statistics.csv", float_precision="round_trip"
        )
        self.assertEqual(scores["patient"].nunique(), 14)
        for metric in ["roc_auc", "auprc", "balanced_accuracy"]:
            paired = scores.pivot(index="patient", columns="modality", values=metric)
            for modality in ["protein_44", "rna_pca_44"]:
                row = statistics.loc[
                    statistics["metric"].eq(metric) & statistics["modality"].eq(modality)
                ].iloc[0]
                self.assertAlmostEqual(paired[modality].mean(), row.mean_value, places=12)
            p_value = wilcoxon(paired["protein_44"], paired["rna_pca_44"], method="exact").pvalue
            self.assertAlmostEqual(p_value, row.p_raw, places=12)
        dice = pd.read_csv(ROOT / "data/tls/paired_cd8_dice.csv", float_precision="round_trip")
        self.assertEqual(len(dice), 14)
        self.assertAlmostEqual(
            wilcoxon(
                dice["predicted_cd8_protein"], dice["cd8a_plus_cd8b_rna"], method="exact"
            ).pvalue,
            0.0052490234375,
            places=12,
        )

    def test_plotting_code_structure(self):
        """Keep runtime plotting free of exception wrappers, placeholder code, and wildcard imports."""
        for path in [ROOT / "reproduce_figures.py", *sorted((ROOT / "scripts").glob("*.py"))]:
            with self.subTest(script=path.name):
                code = path.read_text()
                tree = ast.parse(code)
                self.assertNotIn("/mnt/", code)
                self.assertNotIn("hpc4.ust.hk", code)
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, (ast.Try, ast.TryStar, ast.Pass, ast.Assert))
                    if isinstance(node, ast.ImportFrom):
                        self.assertNotIn("*", [alias.name for alias in node.names])
                    if isinstance(node, ast.FunctionDef):
                        self.assertIsNotNone(ast.get_docstring(node))

    def test_restricted_observations_absent(self):
        """Exclude private spatial images and observations while retaining summary metrics."""
        for folder in ["overview", "abundance", "spatial"]:
            for path in (ROOT / "data" / folder).glob("*.npz"):
                with self.subTest(file=path.name), np.load(path) as bundle:
                    self.assertNotIn("spinal", path.name.lower())
                    self.assertNotIn("188374", path.name)
                    for key in bundle.files:
                        self.assertNotIn(49273, bundle[key].shape)
        self.assertFalse((ROOT / "data/overview/spinal_cord.npz").exists())
        self.assertFalse((ROOT / "data/abundance/spinal_cord.npz").exists())
        self.assertFalse((ROOT / "data/spatial/challenge_train_to_188374.npz").exists())
        self.assertFalse((ROOT / "data/spatial/188374_to_challenge_test.npz").exists())
        metrics = pd.read_csv(ROOT / "data/benchmark/protein_metrics.csv")
        self.assertIn(
            "188374", metrics["experiment"].unique()
        )  # Retain approved protein-level summary metrics.
