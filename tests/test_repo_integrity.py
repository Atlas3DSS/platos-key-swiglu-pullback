#!/usr/bin/env python3
"""Pure-CPU repository integrity, hygiene, PNG, showcase, and license tests."""
from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import re
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_repo as VR


class TestRepoIntegrity(unittest.TestCase):
    """End-to-end offline integrity checks for repository data and media."""

    def test_01_license_exact(self) -> None:
        """Verify LICENSE matches LicenseRef-Apache-2.0-WITH-MITNC-1.0."""
        lic = REPO_ROOT / "LICENSE"
        self.assertTrue(lic.is_file(), "Missing LICENSE")
        self.assertEqual(VR.sha256_file(lic), VR.LICENSE_SHA256)
        lic_txt = lic.read_text(encoding="utf-8")
        self.assertIn("Apache License", lic_txt)
        self.assertIn("LicenseRef-Apache-2.0-WITH-MITNC-1.0", lic_txt)

    def test_02_status_json_and_epistemic_flags(self) -> None:
        """Verify STATUS.json metadata and epistemic flags across all JSONs."""
        status = json.loads(
            (REPO_ROOT / "STATUS.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            status["paper_draft_status"],
            "HELD_LOCALLY_FOR_OWNER_REVIEW",
        )
        self.assertFalse(status["stock_weights_included"])
        self.assertFalse(status["certifies_zero_unknowns"])
        self.assertFalse(
            (REPO_ROOT / "PAPER.md").exists(),
            "Paper draft must be held out until owner review",
        )
        for jp in sorted(REPO_ROOT.rglob("*.json")):
            if jp.name == "audio_cards.json":
                continue
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertIn(
                "certifies_zero_unknowns",
                data,
                f"Missing certifies_zero_unknowns in {jp}",
            )
            self.assertIs(
                data["certifies_zero_unknowns"],
                False,
                f"Expected false in {jp}",
            )

    def test_03_generic_zero_leak_and_prose_hygiene(self) -> None:
        """Verify zero leak patterns across files and prose hygiene in docs."""
        findings = VR.scan_repo_leaks(REPO_ROOT)
        self.assertEqual(
            findings,
            {},
            f"Leak hygiene violations found: {findings}",
        )
        forbidden_prose = (
            "beta=8.0",
            "beta = 8.0",
            "alpha=0.15",
            "alpha = 0.15",
            "rock-solid",
            "game-changing",
            "trivially",
            "here's the kicker",
            "sounds obvious",
        )
        for md in sorted(REPO_ROOT.rglob("*.md")):
            low = md.read_text(encoding="utf-8").lower()
            for tok in forbidden_prose:
                self.assertNotIn(
                    tok,
                    low,
                    f"Forbidden phrase {tok!r} in {md.relative_to(REPO_ROOT)}",
                )

    def test_04_png_crc_phys_zero_text_and_zero_jitter(self) -> None:
        """Verify 300 DPI PNG hygiene and absence of randomness in figures."""
        expected = {
            "fig_architecture_speech_mosaic_and_pullback.png",
            "fig1_mechanistic_split.png",
            "fig2_12hz_trait_meter.png",
            "fig3_gemma4_depth_and_script_boundaries.png",
            "fig4_speech_mosaic_and_manifold_falsifications.png",
        }
        found = sorted(p.name for p in (REPO_ROOT / "figures").glob("*.png"))
        self.assertEqual(set(found), expected)
        for name in sorted(expected):
            info = VR.inspect_png(REPO_ROOT / "figures" / name)
            self.assertEqual(info["crc_errors"], 0, f"CRC error in {name}")
            self.assertEqual(
                info["text_chunks"],
                0,
                f"Text metadata chunk in {name}",
            )
            self.assertEqual(
                info["phys"],
                [11811, 11811, 1],
                f"Unexpected pHYs in {name}",
            )
            self.assertTrue(info["seen_iend"], f"Missing IEND in {name}")
            self.assertGreaterEqual(info["width"], 3000)
            self.assertGreaterEqual(info["height"], 1500)
        tree = ast.parse(
            (SCRIPTS_DIR / "build_figures.py").read_text(encoding="utf-8")
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "random")
            elif isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "random")
                self.assertNotEqual(node.attr, "default_rng")

    def test_05_data_reconciliation_and_showcase(self) -> None:
        """Verify experiment CSV/JSON reconciliation, HTML, and citations."""
        recon = VR.reconcile_experiment_data(REPO_ROOT)
        self.assertTrue(recon["passed"], f"Reconciliation failed: {recon}")
        showcase = VR.verify_showcase_html(REPO_ROOT)
        self.assertTrue(
            showcase["passed"],
            f"Showcase HTML check failed: {showcase}",
        )
        for md in sorted(REPO_ROOT.rglob("*.md")):
            doc_txt = md.read_text(encoding="utf-8")
            rel = md.relative_to(REPO_ROOT)
            self.assertIn(
                "Vivien Cheng",
                doc_txt,
                f"Missing Vivien Cheng credit in {rel}",
            )
            self.assertIn(
                "Stanford Hazy Research",
                doc_txt,
                f"Missing Hazy Research credit in {rel}",
            )
        for doc_name in ("TOP_PAGE_SUMMARY.md", "README.md"):
            doc_txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
            self.assertIn("12.5 Hz", doc_txt)

    def test_06_word_budgets_and_relative_links(self) -> None:
        """Verify summary word budgets, epistemic flags, and relative links."""
        top_txt = (REPO_ROOT / "TOP_PAGE_SUMMARY.md").read_text(
            encoding="utf-8"
        )
        top_counts = VR.count_four_word_metrics(top_txt)
        for name, val in top_counts.items():
            self.assertLessEqual(
                val,
                400,
                f"TOP_PAGE_SUMMARY.md exceeds 400 on {name}: {val}",
            )
        link_re = re.compile(r"!?\[[^\]]+\]\(([^)]+)\)")
        for md in sorted(REPO_ROOT.rglob("*.md")):
            txt = md.read_text(encoding="utf-8")
            self.assertIn(
                "certifies_zero_unknowns: false",
                txt,
                f"Missing epistemic flag in {md}",
            )
            for match in link_re.finditer(txt):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                resolved = (md.parent / target_path).resolve()
                self.assertTrue(
                    resolved.exists()
                    and str(resolved).startswith(str(REPO_ROOT.resolve())),
                    (
                        f"Broken or escaping link {target!r} in "
                        f"{md.relative_to(REPO_ROOT)}"
                    ),
                )

    def test_07_demo_trait_meter_pure_cpu_and_no_pycache(self) -> None:
        """Verify 12.5 Hz trait meter math and absence of bytecode files."""
        meter_path = (
            REPO_ROOT / "demos" / "audio_trait_meter" / "render_trait_meter.py"
        )
        spec = importlib.util.spec_from_file_location(
            "render_trait_meter",
            meter_path,
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        summary = mod.summarize_utterance(mod.DEFAULT_CSV, "arctic_a0096")
        self.assertEqual(summary["codec_clock_exact_hz"], 12.5)
        self.assertGreater(
            summary["neurons"]["L26#1854"]["spearman_dualweight_swiglu"],
            0.90,
        )
        self.assertLess(
            summary["neurons"]["L26#1854"]["spearman_direct_ridge"],
            0.25,
        )
        pycache = [
            p
            for p in REPO_ROOT.rglob("*")
            if p.name == "__pycache__" or p.suffix == ".pyc"
        ]
        self.assertEqual(pycache, [], f"Found bytecode artifacts: {pycache}")

    def test_08_sha256sums_complete_and_valid(self) -> None:
        """Verify SHA256SUMS.txt matches every non-git repository file."""
        sums = VR.verify_sha256sums(REPO_ROOT)
        self.assertTrue(sums["passed"], f"SHA256SUMS mismatch: {sums}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
