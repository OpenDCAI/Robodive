#!/usr/bin/env python3
"""Unit tests for src/eval_libero_plus_pro.py (zero-oracle, stratified sampling, BDDL language parsing)."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval_libero_plus_pro as elpp


class TestLiberoPlusProEvaluator(unittest.TestCase):
    def test_parse_bddl_language_and_virtual_view_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "pick_bowl.bddl"
            p.write_text(
                "(define (problem LIBERO_Test)\n"
                "  (:language pick up the matte bowl and set it onto the dish)\n"
                ")\n",
                encoding="utf-8",
            )
            self.assertEqual(
                elpp.parse_bddl_language(str(p)),
                "pick up the matte bowl and set it onto the dish",
            )
            # Virtual LIBERO-Plus _view_..._initstate_... path resolves back to on-disk BDDL
            virtual = str(p).replace(".bddl", "_view_0_0_100_2_352_initstate_0.bddl")
            self.assertEqual(
                elpp.parse_bddl_language(virtual, fallback="stale view 0 0 100 initstate 0"),
                "pick up the matte bowl and set it onto the dish",
            )
            # Fallback cleans trailing numeric view/initstate tokens while preserving natural "in view" text
            self.assertEqual(
                elpp.parse_bddl_language(str(pathlib.Path(td) / "missing.bddl"), fallback="place cup in view on tray view 1 2 initstate 0"),
                "place cup in view on tray",
            )
            with self.assertRaises(ValueError):
                elpp.parse_bddl_language(str(pathlib.Path(td) / "missing.bddl"))

    def test_stratified_libero_plus_7_categories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tc = pathlib.Path(td) / "task_classification.json"
            data = {}
            name_maps = {}
            for s in elpp.LIBERO_SUITES:
                entries = []
                nmap = {}
                idx = 0
                for cat in elpp.LIBERO_PLUS_CATEGORIES:
                    for k in range(3):
                        tname = f"{s}_{cat.lower().replace(' ', '_')}_{k}"
                        entries.append({"id": idx + 1, "name": tname, "category": cat, "difficulty_level": (k % 4) + 1})
                        nmap[tname] = idx
                        idx += 1
                data[s] = entries
                name_maps[s] = nmap
            tc.write_text(json.dumps(data), encoding="utf-8")

            specs = elpp.build_libero_plus_tasks(
                tc,
                suites=elpp.LIBERO_SUITES,
                categories=elpp.LIBERO_PLUS_CATEGORIES,
                per_category=4,
                seed=0,
                suite_task_name_maps=name_maps,
            )
            self.assertEqual(len(specs), 28)
            cats = {}
            suites = {}
            for sp in specs:
                cats[sp.category] = cats.get(sp.category, 0) + 1
                suites[sp.suite_name] = suites.get(sp.suite_name, 0) + 1
            self.assertEqual(set(cats.keys()), set(elpp.LIBERO_PLUS_CATEGORIES))
            self.assertTrue(all(v == 4 for v in cats.values()))
            self.assertEqual(set(suites.keys()), set(elpp.LIBERO_SUITES))
            self.assertTrue(all(v == 7 for v in suites.values()))

    def test_build_libero_pro_tasks_pairs_bddl_and_init(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for s in ("libero_spatial", "libero_object"):
                for pert in elpp.LIBERO_PRO_PERTURBATIONS:
                    bdir = root / "bddl_files" / f"{s}_{pert}"
                    idir = root / "init_files" / f"{s}_{pert}"
                    bdir.mkdir(parents=True)
                    idir.mkdir(parents=True)
                    for k in range(3):
                        (bdir / f"task_{k}.bddl").write_text(
                            f"(:language perturbed {pert} instruction {k})\n", encoding="utf-8"
                        )
                        (idir / f"task_{k}.pruned_init").write_bytes(b"mock")
            specs = elpp.build_libero_pro_tasks(
                root,
                suites=("libero_spatial", "libero_object"),
                perturbations=elpp.LIBERO_PRO_PERTURBATIONS,
                per_suite_pert=2,
                seed=0,
            )
            self.assertEqual(len(specs), 16)
            self.assertTrue(all(sp.benchmark == "libero_pro" for sp in specs))
            self.assertTrue(all(sp.language_override.startswith("perturbed ") for sp in specs))

    def test_zero_oracle_enforced_and_report_aggregation(self) -> None:
        dummy_spec = elpp.EvalTaskSpec(
            benchmark="libero_plus",
            suite_name="libero_spatial",
            base_suite="libero_spatial",
            category="Camera Viewpoints",
            task_id=0,
            task_name="t0",
        )
        with self.assertRaises(ValueError):
            elpp._build_custom_bddl_env(dummy_spec, allow_sim_oracle=True)

        rows = [
            {
                "benchmark": "libero_plus",
                "suite": "libero_spatial",
                "base_suite": "libero_spatial",
                "category": "Camera Viewpoints",
                "env_success": True,
                "total_wall_s": 6.4,
                "total_turns": 1,
                "total_prompt_tokens": 2500,
                "prompt_cache_hit_ratio": 0.92,
                "fast_hz_avg": 58.0,
                "preview_rejections": 0,
                "watchdog_empty_grasp_count": 0,
                "watchdog_collision_count": 0,
            },
            {
                "benchmark": "libero_plus",
                "suite": "libero_object",
                "base_suite": "libero_object",
                "category": "Sensor Noise",
                "env_success": False,
                "total_wall_s": 14.2,
                "total_turns": 3,
                "total_prompt_tokens": 6000,
                "prompt_cache_hit_ratio": 0.65,
                "fast_hz_avg": 64.0,
                "preview_rejections": 0,
                "watchdog_empty_grasp_count": 1,
                "watchdog_collision_count": 0,
            },
        ]
        summary, md = elpp.aggregate_results(
            rows, benchmark="libero_plus", model="openai/gpt-6.2-astra", loop_mode="streaming_v4"
        )
        self.assertEqual(summary["overall"]["successes"], 1)
        self.assertEqual(summary["overall"]["n"], 2)
        self.assertIn("Camera Viewpoints", md)
        self.assertIn("Sensor Noise", md)

    def test_zero_leak_hygiene(self) -> None:
        # Ensure production scripts never hardcode internal cluster mounts, proxy URLs, or secrets
        forbidden_patterns = (
            r"/ytech" + r"_m2v",
            r"/m2v" + r"_intern",
            r"http://10\.\d+\.\d+\.\d+",
            r"sk-[A-Za-z0-9]{16,}",
            r"allow_sim_oracle\s*=\s*True",
        )
        leak_pat = re.compile("|".join(forbidden_patterns), re.I)
        for rel in ("src/eval_libero_plus_pro.py", "scripts/launch_libero_plus_pro.sh"):
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing deliverable: {rel}")
            self.assertIsNone(leak_pat.search(p.read_text(encoding="utf-8")), f"Forbidden pattern in {rel}")


if __name__ == "__main__":
    unittest.main()
