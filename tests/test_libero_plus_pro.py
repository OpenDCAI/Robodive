#!/usr/bin/env python3
"""Unit tests for src/eval_libero_plus_pro.py (zero-oracle, B7-B10 grading integrity, fog 480x640 fix)."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile
import types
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
            virtual = str(p).replace(".bddl", "_view_0_0_100_2_352_initstate_0.bddl")
            self.assertEqual(
                elpp.parse_bddl_language(virtual, fallback="stale view 0 0 100 initstate 0"),
                "pick up the matte bowl and set it onto the dish",
            )
            self.assertEqual(
                elpp.parse_bddl_language(
                    str(pathlib.Path(td) / "missing.bddl"),
                    fallback="place cup in view on tray view 1 2 initstate 0",
                ),
                "place cup in view on tray",
            )
            with self.assertRaises(ValueError):
                elpp.parse_bddl_language(str(pathlib.Path(td) / "missing.bddl"))

    def test_stratified_libero_plus_7_categories_and_b7_strict_unmatched(self) -> None:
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
            # B7: unmatched task in registry must raise ValueError, never drop silently
            bad_maps = {k: dict(v) for k, v in name_maps.items()}
            bad_maps["libero_spatial"].pop(next(iter(bad_maps["libero_spatial"])))
            with self.assertRaises(ValueError):
                elpp.build_libero_plus_tasks(
                    tc,
                    suites=elpp.LIBERO_SUITES,
                    categories=elpp.LIBERO_PLUS_CATEGORIES,
                    per_category=4,
                    seed=0,
                    suite_task_name_maps=bad_maps,
                )

    def test_build_libero_pro_tasks_b7_exact_stem_no_prefix_glob(self) -> None:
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
            self.assertTrue(all("__i00__" in sp.episode_slug for sp in specs))

            # B7: remove exact init and leave only a prefix-matching sibling -> MUST raise FileNotFoundError!
            (root / "init_files" / "libero_spatial_lan" / "task_0.pruned_init").unlink()
            (root / "init_files" / "libero_spatial_lan" / "task_0_wrong_other.pruned_init").write_bytes(b"wrong")
            with self.assertRaises(FileNotFoundError):
                elpp.build_libero_pro_tasks(
                    root,
                    suites=("libero_spatial",),
                    perturbations=("lan",),
                    per_suite_pert=3,
                    seed=0,
                )

    def test_b8_official_suite_horizons(self) -> None:
        self.assertEqual(elpp.resolve_official_max_steps("libero_spatial"), 220)
        self.assertEqual(elpp.resolve_official_max_steps("libero_object"), 280)
        self.assertEqual(elpp.resolve_official_max_steps("libero_goal"), 300)
        self.assertEqual(elpp.resolve_official_max_steps("libero_10"), 520)
        self.assertEqual(elpp.resolve_official_max_steps("libero_spatial", override=150), 150)

    def test_b9_b10_reconcile_scheduled_denominator_and_resume_hash_guard(self) -> None:
        specs = [
            elpp.EvalTaskSpec("libero_pro", "libero_spatial_lan", "libero_spatial", "lan", 0, "t0", 0),
            elpp.EvalTaskSpec("libero_pro", "libero_spatial_lan", "libero_spatial", "lan", 1, "t1", 0),
            elpp.EvalTaskSpec("libero_pro", "libero_object_lan", "libero_object", "lan", 2, "t2", 0),
            elpp.EvalTaskSpec("libero_pro", "libero_object_lan", "libero_object", "lan", 3, "t3", 0),
        ]
        cfg_h = elpp.compute_run_config_hash(
            benchmark="libero_pro", suites=("libero_spatial", "libero_object"),
            model="openai/gpt-6.2-astra", seed=0, loop_mode="streaming_v4", max_turns=8, max_episode_s=45.0,
        )
        cfg_h_ds = elpp.compute_run_config_hash(
            benchmark="libero_pro", suites=("libero_spatial", "libero_object"),
            model="deepseek/deepseek-v4.1-flash-1214", seed=0, loop_mode="streaming_v4", max_turns=8, max_episode_s=45.0,
        )
        self.assertNotEqual(cfg_h, cfg_h_ds)
        rev = elpp.compute_local_code_revision()

        with tempfile.TemporaryDirectory() as td:
            ep_dir = pathlib.Path(td)
            # t0: valid pass
            (ep_dir / f"{specs[0].episode_slug}.json").write_text(json.dumps({
                "episode_slug": specs[0].episode_slug, "category": "lan", "base_suite": "libero_spatial",
                "config_hash": cfg_h, "code_revision": rev, "env_success": True, "infra_error": False,
                "allow_sim_oracle": False, "sim_oracle_allowed": False, "perception_mode": "visual_rgbd",
                "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4", "init_state_idx": 0,
                "official_max_steps": 220, "effective_max_steps": 220,
                "finish_status": "end_after_macro", "total_wall_s": 6.0, "total_turns": 1, "total_sim_steps": 120, "env_sim_steps": 120, "task_id": 0,
            }), encoding="utf-8")
            # t1: infra exception -> counts as failure, excluded from timing, fails integrity!
            (ep_dir / f"{specs[1].episode_slug}.json").write_text(json.dumps({
                "episode_slug": specs[1].episode_slug, "category": "lan", "base_suite": "libero_spatial",
                "config_hash": cfg_h, "code_revision": rev, "env_success": False, "infra_error": True,
                "finish_status": "exception", "error": "boom", "total_wall_s": 99.0, "total_turns": 0, "total_sim_steps": 0, "task_id": 1,
            }), encoding="utf-8")
            # t2: mismatched config_hash -> rejected on reconcile AND resume!
            (ep_dir / f"{specs[2].episode_slug}.json").write_text(json.dumps({
                "episode_slug": specs[2].episode_slug, "category": "lan", "base_suite": "libero_object",
                "config_hash": cfg_h_ds, "code_revision": rev, "env_success": True, "infra_error": False,
                "finish_status": "end_after_macro", "total_wall_s": 5.0, "total_turns": 1, "total_sim_steps": 100, "task_id": 2,
            }), encoding="utf-8")
            # t3: missing!

            summary, md, ok = elpp.reconcile_and_aggregate(
                ep_dir, specs, benchmark="libero_pro", model="openai/gpt-6.2-astra",
                loop_mode="streaming_v4", expected_config_hash=cfg_h, expected_code_revision=rev,
            )
            self.assertFalse(ok)
            self.assertIn("INTEGRITY FAILURE", md)
            # Denominator is strictly 4 (scheduled), NOT 1 completed!
            self.assertEqual(summary["overall"]["scheduled"], 4)
            self.assertEqual(summary["overall"]["successes"], 1)
            self.assertAlmostEqual(summary["overall"]["cr"], 0.25, places=4)
            # Timing averages ONLY completed valid record (6.0s, NOT 99.0s exception!)
            self.assertAlmostEqual(summary["overall"]["avg_wall_s"], 6.0, places=2)
            # All-missing suite (libero_object: t2 mismatched, t3 missing) renders 0/2 cleanly without crash!
            self.assertEqual(summary["by_suite"]["libero_object"]["scheduled"], 2)
            self.assertEqual(summary["by_suite"]["libero_object"]["successes"], 0)
            self.assertEqual(summary["by_suite"]["libero_object"]["completed"], 0)

            # B10: resume MUST reject mismatched config_hash!
            with self.assertRaises(ValueError):
                elpp._validate_resume_record(
                    ep_dir / f"{specs[2].episode_slug}.json",
                    expected_slug=specs[2].episode_slug,
                    expected_config_hash=cfg_h,
                    expected_code_revision=rev,
                )
            # Resume treats every schema- & hash-valid record (completed or errored) as immutable (no hidden retry!)
            self.assertTrue(elpp._validate_resume_record(
                ep_dir / f"{specs[0].episode_slug}.json",
                expected_slug=specs[0].episode_slug,
                expected_config_hash=cfg_h,
                expected_code_revision=rev,
            ))
            self.assertTrue(elpp._validate_resume_record(
                ep_dir / f"{specs[1].episode_slug}.json",
                expected_slug=specs[1].episode_slug,
                expected_config_hash=cfg_h,
                expected_code_revision=rev,
            ))

    def test_467_and_568_sensor_noise_native_256_and_fail_closed(self) -> None:
        import sys
        import types
        import numpy as np

        def _fake_fog(pil_img, severity=1):
            arr = np.asarray(pil_img, dtype=np.float32)
            mask = np.ones((256, 256, 1), dtype=np.float32)
            return np.clip(arr * mask, 0, 255).astype(np.uint8)

        fake_ew = types.SimpleNamespace(
            motion_blur=_fake_fog,
            gaussian_blur=_fake_fog,
            zoom_blur=_fake_fog,
            fog=_fake_fog,
            glass_blur=_fake_fog,
        )
        fake_envs = types.ModuleType("libero.libero.envs")
        fake_envs.env_wrapper = fake_ew
        fake_libero_sub = types.ModuleType("libero.libero")
        fake_libero_sub.envs = fake_envs
        fake_libero_pkg = types.ModuleType("libero")
        fake_libero_pkg.libero = fake_libero_sub
        saved = {k: sys.modules.get(k) for k in ("libero", "libero.libero", "libero.libero.envs", "libero.libero.envs.env_wrapper")}
        try:
            sys.modules["libero"] = fake_libero_pkg
            sys.modules["libero.libero"] = fake_libero_sub
            sys.modules["libero.libero.envs"] = fake_envs
            sys.modules["libero.libero.envs.env_wrapper"] = fake_ew
            img_256 = np.full((256, 256, 3), 120, dtype=np.uint8)
            out_256 = elpp._apply_official_libero_plus_noise(img_256, noise_level=35)
            self.assertEqual(out_256.shape, (256, 256, 3))
            img_480 = np.full((480, 640, 3), 120, dtype=np.uint8)
            with self.assertRaises(ValueError):
                elpp._apply_official_libero_plus_noise(img_480, noise_level=35)
            for bad_lvl in (0, 51):
                with self.assertRaises(ValueError):
                    elpp._apply_official_libero_plus_noise(img_256, noise_level=bad_lvl)
            fake_env_bad = types.SimpleNamespace(_env=types.SimpleNamespace(noise=0), agentview_w=256, agentview_h=256)
            with self.assertRaises(RuntimeError):
                elpp._attach_libero_plus_sensor_noise_guard(fake_env_bad, expected_category="Sensor Noise")
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
    def test_zero_oracle_enforced_and_zero_leak_hygiene(self) -> None:
        dummy_spec = elpp.EvalTaskSpec("libero_plus", "libero_spatial", "libero_spatial", "Camera Viewpoints", 0, "t0")
        with self.assertRaises(ValueError):
            elpp._build_custom_bddl_env(dummy_spec, allow_sim_oracle=True)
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


    def test_480_no_enlarge_horizon_unknown_cat_and_no_body_names(self) -> None:
        # B2: cannot enlarge official suite cap
        with self.assertRaises(ValueError):
            elpp.resolve_official_max_steps("libero_spatial", override=500)
        # Can tighten below official cap
        self.assertEqual(elpp.resolve_official_max_steps("libero_spatial", override=180), 180)
        # A1: zero body_names enumeration in eval_libero_plus_pro.py
        ep_src = (REPO_ROOT / "src" / "eval_libero_plus_pro.py").read_text(encoding="utf-8")
        self.assertNotIn("body_names", ep_src)
        self.assertIn("_geom_aabb_cache", ep_src)
        # A2/A3/A4/B3: libero_env.py uses encoder-only scratch MjData FK & propagates check_success errors
        le_src = (REPO_ROOT / "src" / "libero_env.py").read_text(encoding="utf-8")
        self.assertIn("def _run_encoder_fk_locked(", le_src)
        self.assertNotIn("controller.ee_ori_mat", le_src)
        self.assertNotIn('get_camera_extrinsic_matrix(self.sim, "robot0_eye_in_hand")', le_src)
        # B4: unknown category rejected
        with tempfile.TemporaryDirectory() as td:
            tc = pathlib.Path(td) / "tc.json"
            tc.write_text(json.dumps({"libero_spatial": [{"id": 1, "name": "t0", "category": "Sensor Noise"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                elpp.build_libero_plus_tasks(tc, suites=("libero_spatial",), categories=("Nonexistent Cat",), per_category=1)


    def test_499_b2_b3_over_horizon_and_holding_object_hint(self) -> None:
        # B3: libero_env.py uses holding_object_hint (NOT holding_hint!)
        le_src = (REPO_ROOT / "src" / "libero_env.py").read_text(encoding="utf-8")
        self.assertNotIn("holding_hint=", le_src)
        self.assertIn("holding_object_hint=", le_src)

        # B2: record exceeding official_max_steps or missing finish_status fails _is_valid_completed_record
        sp = elpp.EvalTaskSpec("libero_pro", "libero_spatial_lan", "libero_spatial", "lan", 0, "t0", 0)
        good = {
            "episode_slug": sp.episode_slug, "category": "lan", "base_suite": "libero_spatial",
            "task_id": 0, "init_state_idx": 0, "env_success": True, "infra_error": False,
            "allow_sim_oracle": False, "sim_oracle_allowed": False, "perception_mode": "visual_rgbd",
            "finish_status": "success", "total_sim_steps": 220, "env_sim_steps": 220, "total_wall_s": 8.0, "total_turns": 2, "official_max_steps": 220, "effective_max_steps": 220,
        }
        self.assertTrue(elpp._is_valid_completed_record(good, sp))
        over_cap = dict(good, total_sim_steps=221)
        self.assertFalse(elpp._is_valid_completed_record(over_cap, sp))
        empty_fs = dict(good, finish_status="")
        self.assertFalse(elpp._is_valid_completed_record(empty_fs, sp))
        wrong_cat = dict(good, category="swap")
        self.assertFalse(elpp._is_valid_completed_record(wrong_cat, sp))


    def test_515_b1_b2_effective_cap_single_adjudication_and_unknown_suite(self) -> None:
        # M1: unknown suite raises ValueError (never silently defaults to 600!)
        with self.assertRaises(ValueError):
            elpp.resolve_official_max_steps("unknown_suite")

        # B2: Over-cap episode with env_success=True & missing official_max_steps MUST contribute 0 successes!
        sp_tight = elpp.EvalTaskSpec(
            "libero_pro", "libero_spatial_lan", "libero_spatial", "lan", 0, "t0", 0, effective_max_steps=150
        )
        sp_ok = elpp.EvalTaskSpec(
            "libero_pro", "libero_spatial_lan", "libero_spatial", "lan", 1, "t1", 0, effective_max_steps=150
        )
        cfg_h = "deadbeef12345678"
        rev = "abcdef0123456789"
        with tempfile.TemporaryDirectory() as td:
            ep_dir = pathlib.Path(td)
            # t0 ran 180 steps (> tighter effective_max_steps=150!) and omitted official_max_steps -> MUST BE 0 SUCCESSES!
            (ep_dir / f"{sp_tight.episode_slug}.json").write_text(json.dumps({
                "episode_slug": sp_tight.episode_slug, "category": "lan", "base_suite": "libero_spatial",
                "task_id": 0, "config_hash": cfg_h, "code_revision": rev, "env_success": True,
                "infra_error": False, "finish_status": "success", "total_wall_s": 5.0, "total_turns": 1,
                "total_sim_steps": 180,
            }), encoding="utf-8")
            # t1 has malformed task_id ("bad") -> counts as failed slot without raising!
            (ep_dir / f"{sp_ok.episode_slug}.json").write_text(json.dumps({
                "episode_slug": sp_ok.episode_slug, "category": "lan", "base_suite": "libero_spatial", "allow_sim_oracle": False, "sim_oracle_allowed": False, "perception_mode": "visual_rgbd", "model": "openai/gpt-6.2-astra", "loop_mode": "streaming_v4", "init_state_idx": 0, "official_max_steps": 150, "effective_max_steps": 150,
                "task_id": "bad_int", "config_hash": cfg_h, "code_revision": rev, "env_success": True,
                "infra_error": False, "finish_status": "success", "total_wall_s": 5.0, "total_turns": 1,
                "total_sim_steps": 100,
            }), encoding="utf-8")
            summary, md, ok = elpp.reconcile_and_aggregate(
                ep_dir, [sp_tight, sp_ok], benchmark="libero_pro", model="openai/gpt-6.2-astra",
                loop_mode="streaming_v4", expected_config_hash=cfg_h, expected_code_revision=rev,
            )
            self.assertFalse(ok)
            self.assertEqual(summary["overall"]["scheduled"], 2)
            self.assertEqual(summary["overall"]["successes"], 0)
            self.assertEqual(summary["overall"]["completed"], 0)
            self.assertEqual(summary["by_suite"]["libero_spatial"]["successes"], 0)
            self.assertEqual(summary["by_category"]["lan"]["successes"], 0)
            self.assertEqual(len(summary["integrity"]["invalid_type_files"]), 1)



    def test_519_manifest_zero_leak_relative_paths(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            root_d = Path(td) / "host_secret_mount" / "libero_pro_ds"
            bf = root_d / "bddl_files" / "libero_spatial_lan" / "task0.bddl"
            inf = root_d / "init_files" / "libero_spatial_lan" / "task0.pruned_init"
            bf.parent.mkdir(parents=True, exist_ok=True)
            inf.parent.mkdir(parents=True, exist_ok=True)
            bf.write_text("(:language pick up the bowl)", encoding="utf-8")
            inf.write_bytes(b"INIT_BYTES")
            sp = elpp._stamp_spec_assets_and_cap(
                elpp.EvalTaskSpec(
                    benchmark="libero_pro",
                    suite_name="libero_spatial_lan",
                    base_suite="libero_spatial",
                    category="lan",
                    task_id=0,
                    task_name="task0",
                    bddl_path=str(bf),
                    init_path=str(inf),
                )
            )
            ser = elpp._serialize_spec_for_manifest(sp, pro_root=root_d)
            self.assertFalse(ser["bddl_path"].startswith("/"))
            self.assertFalse(ser["init_path"].startswith("/"))
            self.assertNotIn("host_secret_mount", ser["bddl_path"])
            self.assertNotIn("host_secret_mount", ser["init_path"])
            self.assertEqual(ser["bddl_path"], "bddl_files/libero_spatial_lan/task0.bddl")
            self.assertEqual(ser["init_path"], "init_files/libero_spatial_lan/task0.pruned_init")
            resolved = elpp._resolve_manifest_spec_paths(elpp.EvalTaskSpec(**ser), pro_root=root_d)
            self.assertEqual(Path(resolved.bddl_path).resolve(), bf.resolve())
            self.assertEqual(Path(resolved.init_path).resolve(), inf.resolve())
            self.assertEqual(elpp._sha256_file_if_present(resolved.bddl_path, is_bddl=True), sp.bddl_sha256)
            self.assertEqual(elpp._sha256_file_if_present(resolved.init_path, is_bddl=False), sp.init_sha256)



    def test_550_b1_b2_b3_strict_assets_pro_init_and_reconcile(self):
        import tempfile
        from pathlib import Path

        # B1: missing BDDL or init file raises FileNotFoundError (never returns "")
        with self.assertRaises(FileNotFoundError):
            elpp._sha256_required_file("", is_bddl=True)
        with self.assertRaises(FileNotFoundError):
            elpp._sha256_required_file("/nonexistent/missing.bddl", is_bddl=True)

        # B2: LIBERO-Pro base-suite init fallback allowed ONLY for 'lan', FORBIDDEN for 'object'/'swap'/'task'
        with tempfile.TemporaryDirectory() as td:
            root_d = Path(td)
            bddl_f = root_d / "bddl_files" / "libero_spatial_object" / "t0.bddl"
            bddl_f.parent.mkdir(parents=True, exist_ok=True)
            bddl_f.write_text("(:language pick up bowl)", encoding="utf-8")
            base_init = root_d / "init_files" / "libero_spatial" / "t0.pruned_init"
            base_init.parent.mkdir(parents=True, exist_ok=True)
            base_init.write_bytes(b"BASE_INIT")
            sub_init_obj = root_d / "init_files" / "libero_spatial_object"
            sub_init_obj.mkdir(parents=True, exist_ok=True)

            # 'lan' MAY share base init with explicit init_source="official_shared_base_init"
            ip_lan, src_lan = elpp._resolve_exact_pro_init_file(
                bddl_f, sub_init_obj, root_d / "init_files", "libero_spatial", perturbation="lan"
            )
            self.assertEqual(ip_lan, base_init)
            self.assertEqual(src_lan, "official_shared_base_init")

            # 'object' / 'swap' / 'task' MUST fail closed when perturbation init is missing!
            for bad_pert in ("object", "swap", "task"):
                with self.assertRaises(FileNotFoundError):
                    elpp._resolve_exact_pro_init_file(
                        bddl_f, sub_init_obj, root_d / "init_files", "libero_spatial", perturbation=bad_pert
                    )

        # B3: _is_valid_completed_record rejects allow_sim_oracle=True, wrong perception_mode, wrong init_state_idx/model/loop_mode
        sp = elpp.EvalTaskSpec(
            benchmark="libero_pro",
            suite_name="libero_spatial_lan",
            base_suite="libero_spatial",
            category="lan",
            task_id=0,
            task_name="t0",
            init_state_idx=0,
            effective_max_steps=220,
        )
        good_rec = {
            "episode_slug": sp.episode_slug,
            "env_success": True,
            "infra_error": False,
            "error": None,
            "allow_sim_oracle": False,
            "sim_oracle_allowed": False,
            "perception_mode": "visual_rgbd",
            "finish_status": "end_after_macro",
            "total_sim_steps": 120,
            "env_sim_steps": 120,
            "total_wall_s": 10.5,
            "total_turns": 2,
            "official_max_steps": 220,
            "effective_max_steps": 220,
            "category": "lan",
            "base_suite": "libero_spatial",
            "task_id": 0,
            "init_state_idx": 0,
            "model": "openai/gpt-6.2-astra",
            "loop_mode": "async_3clock",
        }
        self.assertTrue(
            elpp._is_valid_completed_record(
                good_rec, sp, expected_model="openai/gpt-6.2-astra", expected_loop_mode="async_3clock"
            )
        )
        for bad_patch in (
            {"allow_sim_oracle": True},
            {"sim_oracle_allowed": True},
            {"perception_mode": "oracle_sim"},
            {"init_state_idx": 1},
            {"model": "other-model"},
            {"loop_mode": "streaming_v4"},
            {"effective_max_steps": 600},
        ):
            bad_rec = dict(good_rec, **bad_patch)
            self.assertFalse(
                elpp._is_valid_completed_record(
                    bad_rec, sp, expected_model="openai/gpt-6.2-astra", expected_loop_mode="async_3clock"
                ),
                f"Expected rejection for {bad_patch}",
            )



    def test_567_568_virtual_init_and_variant_attestation(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root_d = pathlib.Path(td)
            base_init = root_d / "libero_spatial" / "pick_up_bowl.pruned_init"
            base_init.parent.mkdir(parents=True, exist_ok=True)
            base_init.write_bytes(b"LP_BASE_INIT")
            virt_view = root_d / "libero_spatial" / "pick_up_bowl_view_322_0_100_0_0_initstate_0.pruned_init"
            resolved = elpp.resolve_libero_plus_init_path(str(virt_view))
            self.assertEqual(resolved, base_init)
            self.assertEqual(
                elpp._sha256_required_file(str(virt_view), is_libero_plus_init=True),
                elpp._sha256_required_file(str(base_init), is_libero_plus_init=True),
            )
            bddl_base = root_d / "bddl" / "pick_up_bowl.bddl"
            bddl_base.parent.mkdir(parents=True, exist_ok=True)
            bddl_base.write_text("(:language pick up bowl)", encoding="utf-8")
            sp_a = elpp.EvalTaskSpec(
                benchmark="libero_plus", suite_name="libero_spatial", base_suite="libero_spatial",
                category="Camera Viewpoints", task_id=1, task_name="pick_up_bowl_view_1",
                bddl_path=str(bddl_base), init_path=str(virt_view),
                raw_bddl_file="pick_up_bowl_view_1.bddl",
                raw_init_states_file="pick_up_bowl_view_1.pruned_init",
            )
            sp_b = elpp.EvalTaskSpec(
                benchmark="libero_plus", suite_name="libero_spatial", base_suite="libero_spatial",
                category="Camera Viewpoints", task_id=1, task_name="pick_up_bowl_view_1",
                bddl_path=str(bddl_base), init_path=str(virt_view),
                raw_bddl_file="pick_up_bowl_view_2.bddl",
                raw_init_states_file="pick_up_bowl_view_2.pruned_init",
            )
            self.assertNotEqual(
                elpp.compute_specs_fingerprint([sp_a]),
                elpp.compute_specs_fingerprint([sp_b]),
            )



    def test_590_b1_b2_no_resume_fresh_dir_vision_attest_and_env_steps(self) -> None:
        import types
        import tempfile

        # B1: Scored --resume is strictly forbidden in both coordinator and worker
        with tempfile.TemporaryDirectory() as td:
            args_resume = types.SimpleNamespace(resume=True, output_dir=td, worker_manifest=str(pathlib.Path(td) / "m.json"))
            with self.assertRaises(RuntimeError):
                elpp._run_coordinator(args_resume)
            with self.assertRaises(RuntimeError):
                elpp._run_worker(args_resume)

            # Non-empty output_dir (pre-existing manifest.json) fails closed with FileExistsError
            (pathlib.Path(td) / "manifest.json").write_text("{}", encoding="utf-8")
            args_fresh = types.SimpleNamespace(resume=False, output_dir=td)
            with self.assertRaises(FileExistsError):
                elpp._run_coordinator(args_fresh)

        # B2: config_hash changes when vision_identity_sha256 changes
        h1 = elpp.compute_run_config_hash(
            benchmark="libero_pro", suites=("libero_spatial",), model="m", seed=0,
            loop_mode="async_3clock", max_turns=8, max_episode_s=150.0,
            vision_identity_sha256="a" * 64,
        )
        h2 = elpp.compute_run_config_hash(
            benchmark="libero_pro", suites=("libero_spatial",), model="m", seed=0,
            loop_mode="async_3clock", max_turns=8, max_episode_s=150.0,
            vision_identity_sha256="b" * 64,
        )
        self.assertNotEqual(h1, h2)

        # Med: env_sim_steps != total_sim_steps or missing env_sim_steps or wrong vision_identity_sha256 rejected
        sp = elpp.EvalTaskSpec(
            benchmark="libero_pro", suite_name="libero_spatial_lan", base_suite="libero_spatial",
            category="lan", task_id=0, task_name="t0", init_state_idx=0, effective_max_steps=220,
        )
        ok_rec = {
            "episode_slug": sp.episode_slug, "env_success": True, "infra_error": False, "error": None,
            "allow_sim_oracle": False, "sim_oracle_allowed": False, "perception_mode": "visual_rgbd",
            "finish_status": "end_after_macro", "total_sim_steps": 100, "env_sim_steps": 100,
            "total_wall_s": 8.5, "total_turns": 2, "official_max_steps": 220, "effective_max_steps": 220,
            "category": "lan", "base_suite": "libero_spatial", "task_id": 0, "init_state_idx": 0,
            "model": "m", "loop_mode": "async_3clock", "vision_identity_sha256": "a" * 64,
        }
        self.assertTrue(
            elpp._is_valid_completed_record(
                ok_rec, sp, expected_model="m", expected_loop_mode="async_3clock",
                expected_vision_identity_sha256="a" * 64,
            )
        )
        self.assertFalse(elpp._is_valid_completed_record(dict(ok_rec, env_sim_steps=101), sp))
        bad_no_env = dict(ok_rec)
        bad_no_env.pop("env_sim_steps")
        self.assertFalse(elpp._is_valid_completed_record(bad_no_env, sp))
        self.assertFalse(
            elpp._is_valid_completed_record(
                dict(ok_rec, vision_identity_sha256="c" * 64), sp, expected_vision_identity_sha256="a" * 64
            )
        )



    def test_595_598_pep420_namespace_libero_and_launcher_isolation(self) -> None:
        import sys
        import types
        import tempfile

        # #595: _probe_upstream_libero_rev handles PEP-420 namespace package (libero.__file__ is None)
        with tempfile.TemporaryDirectory() as td:
            pkg_d = pathlib.Path(td) / "libero"
            assets_d = pathlib.Path(td) / "assets"
            pkg_d.mkdir(parents=True, exist_ok=True)
            assets_d.mkdir(parents=True, exist_ok=True)
            (pkg_d / "task.py").write_text("X = 1\n", encoding="utf-8")
            (assets_d / "dummy.xml").write_text("<a/>", encoding="utf-8")
            fake_sub = types.ModuleType("libero.libero")
            fake_sub.get_libero_path = lambda k: str(assets_d)
            fake_ns = types.ModuleType("libero")
            fake_ns.__file__ = None
            fake_ns.__path__ = [str(pkg_d)]
            fake_ns.libero = fake_sub
            saved = {k: sys.modules.get(k) for k in ("libero", "libero.libero")}
            try:
                sys.modules["libero"] = fake_ns
                sys.modules["libero.libero"] = fake_sub
                rev1 = elpp._probe_upstream_libero_rev(require=True)
                self.assertEqual(len(rev1), 16)
                (pkg_d / "task.py").write_text("X = 2\n", encoding="utf-8")
                rev2 = elpp._probe_upstream_libero_rev(require=True)
                self.assertNotEqual(rev1, rev2)
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

        # #598 B1: scripts/launch_libero_plus_pro.sh forbids Pro fallback to LIBERO-Plus repo/config
        sh_src = (REPO_ROOT / "scripts" / "launch_libero_plus_pro.sh").read_text(encoding="utf-8")
        self.assertIn("refusing fallback to LIBERO-Plus repo", sh_src)
        self.assertIn("refusing fallback to LIBERO-Plus config", sh_src)



    def test_609_b1_b2_assets_mesh_hash_repo_match_and_duplicate_flag(self) -> None:
        import subprocess
        import sys
        import types
        import tempfile

        # B1+B2: _probe_upstream_libero_rev hashes ALL asset meshes/textures AND rejects wrong expected_repo!
        with tempfile.TemporaryDirectory() as td:
            repo_d = pathlib.Path(td) / "pro_repo"
            pkg_d = repo_d / "libero"
            other_d = pathlib.Path(td) / "wrong_repo"
            assets_d = pathlib.Path(td) / "assets"
            (pkg_d / "libero").mkdir(parents=True, exist_ok=True)
            other_d.mkdir(parents=True, exist_ok=True)
            assets_d.mkdir(parents=True, exist_ok=True)
            (pkg_d / "task.py").write_text("X = 1\n", encoding="utf-8")
            mesh_f = assets_d / "bowl.stl"
            mesh_f.write_bytes(b"MESH_V1")

            fake_sub = types.ModuleType("libero.libero")
            fake_sub.get_libero_path = lambda k: str(assets_d)
            fake_ns = types.ModuleType("libero")
            fake_ns.__file__ = None
            fake_ns.__path__ = [str(pkg_d)]
            fake_ns.libero = fake_sub

            saved = {k: sys.modules.get(k) for k in ("libero", "libero.libero")}
            try:
                sys.modules["libero"] = fake_ns
                sys.modules["libero.libero"] = fake_sub
                rev1 = elpp._probe_upstream_libero_rev(require=True, benchmark="libero_pro", expected_repo=str(repo_d))
                mesh_f.write_bytes(b"MESH_V2")
                rev2 = elpp._probe_upstream_libero_rev(require=True, benchmark="libero_pro", expected_repo=str(repo_d))
                self.assertNotEqual(rev1, rev2)
                # Wrong expected_repo MUST fail closed!
                with self.assertRaises(RuntimeError):
                    elpp._probe_upstream_libero_rev(require=True, benchmark="libero_pro", expected_repo=str(other_d))
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

        # B1: scripts/launch_libero_plus_pro.sh rejects repeated --benchmark flags & puts ACTIVE_LIBERO_REPO first!
        sh_path = REPO_ROOT / "scripts" / "launch_libero_plus_pro.sh"
        sh_src = sh_path.read_text(encoding="utf-8")
        self.assertIn('EXTRA_PY="${EXTRA_PY}:${LIBERO_PLUS_EXTRA_SITE}"', sh_src)
        proc = subprocess.run(
            ["bash", str(sh_path), "--benchmark", "libero_plus", "--benchmark", "libero_pro"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Repeated --benchmark", proc.stderr)


if __name__ == "__main__":
    unittest.main()

