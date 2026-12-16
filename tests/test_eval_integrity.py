"""Evaluation-integrity tests for src/eval_libero.py (#449 B1/B2)."""
import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import eval_libero as E  # noqa: E402


def _args(**kw):
    base = dict(
        model="m-a", seed=42, perception_mode="visual_rgbd", loop_mode="streaming_v4",
        max_turns=8, max_tokens=1000, enable_midflight_hotswap=False,
        enable_rtc_handover=False, enable_proprio_stream_feed=False, no_stop_on_env_success=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _rec(suite, tid, init, ok, cfg, rev, cond="A2_skydive_rua_full"):
    pm = "raw_rgb" if cond == "A0_no_3d" else "visual_rgbd"
    return {
        "condition": cond, "suite": suite, "task_id": tid, "init_state_id": init,
        "perception_mode": pm, "allow_sim_oracle": False, "sim_oracle_allowed": False,
        "env_success": ok, "strict_finish_success": ok, "total_turns": 3, "total_wall_s": 10.0,
        "config_hash": cfg, "code_revision": rev, "turns": [],
    }


class TestEvalIntegrity(unittest.TestCase):
    def test_fingerprint_changes_with_model_seed_mode_flags(self):
        base = E.effective_config_fingerprint(_args())
        self.assertEqual(base, E.effective_config_fingerprint(_args()))
        for kw in (
            {"model": "m-b"}, {"seed": 7}, {"perception_mode": "oracle_sim"}, {"loop_mode": "async_3clock"},
            {"max_turns": 10}, {"enable_rtc_handover": True}, {"enable_proprio_stream_feed": True},
        ):
            self.assertNotEqual(base, E.effective_config_fingerprint(_args(**kw)), kw)

    def test_code_revision_is_measured_and_pin_mismatch_aborts(self):
        old = os.environ.get("SKYDIVE_RUN_CODE_REV")
        try:
            os.environ["SKYDIVE_RUN_CODE_REV"] = "pinned123"
            rev = E.compute_code_revision()          # env pin must NOT replace measuring
            self.assertNotEqual(rev, "pinned123")
            self.assertEqual(len(rev), 16)
            with self.assertRaises(SystemExit):
                E.assert_pinned_code_revision(rev)   # worker running other code than the pinned revision
            os.environ["SKYDIVE_RUN_CODE_REV"] = rev
            E.assert_pinned_code_revision(rev)
            closure = E._src_import_closure()
            for must in ("eval_libero.py", "harness_loop.py"):
                self.assertIn(must, closure)
        finally:
            if old is None:
                os.environ.pop("SKYDIVE_RUN_CODE_REV", None)
            else:
                os.environ["SKYDIVE_RUN_CODE_REV"] = old

    def test_errored_duplicate_and_malformed_records_are_failures_not_completed(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", i, 0) for i in range(5)]
        err = _rec("libero_spatial", 1, 0, False, "cfg", "rev")
        err["finish_status"] = "exception"
        err["total_wall_s"] = 999.0
        dup_a = _rec("libero_spatial", 2, 0, True, "cfg", "rev")
        dup_b = _rec("libero_spatial", 2, 0, False, "cfg", "rev")
        bad_type = _rec("libero_spatial", 3, 0, True, "cfg", "rev")
        bad_type["env_success"] = "false"   # string must never count as success
        ok0 = _rec("libero_spatial", 0, 0, True, "cfg", "rev")
        valid, ph, integ = E.reconcile_with_manifest([ok0, err, dup_a, dup_b, bad_type], [], expected, "cfg", "rev")
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(ph), 4)  # errored, duplicate, malformed, never-run
        self.assertEqual(integ["n_errored_episodes"], 1)
        self.assertEqual(integ["n_missing"], 1)
        self.assertEqual(len(integ["duplicate_records"]), 1)
        self.assertEqual(len(integ["malformed_outcome_records"]), 1)
        self.assertFalse(integ["ok"])
        agg = E.aggregate_records(valid + ph)
        self.assertEqual(agg["n_episodes"], 5)
        self.assertEqual(agg["env_success_count"], 1)
        self.assertAlmostEqual(agg["avg_wall_s"], 10.0, places=2)   # 999s error duration excluded

    def test_all_exception_sweep_is_not_ok(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", i, 0) for i in range(2)]
        recs = []
        for i in range(2):
            r = _rec("libero_spatial", i, 0, False, "cfg", "rev")
            r["finish_status"] = "exception"
            recs.append(r)
        valid, ph, integ = E.reconcile_with_manifest(recs, [], expected, "cfg", "rev", {0: 0})
        self.assertFalse(integ["ok"])
        self.assertEqual(len(valid), 0)

    def test_all_missing_condition_publishes_zero_over_n_report(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "episodes" / cond).mkdir(parents=True)
            expected = [(cond, "libero_spatial", i, 0) for i in range(3)]
            summary, valid, integ = E._reconciled_write(
                out, out / "episodes", run_meta={"mode": "benchmark"}, sys_start=None, sys_end=None,
                expected_keys=expected, cfg_fp="cfg", code_rev="rev", worker_rcs={}, final=True)
            s = summary["conditions"][cond]
            self.assertEqual((s["n_episodes"], s["env_success_count"]), (3, 0))
            self.assertIn("0/3", (out / "report.md").read_text())

    def test_progress_report_never_uses_final_filenames(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep = out / "episodes" / cond
            ep.mkdir(parents=True)
            (ep / "libero_spatial__task00__init00.json").write_text(
                json.dumps(_rec("libero_spatial", 0, 0, True, "cfg", "rev")))
            expected = [(cond, "libero_spatial", i, 0) for i in range(2)]
            E._reconciled_write(out, out / "episodes", run_meta={}, sys_start=None, sys_end=None,
                                expected_keys=expected, cfg_fp="cfg", code_rev="rev", worker_rcs={}, final=False)
            self.assertFalse((out / "summary.json").exists())
            self.assertFalse((out / "report.md").exists())
            self.assertTrue((out / "summary.partial.json").exists())
            E._reconciled_write(out, out / "episodes", run_meta={}, sys_start=None, sys_end=None,
                                expected_keys=expected, cfg_fp="cfg", code_rev="rev", worker_rcs={}, final=True)
            self.assertTrue((out / "summary.json").exists())
            self.assertFalse((out / "summary.partial.json").exists())

    def test_manifest_roundtrip_and_deleted_trial_is_detected(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep = out / "episodes" / cond
            ep.mkdir(parents=True)
            expected = [(cond, "libero_spatial", i, 0) for i in range(3)]
            E.write_run_manifest(out, expected, "cfg", "rev", {"model": "m"})
            for i in range(3):
                (ep / ("libero_spatial__task%02d__init00.json" % i)).write_text(
                    json.dumps(_rec("libero_spatial", i, 0, i != 2, "cfg", "rev")))
            m = E.load_run_manifest(out)
            self.assertEqual(m["scheduled"], expected)
            (ep / "libero_spatial__task02__init00.json").unlink()   # delete the failed trial
            summary, valid, integ = E._reconciled_write(
                out, out / "episodes", run_meta={}, sys_start=None, sys_end=None,
                expected_keys=m["scheduled"], cfg_fp=m["config_hash"], code_rev=m["code_revision"],
                worker_rcs={}, final=True)
            self.assertFalse(integ["ok"])
            self.assertAlmostEqual(summary["conditions"][cond]["env_success_rate"], 2 / 3, places=3)

    def test_missing_episode_counts_as_failure_in_scheduled_denominator(self):
        recs = [_rec("libero_spatial", i, 0, True, "c", "r") for i in range(3)]
        recs.append({"_missing_placeholder": True, "condition": "A2_skydive_rua_full",
                     "suite": "libero_spatial", "task_id": 3, "init_state_id": 0,
                     "env_success": False, "strict_finish_success": False})
        agg = E.aggregate_records(recs)
        self.assertEqual(agg["n_episodes"], 4)
        self.assertEqual(agg["scheduled_episodes"], 4)
        self.assertEqual(agg["completed_episodes"], 3)
        self.assertEqual(agg["missing_or_crashed_episodes"], 1)
        self.assertEqual(agg["env_success_count"], 3)
        self.assertAlmostEqual(agg["env_success_rate"], 0.75)
        ps = agg["per_suite"][0]
        self.assertEqual(ps["n_episodes"], 4)
        self.assertAlmostEqual(ps["env_success_rate"], 0.75)
        # latency stats must not be polluted by the placeholder (3 real eps x 10.0s)
        self.assertAlmostEqual(agg["avg_wall_s"], 10.0, places=2)

    def test_no_missing_is_backward_compatible(self):
        recs = [_rec("libero_spatial", i, 0, i % 2 == 0, "c", "r") for i in range(4)]
        agg = E.aggregate_records(recs)
        self.assertEqual(agg["n_episodes"], 4)
        self.assertEqual(agg["missing_or_crashed_episodes"], 0)
        self.assertAlmostEqual(agg["env_success_rate"], 0.5)

    def test_all_missing_does_not_crash(self):
        recs = [{"_missing_placeholder": True, "condition": "c", "suite": "s", "task_id": 0,
                 "init_state_id": 0, "env_success": False}]
        agg = E.aggregate_records(recs)
        self.assertEqual(agg["n_episodes"], 1)
        self.assertEqual(agg["env_success_rate"], 0.0)

    def test_reconcile_detects_missing_mismatch_foreign_unreadable_and_bad_rc(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", i, 0) for i in range(4)]
        recs = [
            _rec("libero_spatial", 0, 0, True, "cfg", "rev"),
            _rec("libero_spatial", 1, 0, True, "OTHER", "rev"),   # config mismatch -> failure
            _rec("libero_spatial", 2, 0, True, "cfg", "OLDREV"),  # code mismatch -> failure
            _rec("libero_object", 9, 0, True, "cfg", "rev"),      # foreign (not scheduled)
        ]
        valid, ph, integ = E.reconcile_with_manifest(recs, ["x.json: JSONDecodeError"], expected, "cfg", "rev", {3: 1})
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(ph), 3)  # tasks 1,2,3 -> failures
        self.assertFalse(integ["ok"])
        self.assertEqual(integ["n_failure_placeholders"], 3)
        self.assertEqual(len(integ["config_or_code_mismatched_records"]), 2)
        self.assertEqual(len(integ["foreign_records_not_in_manifest"]), 1)
        self.assertEqual(integ["unreadable_records"], ["x.json: JSONDecodeError"])
        self.assertEqual(integ["worker_nonzero_exit"], {3: 1})

    def test_reconcile_clean_run_is_ok(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", i, 0) for i in range(3)]
        recs = [_rec("libero_spatial", i, 0, True, "cfg", "rev") for i in range(3)]
        valid, ph, integ = E.reconcile_with_manifest(recs, [], expected, "cfg", "rev", {0: 0, 1: 0})
        self.assertTrue(integ["ok"])
        self.assertEqual((len(valid), len(ph)), (3, 0))

    def test_checked_loader_reports_unreadable_files(self):
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "episodes" / "c"
            ep.mkdir(parents=True)
            (ep / "good.json").write_text(json.dumps({"suite": "s", "task_id": 0}))
            (ep / "bad.json").write_text("{not json")
            (ep / "list.json").write_text("[1,2]")
            (ep / ".hidden.json.tmp").write_text("ignored")
            recs, unreadable = E.load_all_saved_records_checked(Path(td) / "episodes")
            self.assertEqual(len(recs), 1)
            self.assertEqual(len(unreadable), 2)

    def test_reconciled_write_final_counts_missing_in_headline(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep = out / "episodes" / cond
            ep.mkdir(parents=True)
            for i in range(3):
                (ep / ("libero_spatial__task%02d__init00.json" % i)).write_text(
                    json.dumps(_rec("libero_spatial", i, 0, True, "cfg", "rev")))
            expected = [(cond, "libero_spatial", i, 0) for i in range(4)]
            summary, valid, integ = E._reconciled_write(
                out, out / "episodes", run_meta={"mode": "benchmark"}, sys_start=None, sys_end=None,
                expected_keys=expected, cfg_fp="cfg", code_rev="rev", worker_rcs={0: 0}, final=True)
            self.assertFalse(integ["ok"])
            s = summary["conditions"][cond]
            self.assertEqual(s["n_episodes"], 4)
            self.assertAlmostEqual(s["env_success_rate"], 0.75)
            self.assertEqual(summary["run_meta"]["integrity"]["n_failure_placeholders"], 1)
            self.assertTrue((out / "summary.json").exists())


    def test_474_b2_runtime_closure_includes_tools_and_vision_server(self):
        files = E._src_import_closure()
        for req in ("eval_libero.py", "harness_loop.py", "vision_server.py", "vlm_tools.json", "prompts.py"):
            self.assertIn(req, files)

    def test_474_b3_duplicate_schedule_and_resume_manifest_validation(self):
        cond = "A2_skydive_rua_full"
        dup_sched = [(cond, "libero_spatial", 0, 0), (cond, "libero_spatial", 0, 0)]
        with self.assertRaises(ValueError):
            E._validate_unique_schedule(dup_sched)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep = out / "episodes"
            sched = [(cond, "libero_spatial", 0, 0), (cond, "libero_spatial", 1, 0)]
            E._prepare_or_validate_manifest(out, ep, sched, "cfg1", "rev1", {"model": "m"}, resume=False)
            # Mismatched schedule on --resume MUST refuse without overwriting run_manifest.json
            with self.assertRaises(SystemExit):
                E._prepare_or_validate_manifest(out, ep, sched[:1], "cfg1", "rev1", {"model": "m"}, resume=True)
            self.assertEqual(E.load_run_manifest(out)["scheduled"], sched)
            # Fresh non-resume clears stale pre-existing episode JSON
            stale = ep / cond / "libero_spatial__task00__init00.json"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_text("{}", encoding="utf-8")
            E._prepare_or_validate_manifest(out, ep, sched, "cfg2", "rev2", {"model": "m2"}, resume=False)
            self.assertFalse(stale.exists())

    def test_474_b4_per_task_denominators_matched_timing_and_report_labels(self):
        recs_a = [
            _rec("libero_spatial", 0, 0, True, "c", "r", cond="A0_single_move_legacy"),
            {"_missing_placeholder": True, "condition": "A0_single_move_legacy",
             "suite": "libero_spatial", "task_id": 1, "init_state_id": 0,
             "env_success": False, "strict_finish_success": False},
        ]
        recs_b = [
            _rec("libero_spatial", 0, 0, True, "c", "r", cond="A2_skydive_rua_full"),
            _rec("libero_spatial", 1, 0, True, "c", "r", cond="A2_skydive_rua_full"),
        ]
        recs_b[0]["total_wall_s"] = 5.0
        recs_b[1]["total_wall_s"] = 50.0  # must NOT enter matched timing since A0 missed task 1!
        with tempfile.TemporaryDirectory() as td:
            summary, md = E.build_summary_and_report(Path(td), recs_a + recs_b)
            # per_task includes missing task 1 as 0/1
            pt_a = {(t["suite"], t["task_id"]): t for t in summary["conditions"]["A0_single_move_legacy"]["per_task"]}
            self.assertIn(("libero_spatial", 1), pt_a)
            self.assertEqual(pt_a[("libero_spatial", 1)]["n_trials"], 1)
            self.assertEqual(pt_a[("libero_spatial", 1)]["env_success_count"], 0)
            # matched_ablation timing intersection uses strictly completed task 0 (10.0s vs 5.0s -> 2.0x)
            ma = summary["matched_ablation"]
            self.assertEqual(ma["common_episode_count"], 2)
            self.assertEqual(ma["common_completed_episode_count"], 1)
            self.assertAlmostEqual(ma["conditions"]["A2_skydive_rua_full"]["wall_speedup_vs_base"], 2.0, places=2)
            # Honest distinct column labels
            self.assertIn("Avg Wall Time (All) (s)", md)
            self.assertIn("Avg Completion Time (Successes Only) (s)", md)

    def test_474_b5_a0_no_3d_strips_query_3d_point_tool(self):
        cfg_no3d = E.build_ablation_config("A0_no_3d")
        cfg_3d = E.build_ablation_config("A2_skydive_rua_full")
        sample_tools = [
            {"type": "function", "function": {"name": "execute_trajectory"}},
            {"type": "function", "function": {"name": "query_3d_point"}},
            {"type": "function", "function": {"name": "finish_task"}},
        ]
        f_no3d = E._filter_tools_for_config(sample_tools, cfg_no3d)
        f_3d = E._filter_tools_for_config(sample_tools, cfg_3d)
        self.assertEqual([t["function"]["name"] for t in f_no3d], ["execute_trajectory", "finish_task"])
        self.assertEqual(len(f_3d), 3)

    def test_485_b1_matched_ablation_md_shows_timing_n_and_exact_operands(self):
        recs_a = [
            _rec("libero_spatial", 0, 0, True, "c", "r", cond="A0_single_move_legacy"),
            {"_missing_placeholder": True, "condition": "A0_single_move_legacy",
             "suite": "libero_spatial", "task_id": 1, "init_state_id": 0,
             "env_success": False, "strict_finish_success": False},
        ]
        recs_b = [
            _rec("libero_spatial", 0, 0, True, "c", "r", cond="A2_skydive_rua_full"),
            _rec("libero_spatial", 1, 0, True, "c", "r", cond="A2_skydive_rua_full"),
        ]
        recs_b[0]["total_wall_s"] = 5.0
        recs_b[1]["total_wall_s"] = 50.0
        with tempfile.TemporaryDirectory() as td:
            summary, md = E.build_summary_and_report(Path(td), recs_a + recs_b)
            self.assertIn("timing_n = 1", md)
            self.assertIn("**5.00s** (n=1)", md)
            self.assertIn("**2.00x**", md)

    def test_485_b2_unverified_banner_and_no_visual_rgbd_default(self):
        rec = _rec("libero_spatial", 0, 0, True, "c", "r")
        rec.pop("perception_mode", None)
        with tempfile.TemporaryDirectory() as td:
            summary, md = E.build_summary_and_report(
                Path(td), [rec], run_meta={"mode": "recompute", "UNVERIFIED_no_manifest": True}
            )
            self.assertEqual(summary["perception_modes"], ["missing"])
            self.assertIn("UNVERIFIED - NO MANIFEST", md)

    def test_485_b3_config_hash_includes_video_flags_and_vision_identity(self):
        base = E.effective_config_fingerprint(_args(), vision_identity={"model": "facebook/sam3", "dtype": "bfloat16"})
        diff_vid = E.effective_config_fingerprint(
            _args(save_videos=True), vision_identity={"model": "facebook/sam3", "dtype": "bfloat16"}
        )
        diff_vis = E.effective_config_fingerprint(
            _args(), vision_identity={"model": "facebook/sam3", "dtype": "float16"}
        )
        self.assertNotEqual(base, diff_vid)
        self.assertNotEqual(base, diff_vis)

    def test_485_b4_official_suite_step_caps_pinned_into_config(self):
        self.assertEqual(E.official_max_steps_for_suite("libero_spatial"), 220)
        self.assertEqual(E.official_max_steps_for_suite("libero_object"), 280)
        self.assertEqual(E.official_max_steps_for_suite("libero_goal"), 300)
        self.assertEqual(E.official_max_steps_for_suite("libero_10"), 520)
        cfg = E.build_ablation_config("A2_skydive_rua_full", max_sim_steps=E.official_max_steps_for_suite("libero_spatial"))
        self.assertEqual(cfg.max_sim_steps, 220)

    def test_504_b2_libero_90_all_and_unknown_suite_rejected(self):
        eps90 = E.parse_suite_specs("benchmark", "libero_90", "all", 1)
        self.assertEqual(len(eps90), 90)
        self.assertEqual(eps90[0], ("libero_90", 0, 0))
        self.assertEqual(eps90[-1], ("libero_90", 89, 0))
        eps90_spec = E.parse_suite_specs("benchmark", "libero_spatial", "auto", 1, suite_spec="libero_90:all")
        self.assertEqual(len(eps90_spec), 90)
        with self.assertRaises(ValueError):
            E.parse_suite_specs("benchmark", "libero_bogus", "all", 1)
        with self.assertRaises(ValueError):
            E.official_max_steps_for_suite("libero_bogus")
        with self.assertRaises(ValueError):
            E.parse_suite_specs("benchmark", "libero_spatial", "15", 1)

    def test_523_b1_rejects_contradictory_oracle_provenance_in_reconciliation(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", 0, 0), (cond, "libero_spatial", 1, 0), (cond, "libero_spatial", 2, 0)]
        r_good = _rec("libero_spatial", 0, 0, True, "cfg", "rev")
        r_good.update({"perception_mode": "visual_rgbd", "allow_sim_oracle": False, "sim_oracle_allowed": False})
        r_bad1 = _rec("libero_spatial", 1, 0, True, "cfg", "rev")
        r_bad1.update({"perception_mode": "oracle_sim", "allow_sim_oracle": True, "sim_oracle_allowed": False})
        r_bad2 = _rec("libero_spatial", 2, 0, True, "cfg", "rev")
        r_bad2.update({"perception_mode": "visual_rgbd", "allow_sim_oracle": True, "sim_oracle_allowed": True})
        valid, ph, integ = E.reconcile_with_manifest([r_good, r_bad1, r_bad2], [], expected, "cfg", "rev")
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(ph), 2)
        self.assertEqual(len(integ["malformed_outcome_records"]), 2)
        self.assertFalse(integ["ok"])
        self.assertIsNone(E._validate_oracle_provenance({"perception_mode": "oracle_sim", "allow_sim_oracle": True, "sim_oracle_allowed": True}))
        self.assertIsNotNone(E._validate_oracle_provenance({"perception_mode": "oracle_sim", "allow_sim_oracle": True, "sim_oracle_allowed": False}))

    def test_553_b1_missing_provenance_rejected_and_a0_raw_rgb_validated(self):
        cond = "A2_skydive_rua_full"
        expected = [(cond, "libero_spatial", 0, 0), (cond, "libero_spatial", 1, 0), ("A0_no_3d", "libero_spatial", 0, 0)]
        r_missing_pm = _rec("libero_spatial", 0, 0, True, "cfg", "rev", cond=cond)
        r_missing_pm.pop("perception_mode")
        r_missing_flag = _rec("libero_spatial", 1, 0, True, "cfg", "rev", cond=cond)
        r_missing_flag.pop("sim_oracle_allowed")
        r_a0_ok = _rec("libero_spatial", 0, 0, True, "cfg", "rev", cond="A0_no_3d")
        valid, ph, integ = E.reconcile_with_manifest(
            [r_missing_pm, r_missing_flag, r_a0_ok], [], expected, "cfg", "rev",
            expected_perception_mode="visual_rgbd",
        )
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["perception_mode"], "raw_rgb")
        self.assertEqual(len(ph), 2)
        self.assertEqual(len(integ["malformed_outcome_records"]), 2)
        self.assertFalse(integ["ok"])

    def test_553_finalization_preserves_worker_failures_and_detects_episode_tamper(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep = out / "episodes" / cond
            ep.mkdir(parents=True)
            ep_f = ep / "libero_spatial__task00__init00.json"
            ep_f.write_text(json.dumps(_rec("libero_spatial", 0, 0, True, "cfg", "rev")), encoding="utf-8")
            sched = [(cond, "libero_spatial", 0, 0)]
            mf_sha = E.compute_manifest_sha256(sched, "cfg", "rev", {"perception_mode": "visual_rgbd"})
            fin = E.write_run_finalization(
                out, out / "episodes", expected_keys=sched, cfg_fp="cfg", code_rev="rev",
                manifest_sha256=mf_sha, worker_rcs={0: 1}, integrity={"ok": False, "scheduled_episodes": 1, "completed_episodes": 1},
            )
            loaded = E.load_verified_run_finalization(
                out, out / "episodes", expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha,
            )
            self.assertEqual(loaded["worker_rcs"], {"0": 1})
            # 1-byte tamper of episode JSON must fail closed
            ep_f.write_text(ep_f.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                E.load_verified_run_finalization(
                    out, out / "episodes", expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha,
                )


    def test_573_b1_single_process_resume_and_none_digest_guard(self):
        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep_root = out / "episodes"
            ep_dir = ep_root / cond
            ep_dir.mkdir(parents=True)
            sched = [(cond, "libero_spatial", 0, 0), (cond, "libero_spatial", 1, 0)]
            (ep_dir / "libero_spatial__task00__init00.json").write_text(
                json.dumps(_rec("libero_spatial", 0, 0, True, "cfg", "rev")), encoding="utf-8"
            )
            mf_sha = E.compute_manifest_sha256(sched, "cfg", "rev", {"perception_mode": "visual_rgbd"})
            # Orphaned episode file without run_finalization.json MUST fail closed on --resume
            with self.assertRaises(FileNotFoundError):
                E._verify_resume_state(
                    out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha
                )
            # Finalize with task 0 present and task 1 absent (None digest)
            E.write_run_finalization(
                out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha,
                worker_rcs={0: 2}, integrity={"ok": False, "scheduled_episodes": 2, "completed_episodes": 1, "n_missing": 1},
            )
            fin = E._verify_resume_state(
                out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha
            )
            self.assertIsNotNone(fin)
            self.assertIsNone(fin["episode_digests"][f"{cond}/libero_spatial/t1/i0"])
            # Dropping an unexplained file into the previously None slot MUST fail closed!
            (ep_dir / "libero_spatial__task01__init00.json").write_text(
                json.dumps(_rec("libero_spatial", 1, 0, True, "cfg", "rev")), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                E._verify_resume_state(
                    out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha
                )

    def test_573_b2_canonical_only_loading_and_strict_recompute(self):
        import asyncio

        cond = "A2_skydive_rua_full"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            ep_root = out / "episodes"
            sub_dir = ep_root / cond / "nested_subdir"
            sub_dir.mkdir(parents=True)
            sched = [(cond, "libero_spatial", 0, 0)]
            # Record placed in a subdir MUST NOT be loaded as canonical scheduled record
            (sub_dir / "libero_spatial__task00__init00.json").write_text(
                json.dumps(_rec("libero_spatial", 0, 0, True, "cfg", "rev")), encoding="utf-8"
            )
            recs, unrd, unexp = E.load_canonical_records_checked(ep_root, sched)
            self.assertEqual(len(recs), 0)
            self.assertEqual(len(unexp), 1)
            valid, ph, integ = E.reconcile_with_manifest(
                recs, unrd, sched, "cfg", "rev", expected_perception_mode="visual_rgbd", unexpected_files=unexp
            )
            self.assertEqual(len(valid), 0)
            self.assertEqual(len(ph), 1)
            self.assertFalse(integ["ok"])
            self.assertEqual(len(integ["foreign_records_not_in_manifest"]), 1)

            # Clean canonical layout + manifest WITHOUT run_finalization.json -> --recompute-report MUST fail closed (FileNotFoundError)
            (sub_dir / "libero_spatial__task00__init00.json").unlink()
            sub_dir.rmdir()
            (ep_root / cond / "libero_spatial__task00__init00.json").write_text(
                json.dumps(_rec("libero_spatial", 0, 0, True, "cfg", "rev")), encoding="utf-8"
            )
            E.write_run_manifest(out, sched, "cfg", "rev", {"perception_mode": "visual_rgbd", "model": "m", "loop_mode": "streaming_v4"})
            rc_args = _args(output_dir=str(out), recompute_report=True, allow_unverified_recompute=False, gpus="0")
            with self.assertRaises(FileNotFoundError):
                asyncio.run(E.run_all(rc_args))
            self.assertFalse((out / "summary.json").exists())

            # Finalize with mismatched integrity_ok=False (while canonical ep is ok=True) -> MUST fail BEFORE writing summary.json!
            mf_sha = E.compute_manifest_sha256(sched, "cfg", "rev", {"perception_mode": "visual_rgbd", "model": "m", "loop_mode": "streaming_v4"})
            E.write_run_finalization(
                out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha,
                worker_rcs={0: 0}, integrity={"ok": False, "scheduled_episodes": 1, "completed_episodes": 0},
            )
            with self.assertRaises(ValueError):
                asyncio.run(E.run_all(rc_args))
            self.assertFalse((out / "summary.json").exists())

            # Finalize cleanly -> --recompute-report succeeds and writes summary.json!
            E.write_run_finalization(
                out, ep_root, expected_keys=sched, cfg_fp="cfg", code_rev="rev", manifest_sha256=mf_sha,
                worker_rcs={0: 0}, integrity={"ok": True, "scheduled_episodes": 1, "completed_episodes": 1, "n_failure_placeholders": 0, "n_errored_episodes": 0, "n_missing": 0, "unreadable_records": [], "config_or_code_mismatched_records": [], "duplicate_records": [], "malformed_outcome_records": [], "foreign_records_not_in_manifest": []},
            )
            summary = asyncio.run(E.run_all(rc_args))
            self.assertTrue((out / "summary.json").exists())
            self.assertEqual(summary["conditions"][cond]["env_success_count"], 1)

    def test_573_coordinator_lock_blocks_concurrent_holder(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with E._coordinator_lock(out):
                with self.assertRaises(RuntimeError):
                    with E._coordinator_lock(out):
                        pass
            # Released cleanly
            with E._coordinator_lock(out):
                pass


    def test_597_b1_unreachable_vision_health_fails_closed(self):
        # Unreachable HTTP /health MUST fail closed (RuntimeError), NEVER fall back to local_inprocess
        with self.assertRaises(RuntimeError):
            E.resolve_vision_identity_for_gpus(
                "visual_rgbd", [0], base_port=59991, explicit_url="http://127.0.0.1:59991", require_active_3d=True
            )
        # Pure A0_no_3d (require_active_3d=False) explicitly reports raw_rgb_no_3d
        ident = E.resolve_vision_identity_for_gpus(
            "visual_rgbd", [0], base_port=59991, explicit_url="http://127.0.0.1:59991", require_active_3d=False
        )
        self.assertEqual(ident, {"mode": "raw_rgb_no_3d"})
        self.assertFalse(E.conditions_require_active_3d(["A0_no_3d"]))
        self.assertTrue(E.conditions_require_active_3d(["A0_no_3d", "A2_skydive_rua_full"]))

    def test_597_b2_construct_env_fails_closed_on_missing_kwargs_reset_or_metadata(self):
        class MissingOracleEnv:
            def __init__(self, suite_name, task_id, init_state_id, seed):
                pass
            def reset(self, init_state_id=None):
                pass

        with self.assertRaises(TypeError):
            E._construct_env(MissingOracleEnv, "libero_spatial", 0, 1, 42, allow_sim_oracle=False)

        class MissingResetArgEnv:
            def __init__(self, suite_name, task_id, init_state_id, seed, allow_sim_oracle):
                self.suite_name = suite_name
                self.task_id = task_id
                self.init_state_idx = init_state_id
                self.seed_val = seed
                self.allow_sim_oracle = allow_sim_oracle
            def reset(self):
                pass

        with self.assertRaises(TypeError):
            E._construct_env(MissingResetArgEnv, "libero_spatial", 0, 1, 42, allow_sim_oracle=False)

        class LyingMetadataEnv:
            def __init__(self, suite_name, task_id, init_state_id, seed, allow_sim_oracle):
                self.suite_name = suite_name
                self.task_id = task_id + 1  # wrong task!
                self.init_state_idx = init_state_id
                self.seed_val = seed
                self.allow_sim_oracle = allow_sim_oracle
            def reset(self, init_state_id=None):
                pass

        with self.assertRaises(ValueError):
            E._construct_env(LyingMetadataEnv, "libero_spatial", 0, 1, 42, allow_sim_oracle=False)

        class HonestEnv:
            def __init__(self, suite_name, task_id, init_state_id, seed, allow_sim_oracle):
                self.suite_name = suite_name
                self.task_id = task_id
                self.init_state_idx = init_state_id
                self.seed_val = seed
                self.allow_sim_oracle = allow_sim_oracle
                self.reset_called_with = None
            def reset(self, init_state_id=None):
                self.reset_called_with = init_state_id
                self.init_state_idx = init_state_id

        env = E._construct_env(HonestEnv, "libero_spatial", 3, 2, 142, allow_sim_oracle=False)
        self.assertEqual(env.reset_called_with, 2)

    def test_597_scored_resume_disabled_and_fresh_dir_required(self):
        import asyncio

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with self.assertRaises(RuntimeError):
                asyncio.run(E.run_all(_args(output_dir=str(out), recompute_report=False, resume=True, gpus="0")))
            (out / "run_manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                asyncio.run(E.run_all(_args(output_dir=str(out), recompute_report=False, resume=False, gpus="0")))


    def test_613_b1_worker_manifest_binding_claims_and_write_once(self):
        cond = "A2_skydive_rua_full"
        sched = [(cond, "libero_spatial", 0, 0)]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            # Missing manifest MUST fail closed
            with self.assertRaises(FileNotFoundError):
                E._verify_worker_against_manifest(out, sched, "cfg1", "rev1")
            E.write_run_manifest(out, sched, "cfg1", "rev1", {"perception_mode": "visual_rgbd"})
            # Mismatched hash or unscheduled job MUST fail closed
            with self.assertRaises(ValueError):
                E._verify_worker_against_manifest(out, sched, "cfg_OTHER", "rev1")
            with self.assertRaises(ValueError):
                E._verify_worker_against_manifest(out, [(cond, "libero_spatial", 9, 0)], "cfg1", "rev1")
            # Matching manifest passes
            E._verify_worker_against_manifest(out, sched, "cfg1", "rev1")
            # Exclusive .claims/ lock blocks double-claim
            E._claim_trial_slot(out, sched[0])
            with self.assertRaises(FileExistsError):
                E._claim_trial_slot(out, sched[0])
            # Write-once refuses to overwrite existing canonical episode file
            ep_f = E.canonical_episode_path(out / "episodes", sched[0])
            E._write_episode_once(ep_f, json.dumps({"ok": True}))
            with self.assertRaises(FileExistsError):
                E._write_episode_once(ep_f, json.dumps({"ok": False}))

    def test_613_b2_report_renders_verified_vision_model_not_hardcoded_sam3(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rec = _rec("libero_spatial", 0, 0, True, "cfg", "rev")
            E.write_summary_and_report(
                out,
                [rec],
                run_meta={
                    "mode": "benchmark",
                    "loop_mode": "streaming_v4",
                    "vision_identity": {
                        "model": "custom-grounding-v2",
                        "vision_verification_mode": "server_code_and_weights_pinned",
                    },
                },
            )
            md = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("custom-grounding-v2", md)
            self.assertIn("server_code_and_weights_pinned", md)
            self.assertNotIn("+ SAM3 (", md)

if __name__ == "__main__":
    unittest.main()
