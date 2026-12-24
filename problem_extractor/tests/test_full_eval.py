"""full_eval: split-size rule, skip-if-exists, refusals, device. The heavy steps are mocked."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from problem_extractor import full_eval as fe
from reid_eval.common import read_json
from reid_eval.synthetic import make_fake_dataset

REPO = Path(__file__).resolve().parents[2]


def ctx(tmp: Path, val_frac=0.2, **kw) -> fe.Ctx:
    cfg = {"out_dir": str(tmp / "out"), "overwrite": True, "window_frames": 60}
    return fe.Ctx(cfg, tmp / "cfg.yaml", "mod:fn", "m", "letterbox", 8, "cpu", val_frac, tmp / "out", tmp / "work", **kw)


DIGEST = hashlib.sha256().hexdigest()   # meta_digest of a track set without videos: what a finished report records in its config.yaml
GATES = {"gate_radius_px": 100.0, "gate_road_m": 3.0, "gate_road_speed_mps": 40.0, "meta_sha256": DIGEST}
RECOVERY = {"meta_sha256": DIGEST, "post_frames": 10, "history_window": 60, "parts": 3, "per_part": 2, "queries": "involved", "gate_m": 3.0, "gate_speed_mps": 40.0,
            "sheets": True, "max_sheets": None, "lambdas": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], "dist_scale_px": 100.0, "distance_factor": True,
            "correctability": True}
TEMPORAL = {"meta_sha256": DIGEST, "max_lag": 60, "t_step": 1, "gate_m": 3.0, "gate_speed_mps": 40.0, "d_bin_edges": [1.0, 2.0, 5.0, 10.0, 20.0]}


def touch(path: Path, text="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class SplitRuleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def split_sizes(self, n_videos, val_frac):
        c = ctx(self.tmp / f"{n_videos}_{val_frac}", val_frac)
        make_fake_dataset(c.track_set, n_videos=n_videos, tracklets=(4, 5), crops=(6, 9), windows_paths=False)
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            skipped, msg = fe.step_split(c)
        s = read_json(c.split_path)
        self.assertFalse(skipped)
        self.assertEqual(set(s["validation"]) & set(s["test"]), set())
        return len(s["validation"]), len(s["test"])

    def test_every_eligible_video_is_used(self):
        self.assertEqual(self.split_sizes(6, 0.2), (1, 5))     # round(1.2) = 1
        n_val, n_test = self.split_sizes(10, 0.2)              # the kit keeps whole sites: 2 asked, up to 3 may result
        self.assertIn(n_val, (2, 3))
        self.assertEqual(n_val + n_test, 10)
        self.assertEqual(self.split_sizes(2, 0.2), (1, 1))     # at least one validation video
        self.assertEqual(self.split_sizes(3, 0.9), (2, 1))     # test keeps one video

    def test_fewer_than_two_eligible_videos_stops_with_the_reasons(self):
        c = ctx(self.tmp)
        make_fake_dataset(c.track_set, n_videos=3, tracklets=(1, 1), crops=(3, 3), windows_paths=False)
        with self.assertRaises(SystemExit) as e:
            fe.step_split(c)
        msg = str(e.exception)
        self.assertIn("0 eligible video(s) of 3", msg)
        self.assertIn("vid000: only 1 tracklets with >= 2 crops", msg)
        self.assertIn("vid002", msg)
        self.assertFalse(c.split_path.exists())

    def test_holdout_videos_are_in_neither_set(self):
        make_fake_dataset(self.tmp / "out" / "track_set", n_videos=6, tracklets=(4, 5), crops=(6, 9), windows_paths=False)
        lst = self.tmp / "train_videos.txt"
        lst.write_text("# used for training\nvid001\n\nvid004  # same site\n")
        c = ctx(self.tmp, holdout_videos=lst)
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            skipped, msg = fe.step_split(c)
        s = read_json(c.split_path)
        self.assertEqual(set(s["validation"]) | set(s["test"]), {"vid000", "vid002", "vid003", "vid005"})
        self.assertEqual(s["holdout"], ["vid001", "vid004"])
        self.assertIn("2 held out", msg)
        self.assertTrue(fe.step_split(c)[0])  # the same list again is fine
        lst.write_text("vid000\n")
        with self.assertRaisesRegex(SystemExit, "frozen"):
            fe.step_split(c)
        lst.write_text("vid999\n")
        with self.assertRaisesRegex(SystemExit, "not in the track set"):
            fe.step_split(ctx(self.tmp, holdout_videos=lst).__class__(**{**c.__dict__, "work": self.tmp / "work2"}))

    def test_split_needs_the_track_set(self):
        with self.assertRaisesRegex(SystemExit, "run the 'tracks' step first"):
            fe.step_split(ctx(self.tmp))


class SkipTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.c = ctx(self.tmp)

    def test_every_step_skips_when_its_output_exists(self):
        c = self.c
        touch(c.out / "problems" / "summary.json")
        touch(c.track_set / "summary.json")
        touch(c.split_path, json.dumps({"version": "v1"}))
        touch(c.templates / c.label / "manifest.json")
        touch(c.results / c.label / "v1__all_methods" / "report.md", "x")
        touch(c.events / "report.md", "x")
        touch(c.events / "config.yaml", yaml.safe_dump(GATES))
        touch(c.temporal / "report.md", "x")
        touch(c.temporal / "config.yaml", yaml.safe_dump(TEMPORAL))
        touch(c.recovery / "report.md", "x")
        touch(c.recovery / "config.yaml", yaml.safe_dump(RECOVERY))
        before = sorted(p for p in self.tmp.rglob("*") if p.is_file())
        names = ("run_problems", "run_tracks", "export_templates", "run_all")
        with contextlib.ExitStack() as st:
            mocks = [st.enter_context(mock.patch.object(fe, n)) for n in names]
            mocks.append(st.enter_context(mock.patch.object(fe.make_split, "main")))
            mocks.append(st.enter_context(mock.patch.object(fe.event_eval, "run")))
            mocks.append(st.enter_context(mock.patch.object(fe.temporal_eval, "run")))
            mocks.append(st.enter_context(mock.patch.object(fe.recovery_eval, "run")))
            mocks.append(st.enter_context(mock.patch.object(fe, "build_model_comparison")))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                fe.run(c, list(fe.STEPS))
        for m in mocks:
            m.assert_not_called()
        lines = [l for l in out.getvalue().splitlines() if l.startswith("[")]
        self.assertEqual([l.split("]")[0] for l in lines], [f"[{s}" for s in fe.STEPS])
        self.assertTrue(all("skipped: " in l and "exists" in l for l in lines), lines)
        self.assertEqual(before, sorted(p for p in self.tmp.rglob("*") if p.is_file()))  # nothing created or changed
        self.assertIn("comparison report:", out.getvalue())
        self.assertIn("event sheets:", out.getvalue())
        self.assertIn("temporal report:", out.getvalue())
        self.assertIn(f"recovery report:    {c.recovery / 'report.md'}", out.getvalue())
        self.assertIn(f"recovery sheets:    {c.recovery / 'sheets'}/<video>/index.md", out.getvalue())

    def test_steps_run_in_order_and_only_the_selected_ones(self):
        calls = []
        with contextlib.ExitStack() as st:
            for s in fe.STEPS:
                st.enter_context(mock.patch.object(fe, f"step_{s}", lambda c, s=s: (calls.append(s), (False, "ok"))[1]))
            with contextlib.redirect_stdout(io.StringIO()):
                fe.run(self.c, ["events", "problems", "split"])
        self.assertEqual(calls, ["problems", "split", "events"])

    def test_track_set_is_resumed_never_rebuilt_over_existing_files(self):
        seen = {}
        fake = {"videos": {}, "n_tracks": 0, "n_crops": 0, "errors": {}, "event_check": None}
        with mock.patch.object(fe, "run_tracks", lambda cfg: seen.update(cfg) or fake):
            fe.step_tracks(self.c)           # the config says overwrite: true
        self.assertIs(seen["overwrite"], False)
        self.assertIs(seen["resume"], True)

    def test_unfinished_track_set_is_not_skipped(self):
        touch(self.c.track_set / "videos" / "1" / "meta.json")      # no summary.json: a run did not finish
        fake = {"videos": {}, "n_tracks": 0, "n_crops": 0, "errors": {}, "event_check": None}
        with mock.patch.object(fe, "run_tracks", return_value=fake) as m:
            skipped, _ = fe.step_tracks(self.c)
        self.assertFalse(skipped)
        m.assert_called_once()

    def test_problems_dir_of_the_config_is_used_and_never_written(self):
        pdir = self.tmp / "my_problems"
        self.c.cfg["problems_dir"] = str(pdir)
        with mock.patch.object(fe, "run_problems") as m:
            with self.assertRaisesRegex(SystemExit, "has no <id>/problems.json"):
                fe.step_problems(self.c)
            touch(pdir / "787" / "problems.json", "[]")
            skipped, msg = fe.step_problems(self.c)
        m.assert_not_called()
        self.assertTrue(skipped)
        self.assertIn("my_problems", msg)

    def old_track_set(self):
        touch(self.c.track_set / "summary.json")
        touch(self.c.track_set / "videos" / "787" / "meta.json", json.dumps({"video_id": "787"}))     # no problems_version

    def test_old_track_set_is_refused_with_the_refresh_command(self):
        self.old_track_set()
        with self.assertRaises(SystemExit) as cm:
            fe.run(self.c, ["events"])
        msg = str(cm.exception)
        self.assertIn("python -m problem_extractor.track_dataset --config <config.yaml> --refresh-events", msg)
        self.assertIn("python -m problem_extractor --config <config.yaml> --dry_run", msg)
        self.assertIn("787", msg)
        self.assertIn("templates", msg)

    def test_refresh_events_flag_refreshes_the_old_track_set_then_runs_the_steps(self):
        self.old_track_set()
        self.c.refresh_events = True
        summary = {"event_check": {"swap": {"n": 9, "label_change": 8, "no_change": 1, "unlabelled": 0, "no_check": 0, "no_change_ids": ["787_swap_3"]},
                                   "switch": {"n": 5, "same_gt": 4, "different_gt": 1, "unlabelled": 0, "no_check": 0}}}
        out = io.StringIO()
        with mock.patch.object(fe, "refresh_events", return_value=summary) as m, mock.patch.object(fe, "check_problems_current") as chk, \
                contextlib.redirect_stdout(out):
            fe.run(self.c, [])
        m.assert_called_once_with(self.c.cfg)
        chk.assert_called_once()
        self.assertIn("swap events: 9, label change confirmed: 8, no change: 1, unlabelled: 0", out.getvalue())
        self.assertIn("swaps without label change at T: 787_swap_3", out.getvalue())

    def test_finished_reports_of_a_changed_track_set_are_refused(self):
        c = self.c
        touch(c.templates / c.label / "manifest.json")
        for step, folder, cfg in (("events", c.events, GATES), ("temporal", c.temporal, TEMPORAL), ("recovery", c.recovery, RECOVERY)):
            touch(folder / "report.md", "x")
            touch(folder / "config.yaml", yaml.safe_dump(cfg))
            self.assertTrue(getattr(fe, f"step_{step}")(c)[0], step)                      # unchanged track set: skipped
        touch(c.track_set / "videos" / "787" / "meta.json", json.dumps({"video_id": "787"}))   # a refresh rewrites meta.json
        for step, folder in (("events", c.events), ("temporal", c.temporal), ("recovery", c.recovery)):
            with self.assertRaisesRegex(SystemExit, rf"{step}: track set changed since this report.*delete {folder} and rerun"):
                getattr(fe, f"step_{step}")(c)

    def test_finished_report_without_a_digest_is_refused(self):
        c = self.c
        touch(c.templates / c.label / "manifest.json")
        for step, folder, cfg in (("events", c.events, GATES), ("temporal", c.temporal, TEMPORAL), ("recovery", c.recovery, RECOVERY)):
            touch(folder / "report.md", "x")
            touch(folder / "config.yaml", yaml.safe_dump({k: v for k, v in cfg.items() if k != "meta_sha256"}))
            with self.assertRaisesRegex(SystemExit, rf"{step}: track set changed since this report.*no meta_sha256.*delete {folder}"):
                getattr(fe, f"step_{step}")(c)

    def test_refresh_lists_the_old_report_folders_to_delete(self):
        self.c.refresh_events = True
        touch(self.c.track_set / "summary.json")
        touch(self.c.events / "report.md", "x")
        touch(self.c.recovery / "report.md", "x")
        out = io.StringIO()
        with mock.patch.object(fe, "refresh_events", return_value={}), mock.patch.object(fe, "check_problems_current"), \
                mock.patch.object(fe, "stale_videos", return_value=["787"]), contextlib.redirect_stdout(out):
            fe.run(self.c, [])
        line = next(l for l in out.getvalue().splitlines() if "now delete the old events / temporal / recovery folders of every model" in l)
        self.assertIn(str(self.c.events), line)
        self.assertIn(str(self.c.recovery), line)
        self.assertNotIn(str(self.c.temporal), line)

    def test_refresh_events_without_a_track_set_stops(self):
        self.c.refresh_events = True
        with self.assertRaisesRegex(SystemExit, "no finished track set"):
            fe.run(self.c, [])

    def test_old_problems_json_is_refused_by_the_problems_step(self):
        old = {"problem_id": "787_swap_1", "type": "swap", "frame": 5, "hypo_ids": [1], "gt_ids": [1], "boxes": []}
        touch(self.c.out / "problems" / "summary.json")
        touch(self.c.out / "problems" / "787" / "problems.json", json.dumps([old]))
        with self.assertRaisesRegex(SystemExit, "not problems_version 2.*--dry_run"):
            fe.step_problems(self.c)
        touch(self.c.out / "problems" / "787" / "problems.json", json.dumps([{**old, "problems_version": 2, "last_old_frame": 4}]))
        self.assertTrue(fe.step_problems(self.c)[0])

    def test_tracks_step_prints_the_event_counts(self):
        ec = {"swap": {"n": 9, "label_change": 9, "no_change": 0, "unlabelled": 0, "no_check": 0, "no_change_ids": []},
              "switch": {"n": 5, "same_gt": 4, "different_gt": 1, "unlabelled": 0, "no_check": 0}}
        fake = {"videos": {}, "n_tracks": 0, "n_crops": 0, "errors": {}, "event_check": ec}
        with mock.patch.object(fe, "run_tracks", return_value=fake):
            _, msg = fe.step_tracks(self.c)
        self.assertIn("swap events: 9, label change confirmed: 9, no change: 0, unlabelled: 0", msg)
        touch(self.c.track_set / "summary.json", json.dumps(fake))      # skipped: the counts come from summary.json
        skipped, msg = fe.step_tracks(self.c)
        self.assertTrue(skipped)
        self.assertIn("swap events: 9, label change confirmed: 9", msg)

    def test_a_second_model_in_the_same_work_dir_is_exported_and_evaluated(self):
        a, b = self.c, ctx(self.tmp)
        b.model_name = "other"
        touch(a.split_path, json.dumps({"version": "v1"}))
        touch(a.templates / a.label / "manifest.json")
        touch(a.results / a.label / "v1__all_methods" / "report.md", "x")
        touch(a.events / "report.md", "x")
        touch(a.events / "config.yaml", yaml.safe_dump(GATES))
        touch(a.temporal / "report.md", "x")
        touch(a.temporal / "config.yaml", yaml.safe_dump(TEMPORAL))
        touch(a.recovery / "report.md", "x")
        touch(a.recovery / "config.yaml", yaml.safe_dump(RECOVERY))
        touch(a.track_set / "summary.json")
        with mock.patch.object(fe, "export_templates", lambda *a: touch(b.templates / "other__letterbox" / "manifest.json")) as exp, mock.patch.object(fe, "load_callable"), \
                mock.patch.object(fe, "run_all", return_value={"results": {"other__letterbox": 1}}) as ra, \
                mock.patch.object(fe, "build_model_comparison", return_value="cmp.md") as cmp_, \
                mock.patch.object(fe.temporal_eval, "run", return_value={}) as tp, mock.patch.object(fe.temporal_eval, "headline", return_value="h"), \
                mock.patch.object(fe.recovery_eval, "run", return_value={}) as rc, mock.patch.object(fe.recovery_eval, "headline", return_value="h"), \
                mock.patch.object(fe.event_eval, "run", return_value={"n_problems": 0, "overall": {
                    "n_queries": 0, "n_scored": 0, "settings": {"none": {"top1_mean": None, "auc": None},
                                                    "motion_road": {"top1_mean": None}}}}) as ev:
            self.assertEqual([fe.step_split(b)[0], fe.step_templates(b)[0], fe.step_eval(b)[0], fe.step_events(b)[0], fe.step_temporal(b)[0],
                              fe.step_recovery(b)[0]], [True, False, False, False, False, False])          # split is shared; the rest is per model
            self.assertTrue(fe.step_eval(a)[0])                     # the first model stays skipped
        self.assertEqual(ra.call_args.kwargs["models"], ["other"])
        self.assertEqual(ra.call_args.args[1], b.templates / "other__letterbox")
        cmp_.assert_called_once_with(b.results, "v1")
        self.assertEqual(ev.call_args.args[2], b.events)
        self.assertNotEqual(a.events, b.events)
        self.assertEqual(tp.call_args.args[2], b.temporal)
        self.assertNotEqual(a.temporal, b.temporal)
        self.assertTrue(fe.step_temporal(a)[0])
        self.assertEqual(rc.call_args.args[2], b.recovery)
        self.assertNotEqual(a.recovery, b.recovery)
        self.assertTrue(fe.step_recovery(a)[0])

    def test_events_get_the_gate_options_and_print_the_minus_own_headline(self):
        self.c.gate_radius_px, self.c.gate_road_m, self.c.gate_road_speed_mps = 50.0, 5.0, 20.0
        touch(self.c.templates / self.c.label / "manifest.json")
        res = {"n_problems": 3, "overall": {"n_queries": 4, "n_scored": 2, "settings": {
            "none": {"top1_mean": 0.5, "auc": 0.9}, "motion_road": {"top1_mean": 0.25}}}}
        with mock.patch.object(fe.event_eval, "run", return_value=res) as ev:
            skipped, msg = fe.step_events(self.c)
        self.assertEqual(ev.call_args.args[3:5], (50.0, 5.0))
        self.assertEqual(ev.call_args.kwargs, {"gate_road_speed": 20.0})
        self.assertIn("scope=minus_own", msg)
        self.assertFalse(skipped)

    def test_events_folder_with_other_gate_options_stops_instead_of_showing_the_old_report(self):
        touch(self.c.templates / self.c.label / "manifest.json")
        touch(self.c.events / "report.md", "old")
        touch(self.c.events / "config.yaml", yaml.safe_dump({**GATES, "gate_road_m": 10.0}))
        with mock.patch.object(fe.event_eval, "run") as ev:
            self.c.gate_road_m = 10.0
            self.assertTrue(fe.step_events(self.c)[0])               # same options: skipped
            self.c.gate_road_m = 5.0
            with self.assertRaisesRegex(SystemExit, r"gate_road_m': \(10.0, 5.0\).*new --work.*event_eval standalone"):
                fe.step_events(self.c)
        ev.assert_not_called()

    def test_temporal_gets_the_options_and_prints_the_headline(self):
        self.c.max_lag, self.c.t_step, self.c.gate_road_m, self.c.gate_road_speed_mps = 30, 2, 5.0, 20.0
        touch(self.c.templates / self.c.label / "manifest.json")
        with mock.patch.object(fe.temporal_eval, "run", return_value={}) as tp, \
                mock.patch.object(fe.temporal_eval, "headline", return_value="cross_track auc_lag1=0.9"):
            skipped, msg = fe.step_temporal(self.c)
        self.assertEqual(tp.call_args.args[2], self.c.temporal)
        self.assertEqual(tp.call_args.kwargs, {"max_lag": 30, "t_step": 2, "gate_m": 5.0, "gate_speed": 20.0,
                                            "d_bins": (1.0, 2.0, 5.0, 10.0, 20.0)})
        self.assertIn("cross_track auc_lag1=0.9", msg)
        self.assertFalse(skipped)

    def test_temporal_folder_with_other_options_stops(self):
        touch(self.c.templates / self.c.label / "manifest.json")
        touch(self.c.temporal / "report.md", "old")
        touch(self.c.temporal / "config.yaml", yaml.safe_dump({**TEMPORAL, "max_lag": 30}))
        with mock.patch.object(fe.temporal_eval, "run") as tp:
            self.c.max_lag = 30
            self.assertTrue(fe.step_temporal(self.c)[0])
            self.c.max_lag = 60
            with self.assertRaisesRegex(SystemExit, r"max_lag': \(30, 60\).*new --work.*temporal_eval standalone"):
                fe.step_temporal(self.c)
            self.c.max_lag, self.c.d_bins = 30, (1, 4)                  # the d-bins are part of the resume check
            with self.assertRaisesRegex(SystemExit, r"d_bin_edges': \(\[1.0, 2.0, 5.0, 10.0, 20.0\], \[1.0, 4.0\]\)"):
                fe.step_temporal(self.c)
        tp.assert_not_called()

    def test_temporal_problems_only_has_its_own_folder_marker_and_option_check(self):
        c = self.c
        c.temporal_problems_only = True
        self.assertEqual(c.temporal, c.work / "temporal_problems" / c.label)
        c.cfg["videos_dir"], c.cfg["annotation_dir"] = str(self.tmp / "vids"), str(self.tmp / "ann")
        self.assertNotEqual(c.temporal, c.work / "temporal" / c.label)
        touch(c.templates / c.label / "manifest.json")
        touch(c.work / "temporal" / c.label / "report.md", "the all-frames report: not the marker of this mode")
        res = {"by_type": {}}
        with mock.patch.object(fe.temporal_eval, "run", return_value=res) as tp, \
                mock.patch.object(fe.temporal_eval, "headline", return_value="swap cross_track auc_lag1=0.9; switch cross_track auc_lag1=0.8"):
            skipped, msg = fe.step_temporal(c)
        self.assertFalse(skipped)
        self.assertEqual(tp.call_args.args[2], c.temporal)
        self.assertEqual(tp.call_args.kwargs["problems_only"], True)
        self.assertEqual(tp.call_args.kwargs["queries"], "involved")
        self.assertEqual((tp.call_args.kwargs["videos_dir"], tp.call_args.kwargs["annotation_dir"]),
                         ((self.tmp / "vids").resolve(), (self.tmp / "ann").resolve()))        # the sheets get the context panel sources
        self.assertIn("swap cross_track auc_lag1=0.9; switch cross_track", msg)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(fe, "check_out_dir"), mock.patch.object(fe, "STEPS", ()):
            fe.run(c, [])
        self.assertIn(f"lag sheets:         {c.temporal / 'sheets'}/<video>/index.md", out.getvalue())
        # an existing report is skipped when the options match (t_step is not compared), refused when queries or other options differ
        opts = {**TEMPORAL, "problems_only": True, "queries": "involved", "sheets": True, "sheet_queries": 6, "max_sheets": None}
        del opts["t_step"]
        touch(c.temporal / "report.md", "x")
        touch(c.temporal / "config.yaml", yaml.safe_dump({**opts, "t_step": None}))
        with mock.patch.object(fe.temporal_eval, "run") as tp:
            c.t_step = 5
            self.assertTrue(fe.step_temporal(c)[0])
            c.temporal_queries = "all"
            with self.assertRaisesRegex(SystemExit, r"queries': \('involved', 'all'\).*new --work.*temporal_eval standalone"):
                fe.step_temporal(c)
            c.temporal_queries, c.temporal_max_sheets = "involved", 5                              # sheet options are part of the check
            with self.assertRaisesRegex(SystemExit, r"max_sheets': \(None, 5\)"):
                fe.step_temporal(c)
            c.temporal_max_sheets, c.max_lag = None, 30
            with self.assertRaisesRegex(SystemExit, r"max_lag': \(60, 30\)"):
                fe.step_temporal(c)
        tp.assert_not_called()

    def test_temporal_problems_flags_on_the_command_line(self):
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                fe.main(["--config", "c.yaml", "--encoder", "m:f", "--model-name", "m", "--work", str(self.tmp / "w"),
                         "--temporal-queries", "all"])
        self.assertIn("need --temporal-problems-only", err.getvalue())
        seen = {}
        with mock.patch.object(fe, "load_config", return_value={"out_dir": str(self.tmp / "o")}), \
                mock.patch.object(fe, "run", lambda c, steps: seen.update(po=c.temporal_problems_only, q=c.temporal_queries)):
            fe.main(["--config", "c.yaml", "--encoder", "m:f", "--model-name", "m", "--work", str(self.tmp / "w"),
                     "--temporal-problems-only", "--temporal-queries", "all"])
        self.assertEqual(seen, {"po": True, "q": "all"})

    def test_later_steps_name_the_missing_earlier_step(self):
        for step, msg in (("templates", "'split'"), ("eval", "'split'"), ("events", "'templates'"), ("temporal", "'templates'"), ("recovery", "'templates'")):
            with self.assertRaisesRegex(SystemExit, msg):
                getattr(fe, f"step_{step}")(self.c)


class RecoveryStepTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.c = ctx(self.tmp)
        touch(self.c.templates / self.c.label / "manifest.json")

    def test_options_gate_dirs_and_headline(self):
        c = self.c
        c.cfg.update(videos_dir=str(self.tmp / "v"), annotation_dir=str(self.tmp / "a"))
        c.recovery_post_frames, c.recovery_history_window, c.recovery_parts, c.recovery_per_part = 5, 30, 2, 3
        c.recovery_queries, c.recovery_sheets, c.recovery_max_sheets, c.gate_road_m, c.gate_road_speed_mps = "all", False, 4, 5.0, 20.0
        self.assertEqual(c.recovery, c.work / "recovery" / c.label)
        with mock.patch.object(fe.recovery_eval, "run", return_value={}) as rc, \
                mock.patch.object(fe.recovery_eval, "headline", return_value="tracker_acc=0.1 reid_top1=0.7 corrected=5 harmed=1 net=+4 n_scored=9"):
            skipped, msg = fe.step_recovery(c)
        self.assertEqual(rc.call_args.args[2], c.recovery)
        k = rc.call_args.kwargs
        self.assertEqual((k["post_frames"], k["history_window"], k["parts"], k["per_part"], k["queries"]), (5, 30, 2, 3, "all"))
        self.assertEqual((k["gate_m"], k["gate_speed"], k["sheets"], k["max_sheets"]), (5.0, 20.0, False, 4))
        self.assertEqual((k["videos_dir"], k["annotation_dir"]), (self.tmp.joinpath("v").resolve(), self.tmp.joinpath("a").resolve()))
        self.assertEqual((k["lambdas"], k["dist_scale_px"], k["distance_factor"], k["make_correctability"]),
                         ((0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), 100.0, True, True))
        self.assertFalse(skipped)
        self.assertEqual(msg, f"tracker_acc=0.1 reid_top1=0.7 corrected=5 harmed=1 net=+4 n_scored=9 -> {c.recovery}")

    def test_folder_with_other_options_stops(self):
        c = self.c
        touch(c.recovery / "report.md", "old")
        touch(c.recovery / "config.yaml", yaml.safe_dump({**RECOVERY, "parts": 5}))
        with mock.patch.object(fe.recovery_eval, "run") as rc:
            with self.assertRaisesRegex(SystemExit, r"parts': \(5, 3\).*new --work.*recovery_eval standalone"):
                fe.step_recovery(c)
            touch(c.recovery / "config.yaml", yaml.safe_dump(RECOVERY))
            self.assertTrue(fe.step_recovery(c)[0])
            c.recovery_queries = "all"
            with self.assertRaisesRegex(SystemExit, r"queries': \('involved', 'all'\)"):
                fe.step_recovery(c)
            c.recovery_queries, c.gate_road_m = "involved", 4.0                                    # the gate is part of the check
            with self.assertRaisesRegex(SystemExit, r"gate_m': \(3.0, 4.0\)"):
                fe.step_recovery(c)
            c.gate_road_m = 3.0                                                                    # so are the distance factor and the correctability
            for attr, value, pattern in (("recovery_lambdas", (0.0, 1.0), r"lambdas"), ("recovery_dist_scale_px", 50.0, r"dist_scale_px': \(100.0, 50.0\)"),
                                         ("recovery_distance_factor", False, r"distance_factor': \(True, False\)"),
                                         ("recovery_correctability", False, r"correctability': \(True, False\)"),
                                         ("recovery_direction", "history_query", r"direction': \('post_query', 'history_query'\)"),
                                         ("recovery_direction", "both", r"direction': \('post_query', 'both'\)")):
                old = getattr(c, attr)
                setattr(c, attr, value)
                with self.assertRaisesRegex(SystemExit, pattern):
                    fe.step_recovery(c)
                setattr(c, attr, old)
        rc.assert_not_called()
        self.assertEqual((c.recovery / "report.md").read_text(), "old")
        touch(c.recovery / "config.yaml", yaml.safe_dump({**RECOVERY, "direction": "both"}))        # a folder written with the direction is compared too
        c.recovery_direction = "both"
        with mock.patch.object(fe.recovery_eval, "run") as rc:
            self.assertTrue(fe.step_recovery(c)[0])
            c.recovery_direction = "post_query"
            with self.assertRaisesRegex(SystemExit, r"direction': \('both', 'post_query'\)"):
                fe.step_recovery(c)
        rc.assert_not_called()

    def test_direction_is_passed_to_the_evaluation(self):
        self.c.recovery_direction = "history_query"
        with mock.patch.object(fe.recovery_eval, "run", return_value={}) as rc, mock.patch.object(fe.recovery_eval, "headline", return_value="h"):
            fe.step_recovery(self.c)
        self.assertEqual(rc.call_args.kwargs["direction"], "history_query")

    def test_command_line_options(self):
        tmp = self.tmp
        (tmp / "cfg.yaml").write_text(yaml.safe_dump({"eval_all": "/x", "out_dir": str(tmp / "out"), "tracking_dir": "/y"}))
        base = ["--config", str(tmp / "cfg.yaml"), "--encoder", "a.py:f", "--model-name", "m", "--work", str(tmp / "w")]
        seen = {}
        with mock.patch.object(fe, "run", lambda c, steps: seen.update(c=c, steps=steps)):
            fe.main(base)
            d = seen["c"]
            self.assertEqual((d.recovery_post_frames, d.recovery_history_window, d.recovery_parts, d.recovery_per_part, d.recovery_queries,
                              d.recovery_sheets, d.recovery_max_sheets), (10, 60, 3, 2, "involved", True, None))
            self.assertEqual((d.recovery_lambdas, d.recovery_dist_scale_px, d.recovery_distance_factor, d.recovery_correctability),
                             ((0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), 100.0, True, True))
            self.assertEqual(d.recovery_direction, "post_query")
            fe.main(base + ["--recovery-post-frames", "5", "--recovery-history-window", "30", "--recovery-parts", "2", "--recovery-per-part", "1",
                            "--recovery-queries", "all", "--recovery-no-sheets", "--recovery-max-sheets", "7", "--steps", "recovery"])
            d = seen["c"]
            self.assertEqual((d.recovery_post_frames, d.recovery_history_window, d.recovery_parts, d.recovery_per_part, d.recovery_queries,
                              d.recovery_sheets, d.recovery_max_sheets), (5, 30, 2, 1, "all", False, 7))
            self.assertEqual(seen["steps"], ["recovery"])
            fe.main(base + ["--recovery-lambdas", "0", "1.5", "--recovery-dist-scale-px", "50", "--recovery-no-distance-factor", "--recovery-no-correctability"])
            d = seen["c"]
            self.assertEqual((d.recovery_lambdas, d.recovery_dist_scale_px, d.recovery_distance_factor, d.recovery_correctability), ((0.0, 1.5), 50.0, False, False))
            fe.main(base + ["--recovery-direction", "both"])
            self.assertEqual(seen["c"].recovery_direction, "both")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            fe.main(base + ["--recovery-parts", "0"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            fe.main(base + ["--recovery-direction", "sideways"])


class RefusalTest(unittest.TestCase):
    def test_work_dir_inside_a_git_repository(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        c = ctx(tmp)
        c.work = REPO / "fe_work_must_not_exist"
        with self.assertRaisesRegex(SystemExit, "git repository"):
            fe.run(c, ["split"])
        self.assertFalse(c.work.exists())

    def test_out_dir_inside_a_git_repository(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        c = ctx(tmp)
        c.out = REPO / "fe_out_must_not_exist"
        with self.assertRaisesRegex(SystemExit, "git repository"):
            fe.run(c, ["split"])
        self.assertFalse(c.out.exists())
        self.assertFalse(c.work.exists())


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_fe_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "cfg.yaml").write_text(yaml.safe_dump({"eval_all": "/x", "out_dir": str(self.tmp / "out"), "tracking_dir": "/y"}))
        self.argv = ["--config", str(self.tmp / "cfg.yaml"), "--encoder", "a.py:f", "--model-name", "m", "--work", str(self.tmp / "w")]

    def run_main(self, extra, env=None):
        with mock.patch.dict(os.environ, env or {}), mock.patch.object(fe, "run") as r:
            os.environ.pop("REID_DEVICE", None) if env is None else None
            fe.main(self.argv + extra)
            return r.call_args[0], dict(os.environ)

    def test_device_sets_reid_device(self):
        (c, steps), env = self.run_main(["--device", "cpu", "--gate-road-m", "7", "--gate-road-speed-mps", "25"])
        self.assertEqual((c.gate_radius_px, c.gate_road_m, c.gate_road_speed_mps), (100.0, 7.0, 25.0))
        self.assertEqual((c.max_lag, c.t_step), (60, 1))
        (c, _), _ = self.run_main(["--max-lag", "20", "--t-step", "5", "--d-bins", "2", "8"])
        self.assertEqual((c.max_lag, c.t_step, c.d_bins), (20, 5, (2.0, 8.0)))
        self.assertEqual((c.device, env["REID_DEVICE"], env["CUDA_VISIBLE_DEVICES"]), ("cpu", "cpu", ""))
        self.assertEqual((c.preproc, c.val_frac, steps), ("letterbox", 0.2, list(fe.STEPS)))
        (c, _), env = self.run_main(["--device", "cuda"], {"CUDA_VISIBLE_DEVICES": "2"})
        self.assertEqual((c.device, env["REID_DEVICE"], env["CUDA_VISIBLE_DEVICES"]), ("cuda", "cuda", "2"))
        (c, _), env = self.run_main([], {"REID_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "1"})
        self.assertEqual(c.device, "cuda")

    def test_bad_arguments(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            fe.main(self.argv + ["--steps", "nope"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            fe.main(self.argv + ["--val-frac", "1.5"])


if __name__ == "__main__":
    unittest.main()
