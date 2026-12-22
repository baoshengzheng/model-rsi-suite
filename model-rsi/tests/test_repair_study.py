"""只用本地替身验证单次教师派发、错例回放以及最终双评测。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from rsi.correction.teacher_requests import diagnose, request_once
from rsi.loop.files import read, write, digest
from rsi.loop.repair_study import fit_and_score, replay_one


class RepairStudyTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.row = dict(task_id=1, sha256="original", trajectory_id="source")
        self.teacher = dict(task_id=1, source="original", status="diagnosed",
                            diagnosis=dict(step=3, tool="buy_now", arguments={}))

    def test_pending_or_unknown_does_not_send_again(self):
        send = Mock(side_effect=TimeoutError)
        for _ in range(2):
            result = request_once(self.root, self.row, {}, b"{}", send)
            self.assertEqual(result["status"], "unknown")
        (self.root / "result.json").unlink()
        (self.root / "reply.json").unlink()
        result = request_once(self.root, self.row, {}, b"{}", send)
        self.assertEqual(result["status"], "unknown")
        send.assert_called_once()

    def test_no_paid_requests_without_limit(self):
        with self.assertRaises(ValueError):
            diagnose(self.root, {}, [self.row], self.root, {}, limit=0)

    def test_no_fallback_on_missing_teacher_or_replay_failure(self):
        adapter = Mock()
        trace = dict(trajectory_id="source")
        task = dict(task_id=1)
        result = replay_one(self.root, self.row, trace, task,
                            dict(self.teacher, status="no_action", diagnosis=None), adapter, None)
        self.assertEqual(result["outcome"], "no_action")
        adapter.apply_correction.assert_not_called()
        adapter.apply_correction.return_value = None
        result = replay_one(self.root, self.row, trace, task, self.teacher, adapter, None)
        self.assertEqual(result["outcome"], "replay_mismatch")
        adapter.apply_correction.assert_called_once()
        adapter.sample.assert_not_called()
        adapter.repair.assert_not_called()

    def test_misaligned_supervision_is_rejected(self):
        branch = dict(task_id=1, source_trajectory_id="source", corrected_step=3,
                      supervise_from_step=1, terminal_correction=False)
        write(self.root / "branch.json", branch)
        with self.assertRaisesRegex(ValueError, "掩码"):
            replay_one(self.root, self.row, dict(trajectory_id="source"), dict(task_id=1),
                       self.teacher, Mock(), None)

    def test_candidate_is_tested_even_when_validation_drops(self):
        for split in ("validation", "test"):
            write(self.root / f"source/r000/{split}/summary.json", dict(total=200, correct=list(range(173))))
        write(self.root / "train/train.jsonl", {"mock": True})
        write(self.root / "train/summary.json", dict(examples=9, counts={"repaired": 9},
              data_sha256=digest(self.root / "train/train.jsonl")))
        cfg = dict(training=dict(epochs=3, global_batch=8), seed=42,
                   promotion=dict(accept=0.70, min_gain_pp=2, min_retention=0.5))
        backend = Mock()
        backend.fit.return_value = dict(epochs=3, steps=6, input_rows=9, train_rows=9)
        backend.collect.side_effect = [dict(total=200, correct=list(range(k)), accuracy=k/200)
                                       for k in (165, 140)]
        with patch("rsi.loop.repair_study.weights", return_value={"adapter": "same"}):
            fit_and_score(self.root, self.root / "source", cfg, 42, backend)
        backend.fit.assert_called_once_with(self.root, None, 42)
        self.assertEqual([(x.args[1], x.args[3]) for x in backend.collect.call_args_list],
                         [(s, self.root / "fit/adapter") for s in ("validation", "test")])
        report = read(self.root / "report.json")
        self.assertFalse(report["validation"]["promoted"])
        self.assertTrue(report["test"]["passed"])
        self.assertFalse((self.root / "source/state.json").exists())
