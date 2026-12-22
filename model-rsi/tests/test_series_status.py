"""只用临时收据验证状态查询，不触发注册、训练或教师调用。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rsi.loop.files import write
from rsi.loop.status import default_series, overview, series_names, status


class SeriesStatusTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.series = self.root / "shopping/teacher-p20"
        self.state = dict(status="ready", phase="train", best=0, completed=0, weights=None)

    def test_discover_registered_series_without_creating_defaults(self):
        self.assertEqual(default_series("shopping"), "teacher")
        self.assertEqual(default_series("countdown"), "main")
        write(self.series / "state.json", self.state)
        write(self.root / "shopping/teacher-p10/state.json", self.state)
        write(self.root / "shopping/scratch/protocol.json", {})
        self.assertEqual(series_names(self.root / "shopping"), ["teacher", "main", "teacher-p10", "teacher-p20"])
        self.assertEqual(series_names(self.root / "countdown"), ["main"])
        self.assertEqual(status(self.root / "countdown/main"), {"status": "unregistered"})
        self.assertFalse((self.root / "countdown").exists())

    def test_unreadable_state_does_not_hide_other_series(self):
        write(self.root / "shopping/broken/state.json", {})
        write(self.series / "state.json", self.state)
        output = StringIO()
        with redirect_stdout(output):
            overview(self.root, ["shopping"])
        self.assertIn("broken 状态读取失败", output.getvalue())
        self.assertIn("teacher-p20 ready", output.getvalue())

    def test_teacher_and_replay_report_only_their_own_progress_and_logs(self):
        write(self.series / "state.json", self.state)
        train = self.series / "r001/train"
        write(train / "progress.json", dict(done=800, total=800))
        (train / "run.log").touch()
        self.assertEqual(status(self.series)["log"], str(train / "run.log"))
        write(train / "initial.json", {})
        current = status(self.series)
        self.assertNotIn("progress", current)
        self.assertNotIn("log", current)
        write(train / "teacher/progress.json", dict(done=3, total=20))
        output = StringIO()
        with redirect_stdout(output):
            overview(self.root, ["shopping"])
        self.assertIn("teacher-p20", output.getvalue())
        self.assertIn("train/teacher | 3/20", output.getvalue())
        self.assertIn("teacher/progress.json", output.getvalue())
        self.assertNotIn("run.log", output.getvalue())
        write(train / "repaired/progress.json", dict(done=2, total=20))
        (train / "repaired/run.log").touch()
        current = status(self.series)
        self.assertEqual(current["subphase"], "repaired")
        self.assertEqual(current["progress"]["done"], 2)
        self.assertEqual(current["log"], str(train / "repaired/run.log"))

    def test_best_evaluation_still_resolves_the_correct_round(self):
        write(self.series / "r001/decision.json", dict(best=1))
        for phase, split in (("best_validation", "validation"), ("test", "test")):
            with self.subTest(phase=phase):
                write(self.series / "state.json", dict(self.state, best=1, completed=1, phase=phase))
                write(self.series / "r001" / split / "progress.json", dict(done=12, total=200))
                current = status(self.series)
                self.assertEqual(current["progress"]["done"], 12)
                self.assertEqual(current["last"]["best"], 1)
                self.assertEqual(current["adapter"], str(self.series / "r001/fit/adapter"))
                self.assertNotIn("weights", current)
