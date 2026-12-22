"""教师采集和学生使用替身，不请求接口、不加载模型。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from rsi.loop.controller import Backend
from rsi.loop.engine import collect
from rsi.loop.files import digest, load_config, read, write
from rsi.loop.mixture import build_mix, ratio_value, requested_count, trained_mix
from rsi.loop.repair_study import replay


class MixtureTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repaired = self.root / "repaired"
        self.out = self.root / "train"
        self.pool = {}
        for i in range(6):
            path = self.root / str(i) / "sample.json"
            write(path, dict(task_id=i, trajectory_id=str(i), success=True))
            self.pool[i] = path
        self.adapter = Mock()
        self.adapter.success.side_effect = lambda t: t["success"]
        self.adapter.supervision.side_effect = lambda t: dict(task_id=t["task_id"], supervise_from_step=1,
                                                              supervised_actions=4)
        self.save_repaired(2)

    def save_repaired(self, count):
        self.repaired.mkdir(exist_ok=True)
        path = self.repaired / "train.jsonl"
        rows = [dict(task_id=i, supervise_from_step=3, supervised_actions=2) for i in range(count)]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(self.repaired / "summary.json", dict(examples=count, counts={"repaired": count},
                                                  data_sha256=digest(path)))

    def build(self, ratio):
        return build_mix(self.repaired, self.out, self.pool, self.adapter, ratio, 42)

    def test_default_is_byte_identical(self):
        cfg = load_config("shopping")
        self.assertEqual(cfg["sampling"]["correction"], "teacher_step")
        self.assertEqual(cfg["direct_success_ratio"], 0)
        self.assertEqual(self.build(0)["data_sha256"], digest(self.repaired / "train.jsonl"))
        self.adapter.supervision.assert_not_called()

    def test_fraction_and_invalid_numbers(self):
        self.assertEqual(requested_count(128, 0.2), 32)
        self.assertEqual(requested_count(2, 0.2), 1)
        for value in (-0.01, 1, 2, True, None, "0.2", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ratio_value(value)

    def test_no_repaired_never_becomes_direct_only(self):
        self.save_repaired(0)
        self.assertEqual(self.build(0.9)["examples"], 0)

    def test_reproducible_subset_unique_masks_and_resume(self):
        first = self.build(0.5)
        self.pool = dict(reversed(list(self.pool.items())))
        original = self.adapter.supervision.side_effect
        self.adapter.supervision.side_effect = lambda t: dict(reversed(list(original(t).items())))
        self.assertEqual(self.build(0.5), first)
        rows = [json.loads(line) for line in (self.out / "train.jsonl").read_text().splitlines()]
        self.assertEqual([r["supervise_from_step"] for r in rows], [3, 3, 1, 1])
        self.assertEqual(len(set(r["task_id"] for r in rows)), 4)
        self.assertEqual(first["supervised_actions"], 12)
        self.assertEqual(first["mix"]["available"], 4)
        self.assertEqual(first["mix"]["actual_ratio"], 0.5)
        with self.assertRaisesRegex(ValueError, "独立目录"):
            self.build(0.25)
        self.assertEqual(digest(self.out / "train.jsonl"), first["data_sha256"])
        fit = dict(train_rows=3, overlength=[{"task_id": rows[-1]["task_id"]}])
        self.assertEqual(trained_mix(first["mix"], fit), dict(direct=1, repaired=2, direct_success_ratio=1/3))

    def test_shortage_and_bad_trace(self):
        mix = self.build(0.9)["mix"]
        self.assertEqual((mix["requested"], mix["direct"], mix["shortage"]), (18, 4, 14))
        for bad in (dict(success=False), dict(corrected_step=1), dict(split="test"), dict(task_id=900)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "非原始"):
                write(self.pool[4], {**dict(task_id=4, trajectory_id="4", success=True), **bad})
                self.build(0.9)


class LiveRoundTests(TestCase):
    def test_best_sample_teacher_once_resume_no_prefix_or_eval_correction(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cfg = load_config("shopping")
        cfg["direct_success_ratio"] = 0.5
        cfg["sizes"]["train"] = 3
        cfg["data"]["train"] = str(root / "tasks.jsonl")
        (root / "tasks.jsonl").write_text('{"task_id":0}\n{"task_id":1}\n{"task_id":2}\n')
        parent = root / "best"
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            write(parent / name, ["test"])
        adapter, policy = Mock(), Mock()
        adapter.infrastructure_error.return_value = None
        adapter.question.side_effect = lambda t: t
        adapter.sample.side_effect = lambda t, client: dict(task_id=t["task_id"], trajectory_id=str(t["task_id"]),
                                                            success=t["task_id"] == 0)
        adapter.success.side_effect = lambda t: t["success"]
        adapter.apply_correction.return_value = dict(task_id=1, source_trajectory_id="1", success=True,
            corrected_step=3, supervise_from_step=3, terminal_correction=False)
        adapter.supervision.side_effect = lambda t: dict(task_id=t["task_id"], supervised_actions=1,
                                                         supervise_from_step=t.get("supervise_from_step", 1))
        self.enterContext(patch("rsi.loop.teacher_round.make_adapter", return_value=adapter))
        self.enterContext(patch("rsi.correction.replay.make_adapter", return_value=adapter))
        student = self.enterContext(patch("rsi.correction.replay.Policy", return_value=policy))

        def teacher(folder, settings, rows, source, tasks, limit):
            self.assertEqual([r["task_id"] for r in rows], [1, 2])
            for row in rows:
                key = row["task_id"]
                write(folder / str(key) / "result.json", dict(task_id=key, source=row["sha256"],
                      status="diagnosed" if key == 1 else "no_action",
                      diagnosis=dict(step=3, tool="buy_now", arguments={})))
            write(folder / "summary.json", {"total": 2})

        ask = self.enterContext(patch("rsi.loop.teacher_round.diagnose", side_effect=teacher))
        path = root / "train"
        backend = Backend(cfg)
        def execute(out, module, *args):
            if module == "rsi.loop.engine":
                collect(cfg, "train", out, 43, adapter, policy)
            else:
                self.assertEqual(args, (path, "--round"))
                replay(path, current_round=True)

        backend._execute = execute
        with self.assertRaisesRegex(ValueError, "授权"):
            backend.collect(path, "train", 43, parent)
        self.assertFalse((path / "train.jsonl").exists())
        ask.assert_not_called()
        backend.allow_calls = 2
        result = backend.collect(path, "train", 43, parent)
        self.assertEqual(result["counts"], dict(direct=1, repaired=1, failed=0, unmatched=1))
        self.assertEqual(result["examples"], 2)
        self.assertEqual(result["mix"]["direct_ids"], [0])
        (path / "summary.json").unlink()
        backend.allow_calls = 0
        self.assertEqual(result, backend.collect(path, "train", 43, parent))
        ask.assert_called_once()
        student.assert_called_once_with(cfg, str(parent))
        adapter.apply_correction.assert_called_once()
        adapter.repair.assert_not_called()
        self.assertEqual(adapter.sample.call_count, 3)
        # 新教师配置的评测仍只读取一次初采。
        cfg["sizes"]["validation"] = 3
        cfg["data"]["validation"] = cfg["data"]["train"]
        report = collect(cfg, "validation", root / "val", 42, adapter, policy)
        self.assertEqual(report["correct"], [0])
        self.assertFalse((root / "val/train.jsonl").exists())
        adapter.apply_correction.assert_called_once()
        adapter.repair.assert_not_called()
