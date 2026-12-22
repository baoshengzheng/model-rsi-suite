"""Countdown 自主采样、单步干预与固定题单。全程使用确定的学生输出。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi.tasks.countdown.iterative import Countdown
from scripts.data.prepare_iterative_countdown import build_splits, publish
from scripts.data.prepare_tasks import split_for


class Student:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return next(self.actions)


class CountdownIterationTests(unittest.TestCase):
    def setUp(self):
        self.task = dict(task_id="t", split="train", nums=[2, 5, 7], target=49,
                         solution=["2 + 5 = 7", "7 * 7 = 49"])
        self.adapter = Countdown({})

    def test_direct_supervises_all_real_turns_without_leaking_reference(self):
        client = Student(*self.task["solution"])
        trace = self.adapter.sample(self.task, client)
        self.assertTrue(self.adapter.success(trace))
        self.assertEqual(len(client.prompts), 2)
        self.assertTrue(client.prompts[0].endswith("State: Target: 49. Remaining: [2, 5, 7].\nNext:"))
        self.assertNotIn("7 * 7 = 49", client.prompts[1])
        self.assertIsNone(self.adapter.repair(self.task, trace, Student()))
        row = self.adapter.supervision(trace)
        self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (6, 2))
        with self.assertRaises(ValueError):
            self.adapter.supervision(dict(trace, supervise_from_step=1))

    def test_first_divergence_one_correction_and_fresh_completion(self):
        failed = self.adapter.sample(self.task, Student("2 * 5 = 10", "10 + 7 = 17"))
        client = Student("7 * 7 = 49")
        fixed = self.adapter.repair(self.task, failed, client)
        self.assertEqual(fixed["corrected_step"], 1)
        self.assertEqual(fixed["history"], self.task["solution"])
        self.assertEqual(len(client.prompts), 1)
        self.assertIn("Next: 2 + 5 = 7", client.prompts[0])
        self.assertNotIn("10 + 7 = 17", client.prompts[0])
        self.assertNotIn("7 * 7 = 49", client.prompts[0])
        self.assertEqual(self.adapter.supervision(fixed)["supervised_actions"], 2)
        self.assertEqual(failed["history"], ["2 * 5 = 10", "10 + 7 = 17"])

    def test_terminal_correction_preserves_actual_prefix_even_if_format_differs(self):
        for missing in ("7 + 7 = 14", ""):
            with self.subTest(last=missing):
                failed = self.adapter.sample(self.task, Student("5+2=7", missing))
                fixed = self.adapter.repair(self.task, failed, Student())
                self.assertEqual(fixed["history"], ["5+2=7", "7 * 7 = 49"])
                self.assertEqual(fixed["raw_generations"], [])
                self.assertTrue(fixed["terminal_correction"])
                self.assertEqual(fixed["source_trajectory_id"], failed["trajectory_id"])
                row = self.adapter.supervision(fixed)
                self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (7, 1))

    def test_no_second_attempt_no_fallback_no_heldout_repair(self):
        failed = self.adapter.sample(self.task, Student("bad"))
        fixed = self.adapter.repair(self.task, failed, Student("bad again"))
        self.assertFalse(self.adapter.success(fixed))
        self.assertIsNone(self.adapter.repair(self.task, fixed, Student()))
        with self.assertRaises(ValueError):
            self.adapter.supervision(fixed)
        for split in ("validation", "test"):
            self.assertIsNone(self.adapter.repair(dict(self.task, split=split), failed, Student()))
        interrupted = dict(failed, infrastructure_error="model unavailable")
        self.assertIsNone(self.adapter.repair(self.task, interrupted, Student()))

    def test_truncated_action_is_not_accepted_as_a_success(self):
        truncated = self.adapter.sample(self.task, Student(("2 + 5 = 7", True)))
        self.assertIsNone(self.adapter.infrastructure_error(truncated))
        self.assertTrue(truncated["truncated"])
        self.assertEqual(truncated["history"], [])
        fixed = self.adapter.repair(self.task, truncated, Student("7 * 7 = 49"))
        self.assertTrue(self.adapter.success(fixed))


class CountdownSplitTests(unittest.TestCase):
    def test_frozen_splits_by_group_and_train_only_reference(self):
        rows = [([n, 1, 1], t) for n in range(3, 500) for t in (n + 1, n + 2)]
        counts = dict(train=7, validation=3, test=4)
        data = build_splits(rows, counts, 42)
        self.assertEqual(data, build_splits(reversed(rows), counts, 42))
        self.assertEqual({name: len(tasks) for name, tasks in data.items()}, counts)
        seen = set()
        for split, bucket in (("train", "mine"), ("validation", "gate"), ("test", "accept")):
            for task in data[split]:
                group = tuple(task["nums"])
                self.assertNotIn(group, seen)
                seen.add(group)
                self.assertEqual(split_for(",".join(map(str, group))), bucket)
                self.assertEqual("solution" in task, split == "train")
                if split == "train":
                    adapter = Countdown({})
                    self.assertTrue(adapter.success(adapter.sample(task, Student(*task["solution"]))))

        with TemporaryDirectory() as directory:
            output = Path(directory) / "iterative"
            publish(output, data)
            publish(output, data)
            self.assertEqual({p.stem for p in output.iterdir()}, set(counts))
            original = (output / "train.jsonl").read_bytes()
            with self.assertRaises(FileExistsError):
                publish(output, dict(data, train=[]))
            self.assertEqual((output / "train.jsonl").read_bytes(), original)
