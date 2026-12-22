"""教师给定一步动作，沿用 Shopping 的原采集器和本地模拟环境。"""
from copy import deepcopy
import json
import unittest
from unittest.mock import Mock

from rsi.correction.reference_prefix import Correction
from tests.test_shop_adapter import BLACK, BLUE, BUY, QUIT, SEARCH, TASK, Shop, Student, call
from rsi.tasks.shopping import Shopping


class TeacherReplayTests(unittest.TestCase):
    def setUp(self):
        self.shop = Shop()
        self.strategy = Mock(side_effect=AssertionError("教师已指定动作，禁止回退到共同前缀"))
        self.adapter = Shopping({}, env_factory=lambda **_: self.shop, strategy=self.strategy)
        self.task = dict(task_id=TASK["task_id"], split="train")
        self.illegal = call("select_option", value="不存在")

    def tearDown(self):
        self.strategy.assert_not_called()
        self.assertEqual(self.shop.released, len(self.shop.runs))

    def test_teacher_can_ignore_reference_and_keep_student_search(self):
        # 教师判定搜索词差异无害，仅纠正错误的颜色。
        task = dict(TASK, messages=[call("search_products", query="另一种搜索词"), BLUE, BUY])
        trace = self.adapter.sample(task, Student(SEARCH, BLACK, BUY))
        saved = deepcopy(trace)
        replacement = deepcopy(BLUE)
        replacement["content"] = "教师证据"
        replacement["tool_calls"][0]["function"]["arguments"] = json.dumps({"value": "蓝"})
        student = Student(BUY)
        branch = self.adapter.apply_correction(task, trace, student, Correction(2, replacement))
        self.assertEqual(trace, saved)
        self.assertEqual(self.shop.runs[-1], ["search[T恤]", "click[蓝]", "click[Buy Now]"])
        self.assertEqual(len(student.requests), 1)
        self.assertNotIn("教师证据", str(student.requests))
        self.assertNotIn("已执行 click[黑]", str(student.requests))
        self.assertEqual(branch["source_trajectory_id"], trace["trajectory_id"])
        row = self.adapter.supervision(branch)
        self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (2, 2))

    def test_first_and_terminal_corrections_need_no_reference(self):
        failed = self.adapter.sample(self.task, Student(QUIT))
        fixed = self.adapter.apply_correction(self.task, failed, Student(BLUE, BUY), Correction(1, SEARCH))
        self.assertEqual(self.adapter.supervision(fixed)["supervised_actions"], 3)
        failed = self.adapter.sample(self.task, Student(SEARCH, BLUE, QUIT))
        student = Student()
        fixed = self.adapter.apply_correction(self.task, failed, student, Correction(3, BUY))
        self.assertTrue(fixed["terminal_correction"])
        self.assertEqual(self.adapter.supervision(fixed)["supervised_actions"], 1)
        self.assertFalse(student.requests)

    def test_blocked_calls_before_at_and_after_injection(self):
        failed = self.adapter.sample(self.task, Student(SEARCH, self.illegal, BLACK, BUY))
        student = Student(self.illegal, BUY)
        self.assertIsNone(self.adapter.apply_correction(self.task, failed, student, Correction(3, BLUE)))
        self.assertEqual(len(self.shop.runs), 1)
        self.assertFalse(student.requests)
        fixed = self.adapter.apply_correction(self.task, failed, student, Correction(2, BLUE))
        self.assertEqual(len(fixed["blocked_tool_calls"]), 1)
        row = self.adapter.supervision(fixed)
        self.assertNotIn("不存在", str(row))
        self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (2, 2))

    def test_invalid_step_or_rejected_injection_never_calls_student(self):
        trace = self.adapter.sample(self.task, Student(SEARCH, BLACK, BUY))
        student = Student(BUY)
        for step in (0, True, 5, 36):
            self.assertIsNone(self.adapter.apply_correction(self.task, trace, student, Correction(step, BLUE)))
        for bad in (None, {}, BLACK, {"tool_calls": [None]}, call("search_products"), call("unknown")):
            self.assertIsNone(self.adapter.apply_correction(self.task, trace, student, Correction(2, bad)))
        self.assertEqual(len(self.shop.runs), 1)
        self.assertIsNone(self.adapter.apply_correction(self.task, trace, student, Correction(2, self.illegal)))
        self.assertFalse(student.requests)

    def test_no_heldout_cross_task_or_second_correction(self):
        trace = self.adapter.sample(self.task, Student(SEARCH, BLACK, BUY))
        correction = Correction(2, BLUE)
        for split in ("validation", "test"):
            task = dict(self.task, split=split)
            self.assertIsNone(self.adapter.apply_correction(task, trace, Student(BUY), correction))
        with self.assertRaises(ValueError):
            self.adapter.apply_correction(dict(self.task, task_id=13), trace, Student(), correction)
        failed = self.adapter.apply_correction(self.task, trace, Student(QUIT), correction)
        with self.assertRaises(ValueError):
            self.adapter.supervision(failed)
        self.assertIsNone(self.adapter.apply_correction(self.task, failed, Student(), Correction(3, BUY)))
        self.assertEqual(len(self.shop.runs), 2)
