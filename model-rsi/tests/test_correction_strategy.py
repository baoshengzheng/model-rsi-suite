"""纠正策略使用手写动作和模拟学生，不加载真实模型。"""
import unittest
from unittest.mock import Mock

from rsi.correction.reference_prefix import Correction, CorrectionRequest, make_strategy
from rsi.tasks.countdown.iterative import Countdown


class CorrectionStrategyTests(unittest.TestCase):
    def test_first_difference_missing_step_and_exhausted_reference(self):
        strategy = make_strategy("reference_prefix")
        for student, expected in (
            ([], Correction(1, "A")),
            (["X", "B"], Correction(1, "A")),
            (["a", "X"], Correction(2, "B")),
            (["a"], Correction(2, "B")),
            (["a", "b", "extra"], None),
        ):
            with self.subTest(student=student):
                request = CorrectionRequest({}, {}, student, ["A", "B"], str.lower)
                self.assertEqual(request.choose(strategy), expected)

    def test_invalid_reference_and_invalid_policy(self):
        request = CorrectionRequest({}, {}, ["A"], ["invalid"], lambda _: None)
        self.assertIsNone(request.choose(make_strategy("reference_prefix")))
        with self.assertRaises(ValueError):
            make_strategy("missing")
        for step in (0, 3, True):
            with self.subTest(step=step), self.assertRaises(ValueError):
                request.choose(lambda _: Correction(step, "B"))

    def test_injected_strategy_replaces_just_one_action(self):
        task = dict(task_id="t", nums=[2, 5, 7], target=49, solution=["2 + 5 = 7", "7 * 7 = 49"])
        strategy = Mock(return_value=Correction(1, "5 + 2 = 7"))
        adapter = Countdown({}, strategy=strategy)
        student = Mock()
        student.generate.side_effect = ["bad", "7 * 7 = 49"]
        failed = adapter.sample(task, student)
        strategy.assert_not_called()
        self.assertIsNone(adapter.repair(dict(task, split="validation"), failed, student))
        fixed = adapter.repair(task, failed, student)
        strategy.assert_called_once()
        self.assertIs(strategy.call_args.args[0].trace, failed)
        self.assertEqual(fixed["history"], ["5 + 2 = 7", "7 * 7 = 49"])
        self.assertEqual(adapter.supervision(fixed)["supervised_actions"], 2)
        self.assertEqual(student.generate.call_count, 2)
