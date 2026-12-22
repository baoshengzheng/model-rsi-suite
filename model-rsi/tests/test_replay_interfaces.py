"""在构造阶段验证场景能力，不加载模型或访问教师。"""
from unittest import TestCase
from unittest.mock import patch

from rsi.correction import replay
from rsi.loop import repair_study, repair_worker
from rsi.loop.files import make_adapter
from rsi.tasks.base import check_adapter


class BaseAdapter:
    def question(self, task): ...
    def validate_reference(self, task): ...
    def sample(self, task, client): ...
    def success(self, trace): ...
    def infrastructure_error(self, trace): ...
    def supervision(self, trace): ...


class TeacherOnly(BaseAdapter):
    def apply_correction(self, task, trace, client, correction):
        raise AssertionError("预检不得执行纠正")


class ReferenceOnly(BaseAdapter):
    def repair(self, task, trace, client):
        raise AssertionError("预检不得执行纠正")


class ReplayInterfaceTests(TestCase):
    def test_shared_replay_and_old_imports(self):
        self.assertIs(repair_worker.replay, replay.replay)
        self.assertIs(repair_study.replay, replay.replay)
        self.assertIs(repair_study.replay_one, replay.replay_one)

    def test_each_strategy_requires_only_its_own_method(self):
        check_adapter(TeacherOnly(), "teacher_step")
        check_adapter(ReferenceOnly(), "reference_prefix")
        with self.assertRaisesRegex(TypeError, "repair"):
            check_adapter(TeacherOnly(), "reference_prefix")
        with self.assertRaisesRegex(TypeError, "apply_correction"):
            check_adapter(ReferenceOnly(), "teacher_step")
        with self.assertRaisesRegex(TypeError, "统一任务接口"):
            check_adapter(object(), "teacher_step")

    def test_fail_before_request_if_teacher_method_not_callable(self):
        cfg = dict(adapter="mock:Adapter", environment={}, sampling={"correction": "teacher_step"})
        adapter = TeacherOnly()
        adapter.apply_correction = False
        with patch("rsi.loop.files.resolve", return_value=lambda config, strategy: adapter):
            with self.assertRaisesRegex(TypeError, "apply_correction"):
                make_adapter(cfg)
