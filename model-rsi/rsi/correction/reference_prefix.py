"""纠正策略只返回一步动作，状态回放、执行和续写由场景负责。"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar


Action = TypeVar("Action")


@dataclass(frozen=True)
class Correction(Generic[Action]):
    step: int  # 题内动作从 1 开始，和监督起点使用同一编号。
    action: Action


@dataclass(frozen=True)
class CorrectionRequest(Generic[Action]):
    # 策略可以读取失败时的完整观察。学生只会看到纠正动作和回放后的新观察。
    task: dict
    trace: dict
    student: Sequence[Action]
    reference: Sequence[Action]
    key: Callable[[Action], object]

    def choose(self, strategy: Callable) -> Correction[Action] | None:
        correction = strategy(self)
        if correction is None:
            return None
        # 允许补上学生缺失的下一步，但不能跳过尚未发生的动作。
        if type(correction.step) is not int or not 1 <= correction.step <= len(self.student) + 1:
            raise ValueError("纠正步号超出可回放范围")
        return correction


def reference_prefix(request: CorrectionRequest[Action]) -> Correction[Action] | None:
    """按场景的动作比较规则寻找首个分歧。参考耗尽时不猜测后续动作。"""
    for index, action in enumerate(request.reference):
        expected = request.key(action)
        if expected is None:
            return None
        if index >= len(request.student) or request.key(request.student[index]) != expected:
            return Correction(index + 1, action)
    return None


def _teacher_only(request):
    # 教师诊断在初采完成后批量执行，严禁从同步 repair 路径静默回退。
    raise RuntimeError("teacher_step 必须从已登记的教师回执执行 apply_correction")


def make_strategy(name: str) -> Callable[[CorrectionRequest], Correction | None]:
    if name == "teacher_step":
        return _teacher_only
    if name == "reference_prefix":
        return reference_prefix
    raise ValueError(f"未知纠正策略 {name}")
