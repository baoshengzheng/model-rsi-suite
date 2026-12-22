"""统一场景协议。任务详情仅在失败纠正时传给定位器，模型只接触可见信息。"""
from typing import Protocol, runtime_checkable

from rsi.correction.reference_prefix import Correction


@runtime_checkable
class TaskAdapter(Protocol):
    def question(self, task: dict) -> dict: ...
    def validate_reference(self, task: dict) -> None: ...
    def sample(self, task: dict, client) -> dict: ...
    def success(self, trace: dict) -> bool: ...
    def infrastructure_error(self, trace: dict) -> str | None: ...
    def supervision(self, trace: dict) -> dict: ...


@runtime_checkable
class ReferenceAdapter(TaskAdapter, Protocol):
    def repair(self, task: dict, trace: dict, client) -> dict | None: ...


@runtime_checkable
class TeacherAdapter(TaskAdapter, Protocol):
    def apply_correction(self, task: dict, trace: dict, client, correction: Correction[dict]) -> dict | None: ...


def check_adapter(adapter, correction: str) -> None:
    """在采样和教师请求前检查当前策略实际使用的接口。"""
    if not isinstance(adapter, TaskAdapter):
        raise TypeError(f"{type(adapter).__name__} 未实现统一任务接口")
    if correction == "teacher_step":
        protocol, method = TeacherAdapter, "apply_correction"
    elif correction == "reference_prefix":
        protocol, method = ReferenceAdapter, "repair"
    else:
        raise ValueError(f"未知纠正策略 {correction}")
    if not isinstance(adapter, protocol) or not callable(getattr(adapter, method, None)):
        raise TypeError(f"{type(adapter).__name__} 使用 {correction} 需要实现 {method}()")


def supervised_suffix(turns, history, first):
    """把题内首个监督动作换算成完整对话中的 assistant 序号，跳过示范和正确前缀。"""
    if type(first) is not int or not 1 <= first <= len(history):
        raise ValueError("监督起点越界")
    actions = [turn["content"] for turn in turns if turn["role"] == "assistant"]
    if actions[-len(history):] != history:
        raise ValueError("消息和题内轨迹不一致")
    return dict(messages=turns, history=history, supervised_actions=len(history) - first + 1,
                supervise_from_step=len(actions) - len(history) + first)
