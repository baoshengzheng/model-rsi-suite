"""复用 ShopSimulator 的执行协议。参考解只在失败后的纠正分支可见。"""
from copy import deepcopy
import json

from shopping_grpo.collection.sft import build_sft_row
from shopping_grpo.environment.actions import RUNTIME_GUARD_FIELD
from shopping_grpo.environment.client import ShopAgentEnv
from shopping_grpo.environment.tools import SHOP_TOOL_SCHEMAS
from shopping_grpo.evaluation.rollout import collect_for_task
from shopping_grpo.evaluation.summary import _is_strict_success

from rsi.correction.reference_prefix import Correction, CorrectionRequest, make_strategy


_REQUIRED = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["required"])
    for tool in SHOP_TOOL_SCHEMAS
}


def _turns(row):
    return [m for m in row["messages"] if m["role"] == "assistant"]


def _action(message):
    """按工具名和参数比较，调用 ID、JSON 格式不影响共同前缀。"""
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    fn = calls[0].get("function") or {}
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        return None
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not fn.get("name") or not isinstance(args, dict):
        return None
    return fn["name"], args


class ReplayMismatch(Exception):
    """回放中页面变化或动作不可执行，此题不能形成可靠监督。"""


class _BranchClient:
    """向原采集器依次提供固定动作，耗尽后再交还学生。每次调用都由环境真实执行。"""

    def __init__(self, student, forced=(), expected=()):
        self.student = student
        self.forced = forced
        self.expected = expected
        self.turn = 0
        self.last_context_tokens = self.last_context_event = None

    def project_observation(self, name, raw, arguments):
        project = getattr(self.student, "project_observation", None)
        return project(name, raw, arguments) if project else (raw, None)

    def complete(self, messages, tools):
        i = self.turn
        # 包括最后一次固定调用。被拒绝时不能让学生偷偷替换这一步。
        if i <= len(self.forced) and messages[-1].get(RUNTIME_GUARD_FIELD):
            raise ReplayMismatch("回放动作被当前页面拒绝")
        if i < len(self.forced):
            if self.expected and messages[-1]["content"] != self.expected[i]:
                raise ReplayMismatch(f"第 {i + 1} 步前的可见状态与采样时不同")
            message = self.forced[i]
        elif self.student is not None:
            message = self.student.complete(messages, tools)
            self.last_context_tokens = getattr(self.student, "last_context_tokens", None)
            self.last_context_event = getattr(self.student, "last_context_event", None)
        else:
            raise ReplayMismatch("参考动作已耗尽，模拟器未终止")

        # 回放和新生成的客户端可能复用相同 ID，重编号保证守卫清洗只移除被拒的动作。
        self.turn += 1
        message = deepcopy(message)
        for j, call in enumerate(message.get("tool_calls") or []):
            call["id"] = f"call_{i}_{j}"
            fn = call.get("function") or {}
            fn.setdefault("arguments", "{}")
            if isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
        return message


class Shopping:
    """一次采样一份新租约，动作守卫、观测投影和终局判分沿用购物项目。"""

    def __init__(self, config, *, env_factory=ShopAgentEnv, strategy=None):
        self.env_factory = env_factory
        self.strategy = make_strategy("reference_prefix") if strategy is None else strategy
        self.base_url = config.get("base_url", "http://127.0.0.1:5700")
        self.max_steps = int(config.get("max_steps", 35))
        if self.max_steps < 1:
            raise ValueError("购物任务 max_steps 必须为正")

    @staticmethod
    def question(task):
        return {"task_id": int(task["task_id"])}

    @staticmethod
    def validate_reference(task):
        turns = _turns(task) if task.get("messages") else []
        if not turns or any(_action(turn) is None for turn in turns) or _action(turns[-1])[0] != "buy_now":
            raise ValueError(f"购物训练题缺少有效购买参考轨迹 {task['task_id']}")

    def _collect(self, task, client):
        # 只把任务 ID 提交给模拟器，用户需求与可操作页面由 reset/step 返回。
        return collect_for_task(
            {"task_id": int(task["task_id"])}, client, env_factory=self.env_factory,
            base_url=self.base_url, max_steps=self.max_steps,
        )

    def sample(self, task, client):
        return self._collect(task, _BranchClient(client))

    def replay(self, task):
        """无需模型，单独验证已知参考动作能否在当前模拟器完成购买。"""
        return self._collect(task, _BranchClient(None, _turns(task)))

    @staticmethod
    def infrastructure_error(trace):
        # 模板超长和回放失配只影响单题。连接异常或租约未释放需要暂停续跑。
        error = trace.get("release_error") or trace.get("error")
        if not error:
            return None
        if not trace.get("release_error") and error["type"] in ("ContextBudgetError", "ReplayMismatch"):
            return None
        return f"{error['type']}: {error['message']}"

    @staticmethod
    def success(trace):
        return not (trace.get("error") or trace.get("release_error")) and _is_strict_success(trace)

    def _can_repair(self, task, trace):
        if int(task["task_id"]) != int(trace["task_id"]):
            raise ValueError("禁止跨题纠正轨迹")
        if any(row.get("split", "train") != "train" for row in (task, trace)):
            return False
        if trace.get("corrected_step") or self.success(trace) or self.infrastructure_error(trace):
            return False
        reward = (trace.get("terminal_result") or {}).get("reward_detail") or {}
        return reward.get("reward_valid") is not False and reward.get("reward_type") != "reward_unverifiable"

    def repair(self, task, trace, client):
        """已有参考轨迹的纠正入口。"""
        if not self._can_repair(task, trace) or not task.get("messages"):
            return None
        request = CorrectionRequest(task, trace, _turns(trace), _turns(task), _action)
        return self._replay_correction(task, trace, client, request.choose(self.strategy))

    def apply_correction(self, task, trace, client, correction: Correction[dict]):
        """直接使用教师给定的原始 assistant 步号及一个工具调用，不再匹配参考解。"""
        if not self._can_repair(task, trace):
            return None
        return self._replay_correction(task, trace, client, correction)

    def _replay_correction(self, task, trace, client, correction):
        if correction is None:
            return None
        step = correction.step
        student = _turns(trace)
        if type(step) is not int or not 1 <= step <= min(self.max_steps, len(student) + 1):
            return None
        action = _action(correction.action)
        if action is None or (step <= len(student) and action == _action(student[step - 1])):
            return None
        name, args = action
        if name not in _REQUIRED or not _REQUIRED[name].issubset(args):
            return None
        # 被拒动作占原消息序号但不占执行步。只允许替换被拒动作本身或其之前的动作。
        visible = [m for m in trace["messages"] if m["role"] in ("user", "tool")][:step]
        if len(visible) != step or any(m.get(RUNTIME_GUARD_FIELD) for m in visible):
            return None
        # 重新构造调用，教师解释、旧失败后缀和旧观察均不传给续写模型。
        call = {"type": "function", "function": {"name": name, "arguments": args}}
        corrected = {"role": "assistant", "content": "", "tool_calls": [call]}
        forced = student[:step - 1] + [corrected]
        branch = self._collect(task, _BranchClient(client, forced, [m["content"] for m in visible]))
        if not self.infrastructure_error(branch):
            if len(branch["steps"]) < len(forced) or (branch.get("error") or {}).get("type") == "ReplayMismatch":
                return None
        reward = (trace.get("terminal_result") or {}).get("reward_detail") or {}
        branch.update(
            corrected_step=step,
            supervise_from_step=step,
            source_trajectory_id=trace["trajectory_id"],
            source_outcome=reward.get("reward_type") or trace["status"],
            terminal_correction=branch["done"] and len(branch["steps"]) == step,
        )
        return branch

    def supervision(self, trace):
        if not self.success(trace):
            raise ValueError("仅完整、有效的 gold_purchase 允许进入购物训练集")
        # 按原项目移除被拒绝的调用、对应守卫信息及终局奖励文本。
        row = build_sft_row(trace)
        first = trace.get("supervise_from_step", 1)
        turns = _turns(row)
        if len(turns) != len(trace["steps"]) or not 1 <= first <= len(turns):
            raise ValueError("购物轨迹清洗后动作数量或监督起点异常")
        if any(_action(m) is None for m in turns):
            raise ValueError("购物轨迹存在无效工具动作")
        row.update(supervise_from_step=first, supervised_actions=len(turns) - first + 1)
        return row
