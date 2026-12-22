"""三份固定题单的 Countdown 适配器。每次调用只执行一条学生轨迹。"""
import re
from uuid import uuid4

from jinja2 import Template

from rsi.correction.reference_prefix import CorrectionRequest, make_strategy
from .prompt import TEMPLATE, messages
from .environment import Countdown as Environment
from rsi.tasks.base import supervised_suffix


def _action_key(action):
    """忽略排版差异和加法、乘法的交换顺序，错误等式仍然是分歧。"""
    match = re.fullmatch(r"\s*(\d+)\s*([+*/-])\s*(\d+)\s*=\s*(-?\d+)\s*", action)
    if not match:
        return action
    left, op, right, value = match.groups()
    a, b = int(left), int(right)
    if op in ("+", "*"):
        a, b = sorted((a, b))
    return a, op, b, int(value)


class Countdown:
    def __init__(self, config, *, strategy=None):
        # 与训练端共用模板。题目参考解只供 repair 取一个动作。
        self.template = Template(TEMPLATE)
        self.strategy = make_strategy("reference_prefix") if strategy is None else strategy

    @staticmethod
    def question(task):
        return {key: task[key] for key in ("task_id", "nums", "target")}

    @staticmethod
    def validate_reference(task):
        if not task.get("solution") or task.get("split", "train") != "train":
            raise ValueError(f"缺少 Countdown 训练参考动作 {task['task_id']}")

    @staticmethod
    def infrastructure_error(trace):
        return trace.get("infrastructure_error")

    @staticmethod
    def success(trace):
        return (trace["done"] and trace["success"] and trace["termination"] == "success"
                and not trace.get("infrastructure_error"))

    def _rollout(self, task, env, client, corrected_step=None):
        truncated = False
        raw_generations = []
        # 一次续写可有多步。纠正动作已完成任务时，不再请求学生。
        while not env.done:
            prompt = self.template.render(messages=messages(env), add_generation_prompt=True)
            output = client.generate(prompt)
            raw, truncated = output if isinstance(output, tuple) else (output, False)
            raw_generations.append(raw)
            action = raw.partition("\n")[0].strip()
            # 模型超长算本题提前终止，不能把被截断的等式当作正确动作。
            if truncated or not action:
                env.stop()
            else:
                env.step(action)

        # 演示也占 assistant 序号。监督始终从本题首个动作或注入的动作开始。
        demonstrations = sum(m["role"] == "assistant" for m in messages(env)) - len(env.history)
        return dict(env.snapshot(), task_id=task["task_id"], trajectory_id=str(uuid4()),
                    done=env.done, success=env.success, truncated=truncated,
                    infrastructure_error=None, raw_generations=raw_generations,
                    corrected_step=corrected_step,
                    terminal_correction=corrected_step is not None and not raw_generations,
                    supervise_from_step=demonstrations + (corrected_step or 1))

    def sample(self, task, client):
        return self._rollout(task, Environment(task["nums"], task["target"]), client)

    def repair(self, task, trace, client):
        """回放学生前缀，执行一次纠正动作，再由学生自主完成剩余步骤。"""
        if self.success(trace) or self.infrastructure_error(trace) or trace.get("corrected_step"):
            return None
        if task.get("split", "train") != "train" or not task.get("solution"):
            return None
        if any(trace[key] != task[key] for key in ("task_id", "nums", "target")):
            raise ValueError("Countdown 题目和失败轨迹不一致")

        history = trace["history"]
        request = CorrectionRequest(task, trace, history, task["solution"], _action_key)
        correction = request.choose(self.strategy)
        if correction is None:
            return None
        env = Environment(task["nums"], task["target"])
        for action in history[:correction.step - 1]:
            env.step(action)
            if env.done:
                return None
        env.step(correction.action)
        branch = self._rollout(task, env, client, corrected_step=correction.step)
        branch.update(source_trajectory_id=trace["trajectory_id"], source_outcome=trace["termination"])
        return branch

    def supervision(self, trace):
        if not self.success(trace):
            raise ValueError("失败轨迹不能进入 Countdown 训练集")
        env = Environment(trace["nums"], trace["target"])
        for action in trace["history"]:
            env.step(action)
        if not env.success:
            raise ValueError("Countdown 监督轨迹回放失败")
        data = supervised_suffix(messages(env), env.history, trace.get("corrected_step") or 1)
        if data["supervise_from_step"] != trace["supervise_from_step"]:
            raise ValueError("Countdown 监督起点与轨迹不一致")
        return dict(task_id=trace["task_id"], trajectory_id=trace["trajectory_id"],
                    messages=data["messages"], supervise_from_step=data["supervise_from_step"],
                    supervised_actions=data["supervised_actions"])
