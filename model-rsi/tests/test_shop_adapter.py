"""使用本地模拟租约测试原购物采集器，完全不访问正式题目、模型和服务。"""
import json
import unittest
from importlib.util import find_spec

if find_spec("shopping_grpo") is None:
    raise unittest.SkipTest("购物项目 src 未加入 PYTHONPATH")

from shopping_grpo.environment.context import ContextBudgetError

from rsi.tasks.shopping import Shopping


def call(name, **args):
    # 所有响应故意复用同一 ID，验证动作清洗和调用配对。
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "same", "type": "function", "function": {"name": name, "arguments": args}}
    ]}


SEARCH = call("search_products", query="T恤")
BLUE = call("select_option", value="蓝")
BLACK = call("select_option", value="黑")
BUY = call("buy_now")
QUIT = call("finish_without_purchase", reason="no_suitable_product")
TASK = {
    "task_id": 12,
    "prompt": [{"role": "system", "content": "不能泄露的参考解"}],
    "messages": [
        SEARCH, {"role": "tool", "content": "历史观察"},
        BLUE, {"role": "tool", "content": "历史观察"}, BUY,
    ],
}


class Student:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append(list(messages))
        action = next(self.actions)
        if isinstance(action, Exception):
            raise action
        return action


class Shop:
    def __init__(self):
        self.runs = []
        self.released = 0
        self.page = '商品页 可点击的按钮: ["蓝", "黑", "Buy Now"]'

    def reset(self, task_id):
        self.runs.append([])
        return {"instruction": f"购买蓝色 T 恤，任务 {task_id}"}

    def step(self, action):
        actions = self.runs[-1]
        actions.append(action)
        if action not in ("click[Buy Now]", "finish[no_suitable_product]"):
            return {"observation": f"{self.page}\n已执行 {action}"}
        good = actions == ["search[T恤]", "click[蓝]", "click[Buy Now]"]
        outcome = "gold_purchase" if good else "wrong_purchase"
        return {
            "observation": "内部奖励明细", "done": True, "over": True,
            "reward_detail": {
                "reward_version": "shopsimulator-reward-v3", "reward_valid": True,
                "purchase_success": good, "reward_type": outcome, "termination_reason": outcome,
            },
        }

    def release(self):
        self.released += 1


class TestShopping(unittest.TestCase):
    def setUp(self):
        self.shop = Shop()
        self.adapter = Shopping({}, env_factory=lambda **_: self.shop)

    def tearDown(self):
        self.assertEqual(self.shop.released, len(self.shop.runs))

    def test_direct_and_strict_success(self):
        student = Student(SEARCH, BLUE, BUY)
        source = self.adapter.sample(TASK, student)
        self.assertNotIn("参考解", str(student.requests))
        row = self.adapter.supervision(source)
        self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (1, 3))
        self.assertNotIn("内部奖励", str(row))
        self.assertIsNone(self.adapter.repair(TASK, source, Student()))
        terminal = source["terminal_result"]
        for key, wrong in (("reward_type", "valid_alternative_purchase"),
                           ("termination_reason", "wrong_purchase"), ("purchase_success", False),
                           ("reward_version", "v2"), ("reward_valid", False)):
            reward = dict(terminal["reward_detail"], **{key: wrong})
            invalid = dict(source, terminal_result=dict(terminal, reward_detail=reward))
            self.assertFalse(self.adapter.success(invalid), key)
            with self.assertRaises(ValueError):
                self.adapter.supervision(invalid)
        terminal["over"] = False
        self.assertFalse(self.adapter.success(source))

    def test_prefix_injection_fresh_observations_and_mask(self):
        # 学生使用不同 ID、不同 JSON 编码但动作等价，应在第二步才介入。
        search = call("search_products")
        search["tool_calls"][0]["function"]["arguments"] = json.dumps({"query": "T恤"})
        source = self.adapter.sample(TASK, Student(search, BLACK, BUY))
        client = Student(BUY)
        branch = self.adapter.repair(TASK, source, client)
        self.assertEqual(len(client.requests), 1)
        self.assertNotIn("历史观察", str(client.requests))
        self.assertIn("已执行 click[蓝]", client.requests[0][-1]["content"])
        self.assertEqual(self.shop.runs[-1], ["search[T恤]", "click[蓝]", "click[Buy Now]"])
        row = self.adapter.supervision(branch)
        self.assertEqual((row["supervise_from_step"], row["supervised_actions"]), (2, 2))
        self.assertFalse(branch["terminal_correction"])

    def test_first_mismatch_and_terminal_are_allowed(self):
        source = self.adapter.sample(TASK, Student(QUIT))
        branch = self.adapter.repair(TASK, source, Student(BLUE, BUY))
        self.assertEqual(self.adapter.supervision(branch)["supervised_actions"], 3)
        source = self.adapter.sample(TASK, Student(SEARCH, BLUE, QUIT))
        client = Student()
        branch = self.adapter.repair(TASK, source, client)
        self.assertTrue(branch["terminal_correction"])
        self.assertFalse(client.requests)
        self.assertEqual(self.adapter.supervision(branch)["supervised_actions"], 1)

    def test_guard_and_think_do_not_desynchronize_the_mask(self):
        illegal = call("select_option", value="不存在")
        source = self.adapter.sample(TASK, Student(SEARCH, illegal, BLUE, BUY))
        self.assertEqual(len(source["blocked_tool_calls"]), 1)
        row = self.adapter.supervision(source)
        self.assertEqual(row["supervised_actions"], 3)
        self.assertNotIn("不存在", str(row["messages"]))
        source = self.adapter.sample(TASK, Student(call("think", note="note"), QUIT))
        self.assertEqual(self.shop.runs[-1], ["finish[no_suitable_product]"])
        branch = self.adapter.repair(TASK, source, Student(BLUE, BUY))
        self.assertEqual(branch["supervise_from_step"], 1)

    def test_missing_step_and_unavailable_reference(self):
        source = self.adapter.sample(TASK, Student(SEARCH, ContextBudgetError("too long")))
        self.assertIsNone(self.adapter.infrastructure_error(source))
        branch = self.adapter.repair(TASK, source, Student(BUY))
        self.assertEqual(self.adapter.supervision(branch)["supervise_from_step"], 2)
        self.assertIsNone(self.adapter.repair(dict(TASK, messages=[SEARCH]), source, Student()))
        self.assertIsNone(self.adapter.repair(dict(TASK, messages=[SEARCH, call("view_features")]),
                                              source, Student()))
        self.shop.page = "环境变化"
        self.assertIsNone(self.adapter.repair(TASK, source, Student()))
        with self.assertRaises(ValueError):
            self.adapter.repair(dict(TASK, task_id=13), source, Student())

    def test_replay_and_infrastructure(self):
        self.assertTrue(self.adapter.success(self.adapter.replay(TASK)))
        source = self.adapter.sample(TASK, Student(TimeoutError("service unavailable")))
        self.assertIn("TimeoutError", self.adapter.infrastructure_error(source))
        self.assertIsNone(self.adapter.repair(TASK, source, Student()))
        failed = self.adapter.sample(TASK, Student(SEARCH, BLACK, BUY))
        branch = self.adapter.repair(TASK, failed, Student(TimeoutError("service unavailable")))
        self.assertIn("TimeoutError", self.adapter.infrastructure_error(branch))
