"""手写历史轨迹检验教师输入、动作步号、证据和结果隔离。无需模型或模拟器。"""
from importlib.util import find_spec
import json
import unittest

from rsi.correction.shopping_teacher import action_for, build_messages, parse_diagnosis


if find_spec("shopping_grpo") is None:
    raise unittest.SkipTest("需将购物项目 src 加入 PYTHONPATH")


def call(tool, args):
    return {"role": "assistant", "content": "不可见推理", "reasoning_content": "内部思考",
            "tool_calls": [{"id": "私有编号", "function": {"name": tool, "arguments": args}}]}


SEARCH = call("search_products", {"query": "跑步鞋"})
OPEN = call("open_product", '{"asin":"0012345678"}')
BUY = call("buy_now", {})
BLACK = call("select_option", {"value": "黑色"})
BLUE = call("select_option", {"value": "蓝色"})
RESULTS = {"role": "tool", "content": "1|0012345678|95.0|运动鞋\n搜索功能是否可用: False"}
DETAIL = {"role": "tool", "content": '搜索功能是否可用: False\n可点击的按钮: ["蓝色","黑色","Buy Now"]'}
REFERENCE = {"task_id": 12, "messages": [
    call("search_products", {"query": "运动鞋"}), {"role": "tool", "content": "参考页面"},
    OPEN, BLUE, BUY,
]}
FAILED = {"task_id": 12, "status": "done", "terminal_result": {
    "reward_detail": {"reward_type": "wrong_purchase", "gold_asin": "内部真值"}},
    "messages": [
        {"role": "system", "content": "私有系统提示"}, {"role": "user", "content": "要蓝色跑步鞋"},
        SEARCH, RESULTS, OPEN, DETAIL, BLACK, DETAIL, BUY, {"role": "tool", "content": "内部终局"},
    ]}
FIX = dict(step=3, reason="与目标颜色冲突", evidence="蓝色跑步鞋",
           tool="select_option", arguments={"value": "蓝色"})


class ShoppingTeacherTests(unittest.TestCase):
    def test_visible_messages_only_and_same_training_task(self):
        messages = build_messages(REFERENCE, FAILED)
        data = json.loads(messages[1]["content"])
        self.assertEqual(data["failure"], "wrong_purchase")
        self.assertEqual(data["student"][2]["page"], DETAIL["content"])
        self.assertEqual(data["reference"][1]["arguments"], {"asin": "0012345678"})
        for private in ("私有编号", "私有系统提示", "内部终局", "内部真值", "内部思考", "不可见推理", "参考页面"):
            self.assertNotIn(private, str(messages))
        with self.assertRaises(ValueError):
            build_messages(dict(REFERENCE, task_id=22), FAILED)
        with self.assertRaises(ValueError):
            build_messages(REFERENCE, dict(FAILED, split="validation"))

    def test_semantic_mistake_after_harmless_query_difference(self):
        text = json.dumps(FIX, ensure_ascii=False)
        for raw in (text, "<think>隐藏</think>\n```json\n" + text + "\n```"):
            result = parse_diagnosis(raw, FAILED)
            self.assertEqual(result, FIX)
            correction = action_for(result)
            self.assertEqual(correction.step, 3)
            self.assertEqual(correction.action["content"], "")
            self.assertNotIn(FIX["reason"], str(correction.action))
            fn = correction.action["tool_calls"][0]["function"]
            self.assertEqual(json.loads(fn["arguments"]), FIX["arguments"])

    def test_first_step_and_terminal_are_permitted(self):
        for step, tool, args in ((1, "search_products", {"query": "蓝色跑步鞋"}),
                                 (2, "open_product", {"asin": "0012345678"}),
                                 (3, "buy_now", {})):
            trace = FAILED
            if step == 2:
                turns = list(FAILED["messages"])
                turns[4] = call("open_product", {"asin": "8765432100"})
                trace = dict(FAILED, messages=turns)
            obj = dict(FIX, step=step, tool=tool, arguments=args)
            self.assertEqual(parse_diagnosis(json.dumps(obj), trace), obj)

    def test_guard_counts_as_an_assistant_action_and_notes_are_hidden(self):
        guard = {"role": "tool", "runtime_action_guard": True, "content": "动作被拒"}
        extra = [BLACK, guard, call("think", {"note": "思考笔记"}), {"role": "tool", "content": "思考笔记"}]
        turns = FAILED["messages"][:6] + extra + FAILED["messages"][6:]
        data = json.loads(build_messages(REFERENCE, dict(FAILED, messages=turns))[1]["content"])
        self.assertTrue(data["student"][2]["rejected"])
        self.assertEqual(data["student"][4]["step"], 5)
        self.assertNotIn("思考笔记", str(data))

    def test_insufficient_or_illegal_diagnosis_does_not_fall_back(self):
        for raw in (None, "invalid", "[]", '{"step":null}', '{}'):
            self.assertIsNone(parse_diagnosis(raw, FAILED))
        for change in (dict(step=True), dict(step=0), dict(step=5), dict(evidence="内部终局"),
                       dict(step=2, evidence="Buy Now"), dict(tool="think", arguments={"note": "无"}),
                       dict(arguments={"value": "黑色"}), dict(arguments={"value": "绿色"}),
                       dict(tool="open_product", arguments={"asin": "0012345678"}),
                       dict(tool="search_products", arguments={"query": "蓝色跑步鞋"}),
                       dict(arguments={"value": "蓝色", "extra": 1}), dict(tool="buy_now")):
            with self.subTest(change=change):
                self.assertIsNone(parse_diagnosis(json.dumps(dict(FIX, **change)), FAILED))
