"""使用本地张量替身检查 Shopping 推理的模板、解码与工具协议。"""
from importlib.util import find_spec
import json
import unittest
from unittest.mock import Mock, patch

if find_spec("shopping_grpo") is None:
    raise unittest.SkipTest("购物项目 src 未加入 PYTHONPATH")

import torch
from shopping_grpo.environment.context import ContextBudgetError
from shopping_grpo.environment.tools import SHOP_TOOL_SCHEMAS

from rsi.tasks.shopping.inference import build_client, parse_assistant


OPEN = """<tool_call>
<function=open_product>
<parameter=asin>
0012345678
</parameter>
</function>
</tool_call>"""
BUY = "<tool_call><function=buy_now></function></tool_call>"


class ShoppingInferenceTests(unittest.TestCase):
    def setUp(self):
        self.template = Mock()
        self.template.tokenizer.eos_token_id = 248046
        self.template.tokenizer.pad_token_id = 248044
        self.template.tokenizer.return_value = {"input_ids": [11, 12, 13]}
        self.template.tokenizer.decode.return_value = OPEN
        self.model = Mock(device="cpu")
        self.model.generation_config.eos_token_id = 248046
        self.model.generate.return_value = torch.tensor([[11, 12, 13, 21, 22]])

    def test_parser_rejects_malformed_and_preserves_product_id(self):
        calls = parse_assistant(OPEN + BUY)["tool_calls"]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"asin": "0012345678"})
        self.assertEqual(calls[1]["function"]["name"], "buy_now")
        self.assertEqual(calls[1]["function"]["arguments"], "{}")
        for invalid in (BUY[:-1], BUY.replace("buy_now", "search_products"),
                        BUY.replace("</function>", "unexpected</function>"), "我已完成购买"):
            self.assertNotIn("tool_calls", parse_assistant(invalid))

    @patch("shopping_grpo.evaluation.rollout.urlopen", side_effect=AssertionError("禁止访问网络"))
    def test_sampling_is_local_and_renders_previous_calls_once(self, _request):
        client = build_client(self.model, self.template, {"max_tokens": 42}, 0.6)
        history = [parse_assistant(OPEN)]
        result = client.complete(history, SHOP_TOOL_SCHEMAS)
        self.assertEqual(result, parse_assistant(OPEN))
        self.template.apply_chat_template.assert_called_once()
        previous = self.template.apply_chat_template.call_args.args[0][0]
        self.assertIsInstance(previous["tool_calls"][0]["function"]["arguments"], dict)
        self.assertIsInstance(history[0]["tool_calls"][0]["function"]["arguments"], str)
        kwargs = self.model.generate.call_args.kwargs
        self.assertEqual(kwargs["eos_token_id"], [248046, 248044])
        self.assertEqual(kwargs["max_new_tokens"], 42)
        self.assertEqual(kwargs["temperature"], 0.6)
        self.assertEqual((kwargs["do_sample"], kwargs["top_p"], kwargs["top_k"]), (True, 1.0, 0))
        self.assertEqual(self.template.tokenizer.decode.call_args.args[0].tolist(), [21, 22])
        self.assertEqual(client.observation_token_counter("商品信息"), 3)

    def test_sampling_parameters_reach_local_backend(self):
        client = build_client(self.model, self.template, {"top_p": 0.8, "top_k": 10}, 0.4)
        client.complete([], [])
        kwargs = self.model.generate.call_args.kwargs
        self.assertEqual((kwargs["temperature"], kwargs["top_p"], kwargs["top_k"]), (0.4, 0.8, 10))

    def test_greedy_context_and_model_errors(self):
        config = {"max_tokens": 4, "context_safety_margin": 1, "context_window": 7}
        short = build_client(self.model, self.template, config, 0)
        with self.assertRaises(ContextBudgetError):
            short.complete([], [])
        self.model.generate.assert_not_called()
        greedy = build_client(self.model, self.template, {}, 0)
        greedy.complete([], [])
        self.assertFalse(self.model.generate.call_args.kwargs["do_sample"])
        self.model.generate.side_effect = RuntimeError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            greedy.complete([], [])
