"""轮次训练的工具动作掩码、尾批和超长隔离。无需加载权重。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi.training.iterative import ActionDataset, EpochSampler, Settings, action_tokens


class CharTemplate:
    """用每个字符一个 token 的小模板测监督边界。"""

    def __call__(self, text, add_special_tokens):
        return {"input_ids": list(text.encode("utf-8"))}

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
        parts = []
        for msg in messages:
            content = msg.get("content", "")
            for call in msg.get("tool_calls", []):
                fn = call["function"]
                content += fn["name"] + fn["arguments"].get("value", "")
            parts.append(f'{msg["role"]}:{content};')
        return "".join(parts) + ("assistant:" if add_generation_prompt else "")


def shopping_row(first=1):
    def call(name, **kwargs):
        fn = {"name": name, "arguments": json.dumps(kwargs)}
        return {"role": "assistant", "tool_calls": [{"function": fn}]}

    return dict(task_id=7, supervise_from_step=first, messages=[
        dict(role="system", content="rules"), dict(role="user", content="goal"),
        call("open_product"), dict(role="tool", content="observation"),
        call("select_option", value="blue"), dict(role="tool", content="feedback"),
        call("buy_now"), dict(role="tool", content="done"),
    ])


class IterativeTrainingTests(unittest.TestCase):
    def test_tool_masks_for_direct_repair_and_terminal(self):
        for first, expected in [(1, "open_product;select_optionblue;buy_now;"),
                                (2, "select_optionblue;buy_now;"), (3, "buy_now;")]:
            row = shopping_row(first)
            before = json.dumps(row)
            ids, mask = action_tokens(row, CharTemplate(), 512)
            self.assertEqual(bytes(x for x, flag in zip(ids, mask, strict=True) if flag).decode(), expected)
            self.assertEqual(json.dumps(row), before)

    def test_reject_invalid_mask_or_tool(self):
        for bad in [0, 4, True, 1.0]:
            with self.assertRaises(ValueError):
                action_tokens(shopping_row(bad), CharTemplate(), 512)
        with self.assertRaisesRegex(ValueError, "计数"):
            action_tokens(dict(shopping_row(2), supervised_actions=1), CharTemplate(), 512)
        row = shopping_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = "[]"
        with self.assertRaises(ValueError):
            action_tokens(row, CharTemplate(), 512)

    def test_demo_and_failed_prefix_receive_no_loss(self):
        row = dict(supervise_from_step=7, supervised_actions=1, messages=[])
        for step in range(1, 8):
            row["messages"] += [{"role": "user", "content": "state"},
                                {"role": "assistant", "content": f"step{step}"}]
        ids, mask = action_tokens(row, CharTemplate(), 512)
        self.assertEqual(bytes(x for x, flag in zip(ids, mask, strict=True) if flag).decode(), "step7;")

    def test_overlength_is_counted_and_never_truncated(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "rows.jsonl"
            rows = [shopping_row(), shopping_row()]
            rows[1]["task_id"] = 9
            rows[1]["messages"][1]["content"] *= 600
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            data = ActionDataset(path, CharTemplate(), Settings("shopping", 512))
            self.assertEqual(len(data), 1)
            self.assertEqual(data.report["input_rows"], 2)
            self.assertEqual(data.report["train_rows"], 1)
            self.assertEqual(data.report["overlength"][0]["task_id"], 9)
            self.assertGreater(data.report["overlength"][0]["tokens"], 512)
            self.assertEqual(data[None]["loss_mask"].sum().item(), 0)
            self.assertGreater(data[0]["loss_mask"].sum().item(), 0)

    def test_no_lost_or_repeated_samples_even_with_tail(self):
        for size, world in [(1, 4), (18, 4), (783, 1), (800, 8)]:
            ranks = [EpochSampler(size, rank, world, 42) for rank in range(world)]
            for epoch in range(2):
                for sampler in ranks:
                    sampler.set_epoch(epoch)
                steps = list(zip(*ranks, strict=True))
                actual = [i for step in steps for i in step if i is not None]
                self.assertEqual(sorted(actual), list(range(size)))
                self.assertLess(len(steps) * world - len(actual), world)

    def test_topology_guard(self):
        with self.assertRaises(ValueError):
            Settings("shopping", 1024, global_batch=5, nodes=2, gpus_per_node=2)
