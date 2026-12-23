"""两道训练题，模拟外部 Agent 单步调用，实际执行轨迹处理、回放及晋级。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from rsi.correction.replay import replay
from rsi.correction.failed_sources import select_sources
from rsi.loop.controller import Backend, Loop, weights
from rsi.loop.files import digest, read, write
from rsi_agent.sample_worker import collect_raw
from rsi_agent.shopping import ShoppingRound
from rsi_agent.session import Session
from rsi_agent.trajectories import get_trajectories


STAGES = ["evaluate_best", "sample", "get_trajectories", "score_trajectories", "diagnose",
          "continue_trajectories", "build_sft", "train_sft", "evaluate_candidate"]


class TestShoppingRound(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = self.root / "questions.jsonl"
        train.write_text('{"task_id":1}\n{"task_id":2}\n', encoding="utf-8")
        self.cfg = dict(
            base=str(self.root / "base"), seed=42, data={"train": str(train)},
            sizes=dict(train=2, validation=4, test=4), sampling=dict(correction="teacher_step"),
            teacher=dict(concurrency=1, timeout=1), training=dict(epochs=3), direct_success_ratio=0,
            promotion=dict(min_gain_pp=1, min_retention=0.8, submit=0.6, accept=0.7, stall_limit=4),
        )
        state = dict(best=0, weights=None, completed=0, stalls=0, tested=[], status="ready", phase="init")
        self.run_round = ShoppingRound(self.root, self.cfg, state, limit=1, key="mock")
        self.scores = {"r000": [11, 12], "r001": [11, 12, 13]}
        self.acceptance = [21, 22, 23]
        self.tested = []
        self.enterContext(patch.object(Loop, "protocol", return_value={"config": self.cfg}))

        # 题 1 初采成功，题 2 从第二步纠正，保留原来的监督起点。
        adapter = Mock()
        adapter.question.side_effect = lambda task: task
        adapter.infrastructure_error.return_value = None
        adapter.sample.side_effect = lambda task, client: dict(
            task, trajectory_id=str(task["task_id"]), success=task["task_id"] == 1,
            messages=[{"role": "user", "content": "shoes"}], steps=[{"step": 1}, {"step": 2}])
        adapter.success.side_effect = lambda trace: trace["success"]
        adapter.apply_correction.side_effect = lambda task, trace, client, fix: dict(
            task, success=True, source_trajectory_id=trace["trajectory_id"], terminal_correction=False,
            corrected_step=fix.step, supervise_from_step=fix.step)
        adapter.supervision.side_effect = lambda trace: dict(
            task_id=trace["task_id"], supervised_actions=1, supervise_from_step=trace.get("supervise_from_step", 1))
        self.adapter = adapter
        self.enterContext(patch("rsi_agent.shopping.make_adapter", return_value=adapter))
        self.enterContext(patch("rsi.loop.teacher_round.make_adapter", return_value=adapter))
        self.enterContext(patch("rsi.correction.replay.make_adapter", return_value=adapter))
        self.enterContext(patch("rsi.correction.replay.Policy"))
        self.enterContext(patch("rsi_agent.teacher.payload", return_value={}))
        self.enterContext(patch("rsi.correction.teacher_requests.parse_diagnosis", return_value=dict(
            step=2, tool="search_products", arguments={"query": "shoes"})))
        self.send = self.enterContext(patch("rsi_agent.teacher.send", return_value=dict(
            status="received", finish="stop", content="{}")))
        self.enterContext(patch.object(Backend, "_execute", side_effect=self.worker))

    def worker(self, path, module, *args):
        if module == "rsi_agent.sample_worker":
            return collect_raw(read(args[0]), self.adapter, Mock())
        if module == "rsi.training.merge":
            for file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
                write(args[-1] / file, {"mock": True})
            return
        if module == "rsi.loop.repair_worker":
            self.assertEqual(args, (path.parent, "--round"))
            return replay(args[0], current_round=True)
        if module == "rsi.training.iterative":
            opts = dict(zip(args[::2], args[1::2]))
            rows = len(opts["--data"].read_text(encoding="utf-8").splitlines())
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                write(path / "adapter" / name, {"mock": True})
            write(path / "summary.json", dict(
                seed=opts["--seed"], parent=str(opts["--adapter"]) if "--adapter" in opts else None,
                base=opts["--base"], steps=1, input_rows=rows,
                train_rows=rows, supervised_tokens=8, overlength=[]))
            return
        self.assertEqual(module, "rsi.loop.engine")
        job = read(args[0])
        split = job["split"]
        version = path.parent.name
        if split == "test":
            self.tested.append(version)
            correct = self.acceptance
        else:
            self.assertEqual(split, "validation")
            correct = self.scores[version]
        write(path / "summary.json", dict(split=split, total=4, correct=correct))

    def assert_unscored(self):
        train = self.run_round.train
        self.assertEqual(len(list(train.glob("tasks/*/sample.json"))), 2)
        self.assertFalse(list(train.glob("tasks/*/result.json")))
        self.assertFalse((train / "initial.json").exists())
        self.assertFalse((train / "selection.json").exists())
        self.adapter.success.assert_not_called()
        self.send.assert_not_called()

    def step(self, name, *, grant=False, retry=False, args=None):
        """每次重建会话，检查一个调用只提交一个事件，切轮后回执仍指向原轮次。"""
        session = Session(self.root, self.cfg, limit=1 if grant else 0, teacher_key="mock" if grant else None)
        status = session.view()
        self.assertNotIn("receipt", status)
        number = status["round"]
        path = self.root / f"r{number:03d}/agent.json"
        previous = read(path)["events"] if path.exists() else []
        if retry:
            self.assertEqual(status["pending"], name)
            view = session.execute("retry", expected_round=number)
        else:
            view = session.execute("call", name=name, args=args or {}, expected_round=number)
        events = read(path)["events"]
        self.assertEqual(len(events), len(previous) + 1)
        self.assertEqual(events[:-1], previous)
        self.assertEqual(events[-1]["tool"], name)
        self.assertEqual(view["receipt"], dict(round=number, tool=name, result=events[-1]["result"]))
        self.assertNotIn("receipt", session.view())
        return view

    def steps(self, names, *, grant=False):
        # 仅供测试按显式清单调用。工具端不会替调用方决定下一步。
        for name in names:
            view = self.step(name, grant=grant)
        return view

    def through_validation(self, ratio=0):
        self.cfg["direct_success_ratio"] = ratio
        write(self.root / "protocol.json", dict(config=self.cfg))
        run = self.run_round
        run.evaluate_best()
        self.assertEqual(run.sample(), {"total": 2})
        self.assert_unscored()
        self.assertFalse((run.train / "trajectories.jsonl").exists())
        self.assertEqual(run.get_trajectories()["total"], 2)
        self.assert_unscored()
        self.assertEqual(run.score_trajectories()["selected"], 1)
        self.send.assert_not_called()
        self.assertEqual(run.diagnose()["counts"], {"diagnosed": 1})
        run.diagnose()
        self.send.assert_called_once()
        self.assertEqual(run.continue_trajectories()["examples"], 1)
        expected = [(2, 2), (1, 1)] if ratio else [(2, 2)]
        self.assertEqual(run.build_sft()["examples"], len(expected))
        rows = (run.train / "train.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([(r["task_id"], r["supervise_from_step"]) for r in map(json.loads, rows)], expected)
        self.assertEqual(run.train_sft()["trained"], len(expected))
        self.assertEqual(read(run.folder / "fit/train-config.json")["epochs"], self.cfg["training"]["epochs"])
        return run.evaluate_candidate()

    def test_promoted_and_accepted(self):
        self.assertTrue(self.through_validation(ratio=0.5)["promoted"])
        self.run_round.evaluate_acceptance()
        self.assertEqual(self.tested, ["r001"])
        result = self.run_round.commit_round()
        self.assertEqual(result, dict(best=1, status="accepted", stalls=0))
        self.assertEqual(self.tested, ["r001"])
        self.assertEqual(read(self.root / "state.json")["weights"], weights(self.root / "r001/fit/adapter"))
        self.assertEqual(self.run_round.merge(), dict(exported=True, best=1))
        self.assertTrue((self.root / "rsi-final-merged/merge_manifest.json").is_file())

    def test_low_retention_cannot_trigger_test(self):
        # 候选正确率达到送验线，但丢失一半原先正确的题，旧 Best 仍低于送验线。
        self.scores["r001"] = [12, 13, 14]
        self.assertEqual(self.through_validation()["reasons"], ["retention"])
        self.assertEqual(self.run_round.commit_round(), dict(best=0, status="ready", stalls=1))
        self.assertEqual(self.tested, [])
        self.assertNotIn("acceptance", read(self.root / "r001/decision.json"))
        with self.assertRaises(ValueError):
            self.run_round.merge()

    def test_failed_acceptance_keeps_promoted_best(self):
        self.acceptance = [21, 22]
        self.assertTrue(self.through_validation()["promoted"])
        self.run_round.evaluate_acceptance()
        self.assertEqual(self.run_round.commit_round(), dict(best=1, status="ready", stalls=0))
        self.assertEqual(read(self.root / "state.json")["tested"], [1])
        self.assertFalse(read(self.root / "r001/decision.json")["acceptance"]["passed"])

    def test_commit_does_not_run_acceptance(self):
        self.assertTrue(self.through_validation()["eligible_for_acceptance"])
        with self.assertRaises(ValueError):
            self.run_round.commit_round()
        self.assertFalse((self.root / "r001/decision.json").exists())
        self.assertEqual(self.tested, [])

    def test_explicit_calls_across_restarts(self):
        self.cfg["direct_success_ratio"] = 0.5
        self.cfg["training"]["epochs"] = 2
        view = self.steps(STAGES[:3])
        self.assertEqual(list(view["results"]), STAGES[:3])
        self.assertEqual(view["available"], ["score_trajectories"])
        self.assert_unscored()
        # 本地分页获取原文不会推进状态或判分。
        train = self.run_round.train
        page = get_trajectories(train, offset=1, limit=1)
        self.assertEqual(page["items"], [read(train / "tasks/00001/sample.json")])
        self.assertEqual(get_trajectories(train, task_id=2), page)
        self.assert_unscored()

        view = self.steps(STAGES[3:], grant=True)
        self.assertEqual(view["receipt"]["result"]["selected_version"], 1)
        self.assertTrue(view["receipt"]["result"]["eligible_for_acceptance"])
        self.assertEqual(view["available"], ["evaluate_acceptance"])
        for name in ("commit_round", "merge"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.step(name)
        self.assertEqual(self.tested, [])
        view = self.step("evaluate_acceptance")
        self.assertEqual(view["receipt"]["result"], {"evaluated": True, "version": 1})
        self.assertEqual(view["available"], ["commit_round"])
        self.assertEqual(self.tested, ["r001"])
        self.assertFalse((self.root / "r001/decision.json").exists())
        view = self.step("commit_round")
        self.assertEqual(view["available"], ["merge"])
        self.assertFalse(view["exported"])
        self.assertFalse((self.root / "rsi-final-merged").exists())
        view = self.step("merge")
        self.assertEqual(self.tested, ["r001"])
        self.assertEqual(list(view["results"]), STAGES + ["evaluate_acceptance", "commit_round", "merge"])
        self.assertEqual((view["best"], view["completed"], view["exported"]), (1, 1, True))
        self.assertEqual(view["history"][0]["trained_mix"]["direct_success_ratio"], 0.5)
        self.assertEqual(view["history"][0]["epochs"], 2)
        self.assertEqual(self.adapter.sample.call_count, 2)
        self.send.assert_called_once()
        for private in ("task_id", "direct_ids", '"acceptance":', str(self.root)):
            self.assertNotIn(private, json.dumps(view))

    def test_rejected_candidate_skips_acceptance_when_best_below_threshold(self):
        self.scores["r001"] = [12, 13, 14]
        view = self.steps(STAGES, grant=True)
        self.assertEqual(view["available"], ["commit_round"])
        with self.assertRaises(ValueError):
            self.step("evaluate_acceptance")
        view = self.step("commit_round")
        self.assertEqual((view["round"], view["best"], view["stalls"]), (2, 0, 1))
        self.assertEqual(view["receipt"]["round"], 1)
        self.assertEqual(self.tested, [])

    def test_rejected_candidate_can_only_submit_eligible_best(self):
        self.scores["r000"] = [11, 12, 13]
        self.acceptance = [21, 22]
        view = self.steps(STAGES, grant=True)
        self.assertFalse(view["receipt"]["result"]["promoted"])
        self.assertEqual(view["receipt"]["result"]["selected_version"], 0)
        self.assertTrue(view["receipt"]["result"]["eligible_for_acceptance"])
        self.assertEqual(view["available"], ["evaluate_acceptance"])
        # 旧版本的未晋级回执只记录候选资格，续跑仍要送验原 Best。
        path = self.root / "r001/agent.json"
        journal = read(path)
        result = journal["events"][-1]["result"]
        result.pop("selected_version")
        result["eligible_for_acceptance"] = False
        write(path, journal)
        self.assertEqual(Session(self.root, self.cfg).view()["available"], ["evaluate_acceptance"])
        self.step("evaluate_acceptance")
        view = self.step("commit_round")
        self.assertEqual(self.tested, ["r000"])
        self.assertEqual((view["best"], view["status"]), (0, "ready"))

    def test_partial_sample_retries_only_missing_task(self):
        first = self.adapter.sample.side_effect
        self.adapter.sample.side_effect = [first({"task_id": 1}, None), TimeoutError(), first({"task_id": 2}, None)]
        self.step("evaluate_best")
        with self.assertRaises(TimeoutError):
            self.step("sample")
        self.assertFalse((self.run_round.train / "raw.json").exists())
        view = self.step("sample", retry=True)
        self.assertEqual(view["available"], ["get_trajectories"])
        self.assertEqual([c.args[0]["task_id"] for c in self.adapter.sample.call_args_list], [1, 2, 2])
        self.assert_unscored()

    def test_next_round_needs_new_calls_and_does_not_retest_same_best(self):
        self.acceptance = [21, 22]
        self.steps(STAGES, grant=True)
        self.step("evaluate_acceptance")
        first = self.step("commit_round")
        self.assertEqual((first["best"], first["round"], first["completed"]), (1, 2, 1))
        self.assertFalse((self.root / "r002").exists())
        # 本轮候选与 Best 持平。使用上轮 Best 续训，不能重新送验同一版本。
        self.scores["r002"] = self.scores["r001"]
        view = self.steps(STAGES, grant=True)
        self.assertEqual(view["available"], ["commit_round"])
        self.assertEqual(read(self.root / "r002/fit/summary.json")["parent"],
                         str(self.root / "r001/fit/adapter"))
        self.assertEqual(self.step("commit_round")["completed"], 2)
        self.assertEqual(self.tested, ["r001"])
        self.assertEqual(self.send.call_count, 2)

    def test_scoring_and_queries_use_only_the_merged_file(self):
        self.steps(STAGES[:2])
        train = self.run_round.train
        paths = sorted(train.glob("tasks/*/sample.json"))
        # 中英文、内嵌换行和 CRLF 均须保留，错例摘要与原 sample.json 一致。
        second = read(paths[1])
        second["messages"][0]["content"] = "运动鞋\nshoes"
        paths[1].write_bytes(json.dumps(second, ensure_ascii=False).encode() + b"\r\n")
        samples = [read(p) for p in paths]
        receipt = self.step("get_trajectories")["receipt"]["result"]
        merged = train / "trajectories.jsonl"
        self.assertFalse((train / "trajectories.json").exists())
        self.assertEqual(receipt, dict(total=2, file=merged.name, sha256=digest(merged),
                                      job_sha256=digest(train / "job.json")))
        self.assertEqual(merged.read_bytes(), b"".join(p.read_bytes() for p in paths))
        self.assertEqual([json.loads(row) for row in merged.read_bytes().splitlines()], samples)
        self.assert_unscored()
        # 若判分或查询重新打开单题文件，这里就会失败。
        for path in paths:
            path.rename(path.with_suffix(".saved"))
        self.assertEqual(get_trajectories(train, task_id=2)["items"], samples[1:])
        self.assertEqual(get_trajectories(train, offset=0, limit=2)["items"], samples)
        result = self.step("score_trajectories")["receipt"]["result"]
        self.assertEqual((result["direct"], result["selected"]), (1, 1))
        for path in paths:
            path.with_suffix(".saved").rename(path)
        self.assertEqual(read(train / "selection.json")["items"][0]["sha256"], digest(paths[1]))
        self.assertEqual(self.step("diagnose", grant=True)["receipt"]["result"]["total"], 1)

    def test_changed_or_incomplete_merged_file_never_publishes_scores(self):
        self.steps(STAGES[:3])
        train = self.run_round.train
        merged = train / "trajectories.jsonl"
        first, last = merged.read_bytes().splitlines(keepends=True)
        for i, damaged in enumerate([first, last + first, first + first, first + b"{", first + b"null\n"]):
            merged.write_bytes(damaged)
            with self.assertRaises(ValueError):
                get_trajectories(train, offset=0, limit=1)
            with self.assertRaises(ValueError):
                self.step("score_trajectories", retry=bool(i))
            self.assertFalse(list(train.glob("tasks/*/result.json")))
            self.assertFalse((train / "initial.json").exists())
            self.assertFalse((train / "selection.json").exists())
        merged.write_bytes(first + last)
        self.assertEqual(self.step("score_trajectories", retry=True)["receipt"]["result"]["selected"], 1)

    def test_receipt_binds_merged_file_to_job_and_never_falls_back_to_samples(self):
        self.steps(STAGES[:3])
        train = self.run_round.train
        path = train / "job.json"
        original = read(path)
        write(path, dict(original, seed=999))
        with self.assertRaisesRegex(ValueError, "初采任务不符"):
            get_trajectories(train)
        write(path, original)
        (train / "trajectories.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "缺少有效的 trajectories"):
            self.step("score_trajectories")
        self.assert_unscored()

    def test_merge_is_atomic_and_retry_does_not_overwrite_a_different_file(self):
        self.steps(STAGES[:2])
        train = self.run_round.train
        second = train / "tasks/00001/sample.json"
        original = read(second)
        write(second, dict(original, trajectory_id="1"))
        with self.assertRaisesRegex(ValueError, "重复"):
            self.step("get_trajectories")
        merged = train / "trajectories.jsonl"
        self.assertFalse(merged.exists())
        self.assertFalse(list(train.glob(".trajectories-*")))
        write(second, original)
        self.step("get_trajectories", retry=True)
        frozen = merged.read_bytes()
        self.assertEqual(self.run_round.get_trajectories()["sha256"], digest(merged))
        write(second, dict(original, steps=[]))
        with self.assertRaises(ValueError):
            self.run_round.get_trajectories()
        self.assertEqual(merged.read_bytes(), frozen)
        self.assert_unscored()

    def test_legacy_index_receipt_still_supports_queries_and_scoring(self):
        self.steps(STAGES[:2])
        train = self.run_round.train
        index = train / "trajectories.json"
        items = [dict(task_id=i, trajectory_id=str(i), sha256=digest(path))
                 for i, path in enumerate(sorted(train.glob("tasks/*/sample.json")), 1)]
        write(index, dict(total=2, job_sha256=digest(train / "job.json"), items=items))
        journal = train.parent / "agent.json"
        saved = read(journal)
        saved["events"].append(dict(tool="get_trajectories", result=dict(total=2, index_sha256=digest(index))))
        write(journal, saved)
        self.assertEqual(get_trajectories(train, task_id=2)["items"][0]["task_id"], 2)
        self.assertEqual(self.step("score_trajectories")["receipt"]["result"]["selected"], 1)
        self.assertFalse((train / "trajectories.jsonl").exists())

    def test_one_pass_selection_matches_original_including_unverifiable_and_guard(self):
        self.steps(STAGES[:2])
        train = self.run_round.train
        first = train / "tasks/00000/sample.json"
        second = train / "tasks/00001/sample.json"
        write(first, dict(read(first), success=False, terminal_result={"reward_detail": {"reward_valid": False}}))
        write(second, dict(read(second), blocked_tool_calls=["guard"]))
        self.step("get_trajectories")
        self.adapter.success.reset_mock()
        result = self.step("score_trajectories")["receipt"]["result"]
        self.assertEqual(self.adapter.success.call_count, 2)
        self.assertEqual((result["unverifiable"], result["with_guard"], result["selected"]), (1, 1, 1))
        expected = select_sources(train, self.cfg, [1], self.adapter, current_job=read(train / "job.json"))
        self.assertEqual(read(train / "selection.json"), expected)

    def test_build_still_checks_changed_source(self):
        self.steps(STAGES[:6], grant=True)
        train = self.run_round.train
        path = train / "tasks/00001/sample.json"
        write(path, dict(read(path), steps=[]))
        with self.assertRaises(ValueError):
            self.step("build_sft")
        self.assertFalse((train / "train.jsonl").exists())
        self.send.assert_called_once()

    def test_tools_do_not_read_history(self):
        with patch.object(Session, "history", return_value=[]) as history:
            session = Session(self.root, self.cfg)
            self.assertTrue(session.tools())
            history.assert_not_called()
            session.execute("call", name="sample")
            history.assert_called_once()

    def test_missing_teacher_grant_and_retry(self):
        view = self.steps(STAGES[:4])
        self.assertEqual(list(view["results"]), STAGES[:4])
        self.assertTrue(view["teacher_blocked"])
        self.assertEqual(view["available"], [])
        with self.assertRaises(ValueError):
            self.step("diagnose")
        self.send.assert_not_called()
        self.send.side_effect = TimeoutError()
        with self.assertRaises(RuntimeError):
            self.step("diagnose", grant=True, args={"reason": "已批准本批请求"})
        # 已有请求标记，只整理回执，不再派发。空训练集跳过 SFT 和候选评测。
        view = self.step("diagnose", retry=True)
        self.send.assert_called_once()
        self.assertEqual(view["results"]["diagnose"]["counts"], {"unknown": 1})
        view = self.steps(["continue_trajectories", "build_sft"])
        self.assertEqual(view["available"], ["commit_round"])
        self.assertEqual(self.step("commit_round")["stalls"], 1)
        self.assertFalse((self.root / "r001/fit").exists())

    def test_no_automatic_dispatch(self):
        for command in ("run", "auto"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                Session(self.root, self.cfg).execute(command)
        self.assertFalse((self.root / "state.json").exists())
        self.assertFalse((self.root / "r001/agent.json").exists())
        self.adapter.sample.assert_not_called()
        self.send.assert_not_called()

    def test_pause_and_step_order(self):
        session = Session(self.root, self.cfg)
        reason = {"reason": "检查运行条件"}
        self.assertTrue({"sample", "evaluate_best"} <= set(session.view()["available"]))
        for name, args in [("get_trajectories", {}), ("merge", reason), ("train_sft", reason), ("pause", {"reason": ""}),
                           ("evaluate_best", {"path": "/tmp"}), ("evaluate_best", {"allow_calls": 100})]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.step(name, args=args)
        with self.assertRaises(ValueError):
            session.execute("call", name="evaluate_best", args=reason, expected_round=2)
        self.assertEqual(self.step("pause", args=reason)["available"], [])
        self.assertIn("evaluate_best", Session(self.root, self.cfg).execute("resume")["available"])
        self.steps(STAGES[:2])
        with self.assertRaises(ValueError):
            self.step("score_trajectories")
        self.assert_unscored()

    def test_reject_overrides_even_with_valid_values(self):
        view = self.steps(STAGES[:6], grant=True)
        self.assertEqual(view["available"], ["build_sft"])
        with self.assertRaises(ValueError):
            self.step("build_sft", args={"direct_success_ratio": 0.5})
        view = self.step("build_sft")
        self.assertEqual(view["results"]["build_sft"]["mix"]["actual_ratio"], 0)
        with self.assertRaises(ValueError):
            self.step("train_sft", args={"epochs": 2})
        self.assertFalse((self.root / "r001/fit").exists())

    def test_commit_does_not_retrain_a_missing_candidate(self):
        self.through_validation()
        self.run_round.evaluate_acceptance()
        (self.root / "r001/fit/adapter/adapter_model.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_round.commit_round()
        self.assertFalse((self.root / "r001/decision.json").exists())
