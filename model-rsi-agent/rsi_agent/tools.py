"""工具目录和输入依赖。这里不选择工具，外部 Agent 在 Skill 中读取执行顺序。"""

# 只描述真正的数据依赖。例如主评和初采都可以直接读取 Best。
REQUIRES = {
    "evaluate_best": set(),
    "sample": set(),
    "get_trajectories": {"sample"},
    "score_trajectories": {"get_trajectories"},
    "diagnose": {"score_trajectories"},
    "continue_trajectories": {"diagnose"},
    "build_sft": {"continue_trajectories"},
    "train_sft": {"build_sft"},
    "evaluate_candidate": {"evaluate_best", "train_sft"},
}

DESCRIPTIONS = {
    "evaluate_best": "评测或复用当前 Best 的晋级集结果",
    "sample": "全量采样并保存原始训练轨迹",
    "get_trajectories": "按题单顺序将全部初采轨迹合并为 trajectories.jsonl，每行一条完整轨迹",
    "score_trajectories": "逐行读取 trajectories.jsonl，按 gold_purchase 判分并筛选可验证错例",
    "diagnose": "由教师定位首错并给出一个纠正动作",
    "continue_trajectories": "回放至首错，纠正后由学生自主续写一次",
    "build_sft": "按冻结配比构造监督数据",
    "train_sft": "按冻结参数从 Best 训练候选 LoRA",
    "evaluate_candidate": "在同一晋级集上评测候选，计算增益和保持率",
    "evaluate_acceptance": "只评测符合送验门槛且此前未送验的选定版本",
    "commit_round": "只核对已有结果，按原规则提交本轮",
    "merge": "合并已通过独立验收的 Best",
    "pause": "手动暂停系列",
}


def available(view):
    """返回所有具备输入且满足权限的工具。列表顺序不表示优先级。"""
    if view["pending"] or view["paused"]:
        return []
    if view["status"] == "accepted":
        return [] if view["exported"] else ["merge"]
    if view["status"] != "ready":
        return []
    done = view["results"]
    allowed = {name for name, inputs in REQUIRES.items() if name not in done and inputs <= done.keys()}
    if view["teacher_blocked"]:
        allowed.discard("diagnose")

    # 没有可训练样本时直接保留 Best。只有应送验的版本才需要独立验收回执。
    empty = "build_sft" in done and not done["build_sft"]["examples"]
    if empty:
        allowed.discard("train_sft")
    if "evaluate_candidate" in done or (empty and "evaluate_best" in done):
        selected = done.get("evaluate_candidate", done["evaluate_best"])
        # 旧回执只给出候选资格。未晋级时须查原 Best，才能接着执行旧轮次。
        if "selected_version" not in selected and not selected.get("promoted"):
            selected = done["evaluate_best"]
        if selected["eligible_for_acceptance"] and "evaluate_acceptance" not in done:
            allowed.add("evaluate_acceptance")
        else:
            allowed.add("commit_round")
    return sorted(allowed - done.keys())


def schema(name):
    params = dict(type="object", properties={}, additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=DESCRIPTIONS[name], parameters=params))


def validate(view, name, arguments):
    manual_pause = name == "pause" and not (view["paused"] or view["pending"]) and view["status"] == "ready"
    if not manual_pause and name not in available(view):
        raise ValueError("工具缺少输入、已执行或未获授权，请核对 status 的 available、pending 和 teacher_blocked")
    if not isinstance(arguments, dict) or arguments.keys() - {"reason"}:
        raise ValueError("请在新系列首次调用时使用 --set 或 --config 指定训练参数")
    reason = arguments.get("reason", DESCRIPTIONS[name])
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 300:
        raise ValueError("reason 应为 1 至 300 字")
    params = {}
    if name == "build_sft":
        params["direct_success_ratio"] = view["defaults"]["direct_success_ratio"]
    if name == "train_sft":
        params["epochs"] = view["defaults"]["epochs"]
    return reason.strip(), params
