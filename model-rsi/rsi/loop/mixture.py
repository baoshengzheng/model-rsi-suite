"""固定所有成功纠正样本，只调整初采成功在最终训练文件中的条数占比。"""
from fractions import Fraction
from hashlib import sha256
import json



def ratio_value(value):
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError("direct_success_ratio 必须满足 0 <= p < 1，例如 0.2 表示 20%")
    return float(value) or 0.0


def requested_count(repaired, ratio):
    # D / (R + D) = p。用十进制有理数做四舍五入，避免恰好半条时受浮点误差影响。
    p = Fraction(str(ratio_value(ratio)))
    return int(repaired * p / (1 - p) + Fraction(1, 2))


def trained_mix(mix, fit):
    """按训练器实际剔除的题号统计配比，不把超长隔离的样本算进训练量。"""
    direct = {str(k) for k in mix["direct_ids"]}
    dropped = {str(item["task_id"]) for item in fit["overlength"]}
    count = len(direct - dropped)
    total = fit["train_rows"]
    return dict(direct=count, repaired=total - count, direct_success_ratio=count / total if total else 0.0)


def build_mix(repaired, output, pool, adapter, ratio, seed):
    """pool 是题号到初采文件的映射，每题最多一次。纠正行原样复制，保留原掩码。"""
    from .files import digest, read, write

    ratio = ratio_value(ratio)
    stats = read(repaired / "summary.json")
    source = repaired / "train.jsonl"
    if digest(source) != stats["data_sha256"]:
        raise ValueError("纠正训练数据摘要不符")
    output.mkdir(exist_ok=True, parents=True)
    target = output / "train.jsonl"
    if source.resolve() == target.resolve():
        raise ValueError("不能覆盖原始纠正数据")
    tmp = output / ".mix.partial"
    repaired_ids = set()
    direct_ids, sources = [], []
    actions = 0
    with tmp.open("wb") as dest, source.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["task_id"])
            if key in repaired_ids or row["supervised_actions"] < 1 or row["supervise_from_step"] < 1:
                raise ValueError(f"纠正训练行重复或掩码无效 | {key}")
            repaired_ids.add(key)
            actions += row["supervised_actions"]
            dest.write(line if line.endswith(b"\n") else line + b"\n")
        n = len(repaired_ids)
        if n != stats["examples"] or n != stats["counts"].get("repaired", 0):
            raise ValueError("纠正成功数与训练文件不一致")
        wanted = requested_count(n, ratio)
        # 排序只依赖种子和题号。增加比例时，保留旧子集中的所有题。
        candidates = {str(k): path for k, path in pool.items() if str(k) not in repaired_ids}
        order = sorted(candidates, key=lambda k: sha256(f"{seed}/direct/{k}".encode()).digest())
        for k in order[:wanted]:
            path = candidates[k]
            trace = read(path)
            if (path.name != "sample.json" or str(trace["task_id"]) != k
                    or trace.get("split", "train") != "train" or not adapter.success(trace)
                    or any(name in trace for name in ("corrected_step", "source_trajectory_id", "supervise_from_step"))):
                raise ValueError(f"非原始训练题直接成功轨迹 | {k}")
            example = adapter.supervision(trace)
            if (str(example["task_id"]) != k or example["supervise_from_step"] != 1
                    or example["supervised_actions"] <= 0):
                raise ValueError(f"直接成功轨迹的监督范围错误 | {k}")
            direct_ids.append(example["task_id"])
            sources.append(dict(task_id=trace["task_id"], trajectory_id=trace["trajectory_id"],
                                path=str(path), sha256=digest(path)))
            actions += example["supervised_actions"]
            # ShopSimulator 清洗消息时按集合遍历字段。稳定序列化以便跨进程复算摘要。
            dest.write((json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n").encode())
    total = n + len(direct_ids)
    meta = dict(target_ratio=ratio, seed=seed, repaired=n, available=len(candidates),
                requested=wanted, direct=len(direct_ids), direct_ids=direct_ids,
                actual_ratio=len(direct_ids) / total if total else 0.0,
                shortage=max(0, wanted - len(direct_ids)))
    receipt = dict(mix=meta, repaired_sha256=stats["data_sha256"], direct_sources=sources,
                   data_sha256=digest(tmp))
    receipt_path = output / "mix.json"
    if receipt_path.exists() and read(receipt_path) != receipt:
        raise ValueError("混合来源或比例变化，请使用独立目录")
    if target.exists() and digest(target) != receipt["data_sha256"]:
        raise ValueError("已发布的训练文件与新配比不符")
    write(receipt_path, receipt)
    tmp.replace(target)
    print(f"训练配比 | 纠正 {n} | 直接成功 {len(direct_ids)}/{len(candidates)} "
          f"| 目标 {ratio:.2%} | 实际 {meta['actual_ratio']:.2%} | 缺额 {meta['shortage']}", flush=True)
    return dict(examples=total, supervised_actions=actions, mix=meta, data_sha256=receipt["data_sha256"])
