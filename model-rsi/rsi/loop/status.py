"""只读查询已提交的轮次和阶段进度，不加载权重或访问教师服务。"""
import yaml

from .controller import adapter_path
from .files import DEFAULT, RUNS, read


def default_series(scene):
    return "teacher" if scene == "shopping" else "main"


def series_names(directory):
    """默认系列始终展示，额外系列按名字排序，跳过未登记的临时目录。"""
    defaults = [default_series(directory.name)]
    if directory.name == "shopping":
        defaults.append("main")
    registered = {p.parent.name for p in directory.glob("*/state.json") if p.is_file()}
    return defaults + sorted(registered.difference(defaults))


def status(root):
    if not (root / "state.json").is_file():
        return {"status": "unregistered"}
    state = read(root / "state.json")
    version, completed, phase = state["best"], state["completed"], state["phase"]
    state["adapter"] = str(adapter_path(root, version)) if version else None
    state.pop("weights", None)
    if completed:
        state["last"] = read(root / f"r{completed:03d}/decision.json")
    if phase in ("init", "idle"):
        return state

    path = root / f"r{completed + 1:03d}" / phase
    if phase == "merge":
        path = root / "merge"
    elif phase == "best_validation":
        path = root / f"r{version:03d}/validation"
    elif phase == "test" and not path.is_dir():
        path = root / f"r{version:03d}/test"
    elif phase == "train" and (path / "initial.json").is_file():
        state["subphase"] = "repaired" if (path / "repaired").is_dir() else "teacher"
        path = path / state["subphase"]

    # 教师在主进程采集，通常只写 progress.json。不要误报初采日志或不存在的 run.log。
    progress = path / "progress.json"
    if progress.is_file():
        state["progress"] = read(progress)
        state["progress_file"] = str(progress)
    if (path / "run.log").is_file():
        state["log"] = str(path / "run.log")
    return state


def _summary(info):
    phase = info.get("phase", "-")
    if "subphase" in info:
        phase += "/" + info["subphase"]
    line = f"{info['status']} Best {info.get('best', '-')} phase {phase}"
    if "progress" in info:
        p = info["progress"]
        line += f" | {p['done']}/{p['total']} | {info['progress_file']}"
    if "log" in info:
        line += f" | 日志 {info['log']}"
    if info.get("merge_error"):
        line += f" | 导出失败 {info['merge_error']}"
    if info.get("final_model"):
        line += f" | 完整模型 {info['final_model']}"
    return line


def overview(directory, scenes):
    """一个系列的记录缺失或损坏时，仍可查看其他系列及机器信息。"""
    for scene in scenes:
        for series in series_names(directory / scene):
            try:
                print(scene, series, _summary(status(directory / scene / series)))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(scene, series, "状态读取失败", exc)


if __name__ == "__main__":
    configured = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))["scenes"]
    overview(RUNS / "iterative", configured)
