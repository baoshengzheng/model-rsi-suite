"""在加载训练框架之前，从同一份 Skill 中取得启动和实验参数。"""
import json
import os
from pathlib import Path
import sys

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL = REPO_ROOT / ".agents/skills/model-rsi-workflow/SKILL.md"


def skill_defaults(path=SKILL):
    """只读取 Skill 中明确标记的 YAML 块，忽略文首元数据、示例和说明。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    marker = "# model-rsi-defaults"
    if lines.count(marker) != 1:
        raise ValueError("SKILL.md 应包含且仅包含一段 model-rsi-defaults 默认参数")
    start = lines.index(marker)
    if not start or lines[start - 1] not in ("```yaml", "~~~yaml"):
        raise ValueError("SKILL.md 的默认参数必须放在 YAML 代码块内")
    try:
        end = lines.index(lines[start - 1][:3], start + 1)
        result = yaml.safe_load("\n".join(lines[start + 1:end]))
    except (ValueError, yaml.YAMLError):
        raise ValueError("SKILL.md 的默认参数块未闭合或 YAML 格式错误") from None
    if not isinstance(result, dict) or result.pop("scene", None) != "shopping":
        raise ValueError("SKILL.md 的默认场景必须是 shopping")
    # 误填密钥时在预览和登记前终止，报错不包含配置值。
    for section in [result, *(v for v in result.values() if isinstance(v, dict))]:
        if any(str(key).lower().endswith("api_key") for key in section):
            raise ValueError("禁止写入 API 密钥，请用 teacher.api_key_env 指定环境变量名")
        # 只展开仓库根目录标记，避免读取 shell 变量。用户指定的绝对路径保持原样。
        for name, value in section.items():
            if isinstance(value, str) and value.startswith("${REPO_ROOT}/"):
                section[name] = str(REPO_ROOT / value.removeprefix("${REPO_ROOT}/"))
    return result


def runtime_settings(defaults):
    """只允许非敏感的启动选项。启动环境和训练进程使用相同的路径优先级。"""
    runtime = defaults.get("runtime")
    required = {"model_rsi_root", "venv", "omp_num_threads", "series", "output_dir", "rounds", "teacher_call_limit"}
    if not isinstance(runtime, dict) or set(runtime) != required:
        raise ValueError("请检查第 7 节 runtime 的字段是否完整且无多余项")
    runtime = runtime.copy()
    for key, env in (("model_rsi_root", "MODEL_RSI_ROOT"), ("venv", "RSI_VENV")):
        runtime[key] = os.environ.get(env) or runtime[key]
    for key in ("model_rsi_root", "venv", "output_dir"):
        path = runtime[key]
        if not isinstance(path, str) or not Path(path).is_absolute() or not path.isprintable():
            raise ValueError(f"runtime.{key} 需要绝对路径")
    if os.environ.get("OMP_NUM_THREADS"):
        runtime["omp_num_threads"] = int(os.environ["OMP_NUM_THREADS"])
    for key in ("rounds", "omp_num_threads"):
        if type(runtime[key]) is not int or runtime[key] < 1:
            raise ValueError(f"runtime.{key} 应为正整数")
    limit = runtime["teacher_call_limit"]
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("runtime.teacher_call_limit 只能是非负整数或 null")
    return runtime


if __name__ == "__main__":
    # 每行一个已检查的值，启动器不会把 YAML 内容当成 shell 指令执行。
    try:
        defaults = skill_defaults()
        runtime = runtime_settings(defaults)
        for key in ("model_rsi_root", "venv", "omp_num_threads"):
            print(runtime[key])
        # 启动器将同一份已检查的参数交给训练环境，避免两次读取到不同版本。
        print(json.dumps(defaults, allow_nan=False))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
