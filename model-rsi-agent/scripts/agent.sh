#!/usr/bin/env bash
# 先读取 Skill 的启动参数，再用选定的 Python 环境加载训练框架。
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
bootstrap=python3
if [[ -n "${RSI_VENV:-}" ]]; then
    [[ "$RSI_VENV" = /* ]] || { echo "RSI_VENV 需要绝对路径。" >&2; exit 1; }
    bootstrap="$RSI_VENV/bin/python"
elif [[ -x ../rsi-env/.venv/bin/python ]]; then
    bootstrap=../rsi-env/.venv/bin/python
fi
settings="$("$bootstrap" -B rsi_agent/defaults.py)"
mapfile -t paths <<< "$settings"
core="${paths[0]}"
export VIRTUAL_ENV="${paths[1]}" OMP_NUM_THREADS="${paths[2]}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$PWD:$core/third_party/verl:$core"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
python="$VIRTUAL_ENV/bin/python"
if [[ ! -f "$core/rsi/loop/controller.py" || ! -x "$python" ]]; then
    echo "请检查第 7 节 runtime.model_rsi_root、runtime.venv 或对应环境变量。" >&2
    exit 1
fi
if [[ "${1:-}" == test ]]; then
    exec "$python" -B -m unittest discover -s tests -v
fi
# 用独立文件描述符交接已解析的 Skill，不占用标准输入，也不向子进程传递配置。
exec {RSI_SKILL_FD}<<< "${paths[3]}"
export RSI_SKILL_FD
exec "$python" -B -m rsi_agent "$@"
