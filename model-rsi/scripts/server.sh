#!/usr/bin/env bash
# 新任务统一从 loop 启动。状态查询不会打开旧版数据库或模型。
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$root"
usage() {
    cat <<'HELP'
bash scripts/server.sh status
bash scripts/server.sh check|dry-run [scene]          # 默认 shopping
bash scripts/server.sh loop <scene> status|check|dry-run|register
bash scripts/server.sh loop <scene> merge [--series NAME]   # 仅重试或核对已验收的 Best
bash scripts/server.sh loop <scene> probe [--limit N] [--version N] [--resume-probe sample-目录名]
bash scripts/server.sh loop <scene> run [--config YAML] [--series NAME] [--rounds N|--until-stop]
bash scripts/server.sh test
bash scripts/server.sh loop shopping run [--direct-success-ratio 0.2] [--allow-calls N]
bash scripts/server.sh repairs prepare|diagnose [--allow-calls N]
bash scripts/server.sh repairs mix|run|status [--experiment NAME] [--direct-success-ratio 0.2]
bash scripts/server.sh module scripts.data.prepare_iterative_countdown --source PATH --output DIR
loop ... run 和 repairs run 会训练。mix 只组装训练集。教师请求需明确调用额度。probe 使用真实模型和环境。
HELP
}
action="${1:-status}"
if (( $# )); then shift; fi
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    status|test) if (( $# )); then usage >&2; exit 2; fi ;;
    check|dry-run|loop|repairs) ;;
    module)
        case "${1:-}" in
            scripts.data.prepare_iterative_countdown) ;;
            *) usage >&2; exit 2 ;;
        esac ;;
    *) usage >&2; exit 2 ;;
esac

export VIRTUAL_ENV="$(dirname -- "$root")/rsi-env/.venv"
if [[ "$(uname -s)" != Linux || ! -x "$VIRTUAL_ENV/bin/python" ]]; then
    echo "请在 Linux 上准备 Python 环境 $VIRTUAL_ENV。" >&2
    exit 1
fi
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$root/third_party/verl:$root"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python_bin="$VIRTUAL_ENV/bin/python"

case "$action" in
    status)
        hostname
        "$python_bin" -B -m rsi.loop.status
        if command -v nvidia-smi >/dev/null; then
            nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
        fi
        df -h . /tmp ;;
    check|dry-run)
        scene=shopping
        if (( $# )) && [[ $1 != -* ]]; then scene="$1"; shift; fi
        exec "$python_bin" -B -m rsi.loop "$scene" "$action" "$@" ;;
    loop) exec "$python_bin" -B -m rsi.loop "$@" ;;
    repairs) exec "$python_bin" -B -m rsi.loop.repair_study "$@" ;;
    test)
        shop_src=$("$python_bin" -B -c 'from rsi.loop.files import load_config; print(load_config("shopping")["source"])')
        export PYTHONPATH="$PYTHONPATH:$shop_src"
        exec "$python_bin" -B -m unittest discover -s tests -p 'test_*.py' -q ;;
    module) exec "$python_bin" -B -m "$@" ;;
esac
