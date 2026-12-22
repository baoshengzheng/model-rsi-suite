#!/usr/bin/env bash
# 仅准备模拟器，训练直接使用 model-rsi 提供的 verl 源码。
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
sim="$root/shopping-grpo-longhorizon-main/environments/ShopSimulator"
python="$sim/.venv-shopsim/bin/python"
cd "$sim/shop_env"

case "${1:-}" in
    "")
        if [[ ! -x "$python" ]]; then
            "${PYTHON:-python3.12}" -m venv "$sim/.venv-shopsim"
        fi
        "$python" -m pip install -r requirements.txt requests
        ;;
    --data-only) [[ -x "$python" ]] || { echo "缺少模拟器环境，请先运行 bash scripts/prepare_shop.sh" >&2; exit 1; } ;;
    *) echo "用法 bash scripts/prepare_shop.sh [--data-only]" >&2; exit 2 ;;
esac

archive=data/fine_items_eval_train_all.json.gz
products=data/items_eval_train.json
expected=57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f
if [[ ! -e "$products" ]]; then
    tmp="$(mktemp data/products.XXXXXXXX.preparing)"
    trap 'rm -f -- "$tmp"' EXIT
    gzip -dc "$archive" > "$tmp"
    echo "$expected  $tmp" | sha256sum --check
    mv -- "$tmp" "$products"
else
    echo "$expected  $products" | sha256sum --check
fi
PYTHONPATH=. "$python" -B scripts/build_index.py
echo "模拟器数据已就绪。请回到仓库根目录运行 bash shopping-grpo-longhorizon-main/scripts/start_environment.sh"
