"""训练前核对仓库内的 verl，并为每个节点生成 torchrun 参数。"""
from importlib.util import find_spec
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def check_source():
    package = (ROOT / "third_party" / "verl" / "verl").resolve()
    spec = find_spec("verl")
    if not spec or not spec.origin or Path(spec.origin).resolve() != package / "__init__.py":
        raise SystemExit(f"verl 必须从 {package} 加载，请通过 scripts/server.sh loop 启动")
    trainer = package / "trainer" / "sft_trainer.py"
    if not trainer.is_file():
        raise SystemExit(f"缺少训练入口 {trainer}")
    return str(trainer)


def integer(name, value, minimum=1):
    try:
        number = int(value)
    except (ValueError, TypeError):
        raise SystemExit(f"{name} 必须是大于等于 {minimum} 的整数，实际为 {value!r}") from None
    if number < minimum:
        raise SystemExit(f"{name} 必须大于等于 {minimum}，实际为 {number}")
    return number


def distributed_args(nodes, gpus):
    args = [f"--nnodes={nodes}", f"--nproc-per-node={gpus}"]
    if nodes == 1:
        return args + ["--standalone"]

    rank = integer("NODE_RANK", os.getenv("NODE_RANK"), minimum=0)
    if rank >= nodes:
        raise SystemExit(f"NODE_RANK 必须在 [0, {nodes - 1}] 之间")
    address = os.getenv("MASTER_ADDR", "").strip()
    if not address:
        raise SystemExit("多机训练时请将 MASTER_ADDR 设为 0 号节点地址")
    port = integer("MASTER_PORT", os.getenv("MASTER_PORT", "29500"))
    if port > 65535:
        raise SystemExit("MASTER_PORT 必须在 [1, 65535] 之间")
    return args + [
        "--rdzv-backend=static",
        f"--node-rank={rank}",
        f"--master-addr={address}",
        f"--master-port={port}",
    ]
