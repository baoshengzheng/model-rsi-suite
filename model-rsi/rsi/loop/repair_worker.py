"""加载当轮父模型用于一次学生续写，退出后释放显存。"""
from pathlib import Path
import sys

from rsi.correction.replay import replay

if __name__ == "__main__":
    replay(Path(sys.argv[1]), current_round="--round" in sys.argv[2:])
