"""每个系列只能由一个进程提交进度。"""
from contextlib import contextmanager


@contextmanager
def writer(folder):
    """Linux host lock. Readers need no lock because snapshots publish by atomic rename."""
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another_controller_is_active") from None
        yield
