"""Live tqdm progress bars that never touch the log files.

Bars are drawn on the controlling terminal (/dev/tty), so they show in your terminal / tmux pane even when a
script's stdout and stderr are redirected into data/**/logs/*.log (run_all.sh and run_queue.py do that). Logs stay
clean, and `grep fold data/poc/logs/mh_*.log` keeps working.

    from src.progress import bar, say
    for k in bar(range(5), desc="folds"):
        ...
    say("message")            # print to stdout without breaking the bars

Nesting: bars open at the same time stack downwards. A child process started by run_queue.py gets
DMH_PROGRESS_LEVEL=<parent level + 1>, so its bars sit under the parent's.

DMH_PROGRESS=off turns every bar off. With no terminal at all (nohup, cron, plain background run) bars are off too.
"""
import os
import sys

from tqdm import tqdm

_OUT = None   # the terminal stream, or False when bars are off
_OPEN = 0     # bars currently open in this process (for stacking)


def _stream():
    global _OUT
    if _OUT is None:
        if os.environ.get("DMH_PROGRESS", "auto").lower() in ("off", "0", "no", "false"):
            _OUT = False
        else:
            try:
                _OUT = open("/dev/tty", "w", encoding="utf-8", buffering=1)
            except OSError:
                _OUT = sys.stderr if sys.stderr.isatty() else False
    return _OUT


def level():
    try:
        return int(os.environ.get("DMH_PROGRESS_LEVEL", "0"))
    except ValueError:
        return 0


def child_env():
    """Environment additions for a child process whose bars should sit under this process's open bars."""
    return {"DMH_PROGRESS_LEVEL": str(level() + _OPEN)}


class _Bar(tqdm):
    def __init__(self, *args, **kw):
        global _OPEN
        out = _stream()
        pos = level() + _OPEN
        kw.setdefault("file", out or sys.stderr)
        kw.setdefault("disable", not out)
        kw.setdefault("position", pos)
        kw.setdefault("leave", pos == 0)
        kw.setdefault("dynamic_ncols", True)
        kw.setdefault("mininterval", 0.5)
        kw.setdefault("smoothing", 0.1)
        self._counted = False
        super().__init__(*args, **kw)
        if not self.disable:
            self._counted = True
            _OPEN += 1

    def close(self):
        global _OPEN
        if getattr(self, "_counted", False):
            self._counted = False
            _OPEN -= 1
        super().close()


def bar(iterable=None, **kw):
    """tqdm on the terminal. Same arguments as tqdm (desc, total, unit, leave, ...)."""
    return _Bar(iterable, **kw)


def say(*parts, sep=" "):
    """print() to stdout (and so to the log) without breaking the bars."""
    msg = sep.join(str(p) for p in parts)
    live = [b for b in list(getattr(_Bar, "_instances", [])) if not b.disable] if _stream() else []
    for b in live:
        b.clear()
    print(msg, flush=True)
    for b in live:
        b.refresh()
