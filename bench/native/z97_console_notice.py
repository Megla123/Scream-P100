"""Suspend the Z97 console monitor during an isolated benchmark unit."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


UNIT = "PAMJRUnifiedConsoleMonitor.service"
TTY = Path("/dev/tty1")
STATE = Path("/run/z97-benchmark-console-frozen")
GLYPHS = {
    "P": ("#### ", "#   #", "#### ", "#    ", "#    "),
    "A": (" ### ", "#   #", "#####", "#   #", "#   #"),
    "U": ("#   #", "#   #", "#   #", "#   #", " ### "),
    "S": (" ####", "#    ", " ### ", "    #", "#### "),
    "E": ("#####", "#    ", "#### ", "#    ", "#####"),
    "D": ("#### ", "#   #", "#   #", "#   #", "#### "),
}


def systemctl(*args):
    return subprocess.check_output(["systemctl", *args, UNIT], text=True).strip()


def notice(columns, rows):
    banner = ["  ".join(GLYPHS[letter][row] for letter in "PAUSED").replace("#", "█")
              for row in range(5)]
    message = ["Console monitoring suspended", "Performance testing in progress",
               "Monitoring resumes automatically when the test ends."]
    if columns < 42 or rows < 14:
        banner = ["PAUSED"]
    lines = [*banner, "", *message]
    top = max(1, (rows - len(lines)) // 2)
    body = "".join(f"\x1b[{top + i};1H{line[:columns - 1].center(columns - 1)}"
                   for i, line in enumerate(lines) if top + i <= rows)
    return "\x1b[0m\x1b[2J\x1b[?25l\x1b[1;33m" + body + "\x1b[0m"


def memory_sample():
    vmstat = {}
    for row in Path("/proc/vmstat").read_text().splitlines():
        key, value = row.split()
        if key.startswith(("compact_", "allocstall_", "pswp")):
            vmstat[key] = int(value)
    return {"monotonic_s": time.monotonic(),
            "memory_pressure": Path("/proc/pressure/memory").read_text().splitlines(), "vmstat": vmstat}


def memory_snapshot(phase):
    print(json.dumps({"phase": phase, **memory_sample()}), flush=True)


def restore():
    if STATE.exists():
        systemctl("thaw")
        STATE.unlink()
    memory_snapshot("benchmark-end")


def suspend():
    memory_snapshot("benchmark-start")
    if STATE.exists():
        restore()
    if systemctl("show", "-p", "ActiveState", "--value") != "active":
        return
    if systemctl("show", "-p", "FreezerState", "--value") != "running":
        return
    # Own the thaw before issuing the freeze, including on interrupted starts.
    STATE.touch(mode=0o600, exist_ok=False)
    try:
        systemctl("freeze")
        with TTY.open("w", encoding="utf-8") as terminal:
            size = os.get_terminal_size(terminal.fileno())
            terminal.write(notice(size.columns, size.lines))
    except BaseException:
        restore()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("suspend", "restore"))
    args = parser.parse_args()
    (suspend if args.action == "suspend" else restore)()
