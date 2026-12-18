"""Collect per-arm CUDA timelines for diagnostic model replays."""

from contextlib import closing
import re
import sqlite3
import subprocess


def version(executable):
    value = subprocess.check_output([executable, "--version"], text=True).strip()
    release = re.search(r"\b(20\d{2})\.(\d+)\b", value)
    if not release or tuple(map(int, release.groups())) >= (2025, 4):
        raise ValueError("use a Pascal-compatible Nsight Systems release older than 2025.4")
    return value


def command(executable, prefix, argv):
    return [executable, "profile", "--trace=cuda,nvtx,osrt", "--sample=none",
            "--cpuctxsw=none", "--output", str(prefix.resolve()), *argv]


def collect(executable, prefix):
    report = prefix.with_suffix(".nsys-rep")
    database = prefix.with_suffix(".sqlite")
    if not report.is_file():
        raise RuntimeError(f"Nsight Systems did not produce {report}")
    subprocess.run([executable, "export", "--type", "sqlite", "--output", str(database.resolve()),
                    str(report.resolve())], check=True)
    activities = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for kind, table in (("kernels", "CUPTI_ACTIVITY_KIND_KERNEL"),
                            ("graphs", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"),
                            ("copies", "CUPTI_ACTIVITY_KIND_MEMCPY"),
                            ("cuda_runtime", "CUPTI_ACTIVITY_KIND_RUNTIME"),
                            ("os_runtime", "OSRT_API")):
            if table in tables:
                count, duration = connection.execute(
                    f'SELECT COUNT(*), COALESCE(SUM(end - start), 0) FROM "{table}"'
                ).fetchone()
                activities[kind] = {"count": count, "summed_duration_ns": duration}
    if not any(activities.get(kind, {}).get("count") for kind in ("kernels", "graphs")):
        raise RuntimeError(f"Nsight Systems captured no CUDA kernel or graph execution in {report}")
    return {"timeline": report.name, "sqlite": database.name, "activities": activities}
