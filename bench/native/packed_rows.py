#!/usr/bin/env python3
"""Compare the Flash-Next host PLE index and packed row hot path."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from paired_cuda import HERE, candidate_header, candidate_sources, constants, git, output, sha256, summarize


def extract(text, anchor):
    start = text.index(anchor)
    end = text.index("\n}", start)
    return text[start:end + 2] + "\n"


def source(repo, revision):
    kernel, geometry, conversion = candidate_sources(repo, revision, (
        "engine/src/engine.cu", "engine/src/model.hpp", "engine/src/tensor_convert.hpp"
    ))
    flash_geometry = geometry[geometry.index("constexpr int N = 2560"):geometry.index("}  // namespace fnx")]
    # PLE geometry lives outside the main model branch, with a separate Qwen4 override.
    flash_geometry = re.sub(r"^#if FNX_Q35\n.*?^#else\n(.*?)^#endif", r"\1", flash_geometry,
                            flags=re.MULTILINE | re.DOTALL)
    turns = constants(flash_geometry, ("N", "PLE_DIM", "PLE_ORDERS", "PLE_HEADS"))
    return turns + '#include "packed_rows_model.hpp"\n' + extract(conversion, "inline float h2f(") + extract(
        kernel, "void Engine::embed_rows("
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--candidate", type=Path, default=HERE.parent.parent)
    cli.add_argument("--revision", default="HEAD")
    cli.add_argument("--control", action="store_true")
    cli.add_argument("--compiler", default="g++")
    args = cli.parse_args()
    pins = json.loads((HERE / "source-pins.json").read_text())
    start = pins["scream_main"]
    target = start if args.control else git(args.candidate, "rev-parse", f"{args.revision}^{{commit}}").strip()
    before, after = (source(args.candidate, rev) for rev in (start, target))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        includes = []
        if not args.control:
            for name in ("packed_q8.hpp", "packed_iq4_nl.hpp", "ple_rows.hpp"):
                (root / name).write_text(candidate_header(args.candidate, target, name))
                includes.append(f'#include "{name}"\n')
        tmp_source = root / "packed_rows_under_test.hpp"
        tmp_source.write_text("".join(includes) + "namespace baseline {\n" + before +
                              "}\nnamespace candidate {\n" + after + "}\n")
        native = root / "ple"
        cmd = [args.compiler, "-O3", "-std=c++17", "-I", root, "-I", HERE, HERE / "packed_rows.cpp", "-o", native]
        subprocess.run(cmd, check=True)
        samples = output([native])
        report = {
            "command": shlex.join([sys.executable, *sys.argv]),
            "build_command": shlex.join(map(str, cmd)),
            "compiler": output([args.compiler, "--version"]).splitlines()[0],
            "cpu": re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)[1],
            "affinity": sorted(os.sched_getaffinity(0)),
            "scream_main": start, "candidate": target, "control": args.control,
            "sources": {p.name: sha256(p) for p in root.glob("*.hpp")} |
                       {name: sha256(HERE / name) for name in ("packed_rows.cpp", "packed_rows_model.hpp")},
            "cases": summarize(samples, 15),
        }
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
