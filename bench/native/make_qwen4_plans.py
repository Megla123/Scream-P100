#!/usr/bin/env python3
"""Generate matched Qwen4 HTTP plans from an existing setup.sh run file."""
import argparse
from base64 import b64encode
import mimetypes
import json
from pathlib import Path
import runpy

from make_model_workloads import request, write
from model_pairs import unified_worker_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True, help="Unified bin/q4e or bin/strata-split-2")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--model", required=True, help="model ID exposed by the adapter")
    parser.add_argument("--devices", required=True, help="the two GPU UUIDs in worker order")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--image", type=Path, help="optional image for a vision-enabled Qwen4 profile")
    parser.add_argument("--source-pins", type=Path, help="JSON mapping of source names to exact revisions")
    parser.add_argument("--model-checksums", type=Path, help="verified model shard SHA-256 manifest")
    parser.add_argument("--require-active-batch-drafts", action="store_true",
                        help="require valid draft counts and active drafting in concurrent workloads")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    original = Path(config["exe"])
    expected = original.name
    if config.get("family") != "qwen4" or expected not in {"q4e", "strata-split-2"} or not original.is_absolute():
        parser.error("use a Qwen4 setup.sh run file with an absolute q4e or strata-split-2 exe")
    if args.worker.name != expected or not args.worker.is_file():
        parser.error(f"select an existing Unified bin/{expected} worker")
    try:
        files = unified_worker_artifacts(args.worker)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.worker.resolve() == original.resolve() or not files or not all(path.is_file() for path in files):
        parser.error(f"select a Unified bin/{expected} dispatcher alias with its native module installed")
    if not 1 <= args.port <= 65535:
        parser.error("port must be in the range 1–65535")
    adapter = args.strata.resolve()
    worker_args = config.get("args", [])
    user_args_path = adapter / "strata_control/user_args.py"
    if args.image or expected == "q4e":
        if user_args_path.is_file():
            user_args = runpy.run_path(str(user_args_path))
            worker_args = user_args["merge"](worker_args, user_args["capture"](config))
        else:
            worker_args = [*worker_args, *config.get("user_args", [])]
    image_type = mimetypes.guess_type(args.image.name)[0] if args.image else None
    if args.image:
        vision = config.get("vision")
        if (not isinstance(vision, dict)
                or not all(isinstance(vision.get(key), str) and vision[key].strip()
                           for key in ("exe", "mmproj", "model"))
                or "--vision" not in worker_args
                or image_type not in {"image/jpeg", "image/png"}):
            parser.error("--image requires a Qwen4 profile with --vision, a projector, and a JPEG or PNG")
    repo = Path(__file__).resolve().parents[2]
    worker_cwd = Path(config.get("cwd") or ".")
    tokenizer = worker_cwd / config["tokenizer"]
    artifacts = [repo / "run.sh", adapter / ".venv/bin/python", adapter / "serve/server.py", tokenizer / "vocab.json"]
    artifacts.extend(adapter.glob("*.py"))
    for directory in (adapter / "serve", adapter / "strata_control", adapter / "tools"):
        artifacts.extend(directory.rglob("*.py"))
    artifacts.extend(path for path in tokenizer.iterdir() if path.is_file())
    if (adapter / "requirements.txt").is_file():
        artifacts.append(adapter / "requirements.txt")
    if vision := config.get("vision"):
        artifacts.extend(worker_cwd / vision[key] for key in ("exe", "mmproj"))
    if args.model_checksums:
        artifacts.append(args.model_checksums)
    try:
        artifact_paths = {str(path.resolve(strict=True)) for path in artifacts}
        if expected == "q4e" and "--draft-vocab" in worker_args:
            draft_vocab_index = max(i for i, flag in enumerate(worker_args) if flag == "--draft-vocab") + 1
            if draft_vocab_index == len(worker_args) or not worker_args[draft_vocab_index]:
                parser.error("--draft-vocab in the run file requires a path")
            draft_vocab = adapter / worker_cwd / worker_args[draft_vocab_index]
            draft_vocab.resolve(strict=True)
            # Preserve a symlink in the run file so every round resolves the same path as Q4E.
            artifact_paths.add(str(draft_vocab))
    except OSError as error:
        parser.error(str(error))
    source_pins = json.loads(args.source_pins.read_text()) if args.source_pins else {}
    out = args.directory.resolve()
    out.mkdir(parents=True)
    write(out, "original", config)
    write(out, "unified", {**config, "exe": str(args.worker.absolute())})
    topics = ("repairing a clock", "caring for a garden", "cataloging books", "baking bread")
    fresh = [request(topic, f"Write a detailed guide to {topic}, with examples.", 400, stream=True)
             for topic in topics]
    write(out, "fresh", fresh)
    text = ("The inventory contains six boxes, each holding four numbered envelopes. "
            "Record the labels and check the totals before moving the boxes.\n") * 180
    long_prompt = text + "Summarize the instructions."
    # Leave room for an answer on short completion budgets. The fresh matrix
    # retains the adapter default so it also exercises sustained reasoning.
    short_answer = {"reasoning_budget_tokens": 32}
    write(out, "long-read", [request("long_read", long_prompt, 96, stream=True, **short_answer)])
    write(out, "warm-prefix", [
        request("prefix_seed", long_prompt, 96, stream=True, **short_answer),
        request("prefix_extension", long_prompt + " Include a reminder about labels.", 96, stream=True, **short_answer),
    ])
    if args.image:
        image = b64encode(args.image.read_bytes()).decode("ascii")
        write(out, "vision", [request("vision", [
            {"type": "text", "text": "Describe what is shown in the image."},
            {"type": "image_url", "image_url": {"url": f"data:{image_type};base64,{image}"}},
        ], 96, stream=True, **short_answer)])

    url = f"http://127.0.0.1:{args.port}"
    specs = {}
    for role, name in (("baseline", "original"), ("candidate", "unified")):
        specs[role] = {"cwd": str(repo), "argv": [
            "bash", str(repo / "run.sh"), str(args.data.resolve()),
            "--port", str(args.port), "--strata", str(args.strata.resolve()),
            "--config", str(out / (name + ".json")),
        ], "env": {"STRATA_KEEP_LEFTOVERS": "1", "XDG_STATE_HOME": str(out / "state")},
            "artifacts": sorted(artifact_paths)}
    workloads = [("fresh", 1), ("fresh", 2), ("fresh", 4), ("long-read", 1), ("warm-prefix", 1)]
    if args.image:
        workloads.append(("vision", 1))
    for workload, concurrency in workloads:
        write(out, f"{workload}-{concurrency}-plan", {
            **specs, "url": url, "model": args.model, "devices": args.devices,
            "requests": workload + ".json", "concurrency": concurrency, "worker_only": True, "source_pins": source_pins,
            **({"require_active_drafts": True} if args.require_active_batch_drafts and concurrency > 1 else {}),
        })


if __name__ == "__main__":
    main()
