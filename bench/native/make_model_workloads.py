#!/usr/bin/env python3
"""Create identical model-serving workloads for both engine builds."""
import argparse
from base64 import b64encode
import json
import mimetypes
from pathlib import Path


def request(name, content, count, *, stream=False, **more):
    request_data = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": count,
        "stream": stream,
    }
    if stream:
        request_data["stream_options"] = {"include_usage": True}
    return {"name": name, "request": {**request_data, **more}}


def write(directory, name, cases):
    with (directory / (name + ".json")).open("x") as stream:
        json.dump(cases, stream, indent=2)
        stream.write("\n")


def flash_layer_http_cases():
    short = "Reply with one sentence explaining what a clock measures."
    context = ("Each labeled sample contains three maple leaves. Keep the samples dry before classifying "
               "the leaves in the field notebook.\n") * 12
    no_thinking = {"chat_template_kwargs": {"enable_thinking": False}}
    return [
        request("cold_short", short, 24, stream=True, **no_thinking),
        request("warm_short", short, 24, stream=True, **no_thinking),
        request("cold_multichunk", context + "Summarize the notes in one sentence.", 24, **no_thinking),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--long-repetitions", type=int, default=180)
    cli.add_argument("--image", type=Path, help="optional JPEG or PNG used for the vision workload")
    args = cli.parse_args()
    if args.long_repetitions < 2:
        cli.error("use at least two repeated paragraphs")
    args.directory.mkdir(parents=True)
    paragraph = (
        "The alder grove grows on the northern bank. A field notes team records soil temperature each morning. "
        "The western footpath passes a wooden fence and ends at a reading shelter. The team weighs dry leaves "
        "and stores each sample in a labeled paper envelope.\n"
    )
    short = "Write a brief story about an apprentice repairing a clock. Use plain English."
    long = paragraph * args.long_repetitions + "\nSummarize the notes in one paragraph."
    write(args.directory, "serial", [
        request("cold_short", short, 96),
        request("warm_short", short, 96),
        request("cold_long", long, 96),
        request("warm_long_extension", long + " Add one detail about the envelope.", 96),
    ])
    write(args.directory, "flash-layer-http", flash_layer_http_cases())
    write(args.directory, "parallel", [
        request("clock", short, 128, stream=True),
        request("garden", "Describe a practical way to water a small vegetable garden.", 128, stream=True),
        request("library", "Explain how a public library lends audiobooks.", 128, stream=True),
        request("bread", "Explain why bread rises before baking.", 128, stream=True),
    ])
    tool = {
        "type": "function",
        "function": {
            "name": "echo_payload",
            "description": "Return the supplied text.",
            "parameters": {
                "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
            },
        },
    }
    payload = " ".join(f"{i}:field-note" for i in range(80))
    write(args.directory, "streaming", [
        request("text", short, 96, stream=True),
        request("tool", "Call echo_payload once with the following exact text:\n" + payload, 768, stream=True,
                tools=[tool], tool_choice={"type": "function", "function": {"name": "echo_payload"}}),
    ])
    if args.image:
        kind = mimetypes.guess_type(args.image.name)[0]
        if kind not in {"image/jpeg", "image/png"}:
            cli.error("use a JPEG or PNG image")
        encoded = b64encode(args.image.read_bytes()).decode("ascii")
        write(args.directory, "vision", [
            request("attached_image", [
                {"type": "text", "text": "Describe the main subject and what it is wearing in one short sentence."},
                {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{encoded}"}},
            ], 48, stream=True),
        ])


if __name__ == "__main__":
    main()
