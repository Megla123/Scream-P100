"""Run a portable token-ID prompt file through the selected native worker."""
import json
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
import tempfile
from threading import Thread


def scalar_option(name, value):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, (str, int)) or type(value) is bool:
        raise ValueError(f"{name} requires one value")
    return value


def read_prompts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("prompt_file must contain a nonempty array of token-ID arrays")
    for index, prompt in enumerate(data, start=1):
        if (not isinstance(prompt, list) or not prompt or len(prompt) > 2147483647
                or any(type(token) is not int or not 0 <= token <= 2147483647 for token in prompt)):
            raise ValueError(f"prompt_file: prompt {index} must contain nonnegative signed 32-bit token IDs")
    return data


def check_tokens(tokens, budget):
    if any(not 0 <= token <= 2147483647 for token in tokens) or len(tokens) > budget:
        raise ValueError("native worker returned invalid token IDs or exceeded max_new_tokens")
    return tokens


def run_megla(command, env, prompts, budget):
    results = []
    with tempfile.TemporaryDirectory(prefix="scream-prompts-") as directory:
        path = Path(directory) / "tokens.bin"
        for prompt in prompts:
            path.write_bytes(struct.pack(f"<{len(prompt) + 1}i", len(prompt), *prompt))
            child = subprocess.run([*command, "--tokens", str(path), "--gen", str(budget)],
                                   env=env, stdout=subprocess.PIPE, text=True, timeout=1800)
            if child.returncode:
                raise ValueError(f"Megla prompt worker exited with status {child.returncode}")
            reply = re.search(r"^pisanje (\d+) zetonov [^\n]*:\s*([0-9 ]*)$", child.stdout, re.MULTILINE)
            if reply is None:
                raise ValueError("Megla prompt worker did not return a token record")
            tokens = [int(value) for value in reply[2].split()]
            if len(tokens) != int(reply[1]):
                raise ValueError("Megla prompt worker returned an inconsistent token count")
            results.append(check_tokens(tokens, budget))
    return results


def run_line_worker(command, env, prompts, budget):
    events = Queue()
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as worker:
        def receive():
            for line in worker.stdout:
                events.put(line.strip())
            events.put(None)

        def next_record():
            try:
                record = events.get(timeout=900)
            except Empty as error:
                raise ValueError("native prompt worker stopped responding") from error
            if record is None:
                raise ValueError("native prompt worker closed its output before completion")
            fields = record.split()
            if fields and fields[0] == "ERR":
                raise ValueError(record)
            return fields

        def send(message):
            worker.stdin.write(message + "\n")
            worker.stdin.flush()

        reader = Thread(target=receive, daemon=True)
        reader.start()
        try:
            while next_record()[:1] != ["READY"]:
                pass
            results = []
            for prompt in prompts:
                send(f"GEN {budget} " + ",".join(map(str, prompt)))
                tokens = []
                while True:
                    record = next_record()
                    if record[:1] == ["T"]:
                        tokens.append(int(record[1]))
                        if len(tokens) > budget:
                            raise ValueError("native prompt worker exceeded max_new_tokens")
                    elif record[:1] == ["DONE"]:
                        if len(record) < 6 or int(record[1]) != len(tokens) or record[5] not in {"stop", "length"}:
                            raise ValueError("native prompt worker returned an incomplete generation")
                        break
                results.append(check_tokens(tokens, budget))
            # The serving loops treat EOF as shutdown. Closing the pipe also
            # releases a worker's stdin reader if it is blocked in getline.
            worker.stdin.close()
            try:
                status = worker.wait(timeout=30)
            except subprocess.TimeoutExpired as error:
                raise ValueError("native prompt worker did not exit after stdin closed") from error
            if status:
                raise ValueError(f"native prompt worker exited with status {worker.returncode}")
            return results
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            reader.join()


def run_prompt_file(binary, backend, args, env, prompt_file, max_new_tokens, output_file, *, standalone=False):
    prompts = read_prompts(scalar_option("prompt_file", prompt_file))
    budget = int(scalar_option("max_new_tokens", 32 if max_new_tokens is None else max_new_tokens))
    if budget <= 0:
        raise ValueError("prompt_file requires a positive max_new_tokens")
    output = Path(scalar_option("token_output_file", output_file)) if output_file is not None else None
    if output is not None and output.exists():
        raise ValueError(f"token output file already exists: {output}")
    command = [binary, *args] if standalone else [binary, "--backend", backend, *args]
    if backend == "ink2_v1":
        results = run_megla(command, env, prompts, budget)
    else:
        if "--serve" not in args:
            command.append("--serve")
        results = run_line_worker(command, env, prompts, budget)
    data = json.dumps(results) + "\n"
    if output is None:
        print(data, end="")
    else:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data)
    return 0
