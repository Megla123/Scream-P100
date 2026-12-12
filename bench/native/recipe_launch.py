#!/usr/bin/env python3
"""Materialize a Unified recipe as a discrete launch or matching worker-only pair."""
import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unified"))
from config import (MAP_SETTINGS, NATIVE_ENV_FLAGS, arguments, child_environment,
                    occurrences, read_document)
from config_names import LEGACY_BACKEND_PREFIXES
from native_prompt_file import run_prompt_file
from model_pairs import recipe_numeric_override, unified_worker_artifacts
from scream import (ALIASES, Interrupted, STOP_SIGNALS, engine_options, megla_serving_commands,
                    megla_worker_options, option_args, require_file, resolve_launch, run_megla_service,
                    server_options, strata_directory, strata_native_run, strata_serving_config)
from worker_option_names import LENGTH, PORTABLE_OPTIONS, translate_options


MEGLA_FLAGS = {"--model", "--tokens", "--gen", "--dump", "--ctx", "--serve",
               "--logits", "--logits-all", "--mtp", "--draft-vocab"}
Q4E_DIRECT_FLAGS = {"--model", "--prompts", "--dump", "--greedy"}
SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:api_key|access_key|secret|token(?:_value)?|password|credential|authorization|bearer|license_key|attest_key|telemetry_key)$"
)


def require_supported(flags, supported, target):
    unsupported = set(flags) - supported
    if unsupported:
        raise ValueError(f"{target} cannot translate {', '.join(sorted(unsupported))}")


def write_private(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def reject_credentials(value):
    if isinstance(value, dict):
        for key, child in value.items():
            name = key.lower().replace("-", "_").strip("_")
            if child is not None and type(child) is not bool and SENSITIVE_NAME.search(name):
                raise ValueError(f"cannot persist inline credential {key!r} in qualification output")
            reject_credentials(child)
    elif isinstance(value, list):
        for option in value:
            if isinstance(option, str) and option.startswith("--"):
                flag = option.partition("=")[0].lower().replace("-", "_").strip("_")
                if option != "--no-api-key" and SENSITIVE_NAME.search(flag):
                    raise ValueError(f"cannot persist inline credential flag {option.partition('=')[0]!r}")
            reject_credentials(option.partition("=")[2] if isinstance(option, str) and option.startswith("--") else option)
    elif isinstance(value, str) and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", value):
        if urlsplit(value).password is not None:
            raise ValueError("cannot persist a URL containing an inline password in qualification output")


def launch_spec(argv, cwd, env, ambient):
    # model_pairs overlays its env map on the caller's environment. Use env(1) for removals.
    removed = sorted(ambient.keys() - env.keys())
    artifacts = [arg for arg in argv[:2] if Path(arg).is_file()]
    if removed:
        argv = [shutil.which("env") or "/usr/bin/env", *[item for key in removed for item in ("-u", key)], "--", *argv]
    return {"argv": argv, "cwd": str(cwd), "artifacts": artifacts,
            "env": {key: value for key, value in sorted(env.items()) if ambient.get(key) != value}}


def wrapper(config):
    return [sys.executable, str(Path(__file__).resolve()), "_run", "--config", str(config)]


def worker_flags(settings):
    extra = engine_options(settings)
    backend = settings["backend"]
    portable, output, budget = (extra.get(flag) for flag in PORTABLE_OPTIONS)
    if output is not None and portable is None:
        raise ValueError("token_output_file requires prompt_file")
    if portable is not None:
        for flag in PORTABLE_OPTIONS:
            extra.pop(flag, None)
        conflicts = {flag for flag in ("--q4e-prompt-file", "--binary-token-file", "--inline-token-ids",
                                      "--text-token-file", "--benchmark-prompt-ids", "--layer-dump-directory",
                                      "--q4e-dump-prefix", "--benchmark-new-tokens") if extra.get(flag)}
        if conflicts:
            raise ValueError(f"prompt_file conflicts with {', '.join(sorted(conflicts))}")
    elif budget is not None and backend not in ("ink2_v1", "q4e", "strata"):
        raise ValueError("max_new_tokens on this backend requires prompt_file")
    return translate_options(extra, backend), (portable, budget, output)


def override_entry(source, name, value):
    entry = {"source": source, "name": name}
    if recipe_numeric_override(source, name):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return entry
        if type(value) in (int, bool) or (type(value) is float and math.isfinite(value)):
            entry["value"] = value
    return entry


def recipe_overrides(cli, controls, worker_env, ambient):
    cli_names = {}
    for key, value in cli.items():
        if key == "_legacy_options":
            cli_names.update({flag: None for group in value.values() for flag in group})
        elif key in MAP_SETTINGS:
            cli_names.update({f"{key}.{member.removeprefix('--').lower().replace('-', '_')}": item
                              for member, item in value.items()})
        elif key != "profile" and not key.startswith("_"):
            cli_names[key] = value
    prefix = controls["environment_prefix"] + "_"
    prefixes = (prefix, "SCREAM_") if controls["legacy_names"] else (prefix,)
    env_names = {key for key in ambient if key.startswith(prefixes)
                 and key not in {p + name for p in prefixes for name in ("CONFIG", "PROFILE")}}
    if controls["legacy_names"]:
        env_names.update(key for key in worker_env.keys() & ambient.keys()
                         if key.startswith(LEGACY_BACKEND_PREFIXES))
    result = [override_entry("command line", key, cli_names[key]) for key in sorted(cli_names)]
    for key in sorted(env_names):
        result.append(override_entry("environment", key, ambient[key]))
    return result


def resolve_inputs(recipe_args, ambient):
    environ = dict(ambient)
    _, document, cli, print_settings = arguments(recipe_args, environ)
    if print_settings or {"_export_profile", "_import_profile"} & cli.keys():
        raise ValueError("recipe launch requires launch settings, not a profile exchange action")
    settings, controls, run_config, adapter_env, _ = resolve_launch(
        document, cli, environ, use_runtime_state=False)
    backend = settings["backend"]
    if backend is None:
        raise ValueError("choose a recipe that selects a backend or pass --backend")
    worker_env = child_environment(settings, controls, environ, cli)
    options, portable = worker_flags(settings)
    if backend == "ink2_v1":
        if settings["sampler"] != "native" or settings["sampling"]:
            raise ValueError("standalone Megla cannot translate sampler or named sampling defaults")
        worker_env["INK2_STRATA_SAMPLER"] = "0"
        worker_env["INK2_SAMPLING_DEFAULTS"] = "{}"
        if worker_env.get("INK2_MULTI"):
            raise ValueError("the ink2_v1 recipe cannot translate an INK2_MULTI worker")
        if settings["tool_streaming"] != "native":
            worker_env["INK2_STREAM_TOOL_ARGUMENTS"] = "1" if settings["tool_streaming"] == "incremental" else "0"
        active = {flag for flag, value in options.items() if list(occurrences(value))}
        if settings["num_passes"] == 3:
            active.discard("--num-passes")
            options.pop("--num-passes", None)
        require_supported(active, MEGLA_FLAGS | {"--inkling-cards"}, "standalone Megla")
    elif backend in ("strata", "strata-split", "strata-inkling") and "--sampling" in options:
        raise ValueError(f"standalone {backend} cannot translate Unified worker --sampling")
    if backend == "strata-inkling":
        if settings["num_passes"] is not None:
            raise ValueError("standalone Strata Inkling cannot translate num_passes")
        if "--repetition-guard" in options:
            options["--no-anti-loop"] = options.pop("--repetition-guard") == "off"
    provenance = {"profile": controls["profile"]}
    if path := cli.get("_config_path"):
        provenance["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if overrides := recipe_overrides(cli, controls, worker_env, ambient):
        provenance["overrides"] = overrides
    return settings, run_config, adapter_env, worker_env, options, portable, provenance


def select_executable(path, run_config, cwd):
    if path is None and isinstance(run_config.get("exe"), str) and run_config["exe"]:
        path = Path(cwd) / run_config["exe"]
    if path is None:
        raise ValueError("pass --worker or select a Strata run file with an exe")
    return require_file(path, "discrete worker", executable=True)


def serving(settings, run_config, adapter_env, worker_env, options, portable, ambient):
    backend = settings["backend"]
    if any(value is not None for value in (portable[0], portable[2])):
        raise ValueError("portable prompting requires native mode")
    if backend == "ink2_v1":
        args, adapter, env = megla_serving_commands(settings, options, worker_env)
        return {"worker_args": args, "adapter": adapter}, wrapper, Path.cwd(), env

    if settings["tool_streaming"] != "native":
        raise ValueError("shared Strata adapter qualification does not translate Unified tool_streaming")
    path, staged = strata_directory(settings, settings["binary"])
    cfg = strata_serving_config(settings, options, run_config, path, staged)
    if cfg.get("split_fallback"):
        raise ValueError("split_fallback selects a second worker; use a single-worker run file for qualification")
    if "scream_runtime_settings" in cfg:
        raise ValueError("qualification requires startup settings without a persisted scream_runtime_settings block")
    if backend in ("strata", "strata-split", "strata-inkling") and any(
            {"--sampling", "--num-passes"} & set(cfg.get(key, [])) for key in ("args", "user_args", "args_written")):
        raise ValueError(f"standalone {backend} cannot translate saved Unified --sampling or --num-passes")
    python_default = path / ".venv/bin/python"
    python = require_file(settings["server_python"] or (python_default if python_default.is_file() else sys.executable),
                          "Strata adapter Python", executable=True)
    server = require_file(path / "serve/server.py", "Strata adapter")
    adapter_args = server_options(settings, {"--engine", "--config"})
    adapter_env.setdefault("STRATA_KEEP_LEFTOVERS", "1")
    adapter_env["SCREAM_INKLING_TOOL_STREAM"] = "0"
    worker_only_env = {key: worker_env.get(key) for key in settings["env"]
                       if worker_env.get(key) != adapter_env.get(key)}
    required = NATIVE_ENV_FLAGS.get(backend, {}) if backend == "strata-inkling" else {}
    worker_only_env.update({key: worker_env[key] for key in required if key in worker_env})
    # A saved device selection is worker-local and must survive the harness's listener device overlay.
    worker_only_env.update({key: worker_env[key] for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
                            if key in worker_env and (key in settings["env"] or worker_env[key] != ambient.get(key))})
    cfg.update(env=worker_only_env, host=settings["host"], port=settings["port"], scream_backend=backend)
    if backend == "strata-inkling":
        cfg["arch"] = "inkling2_loop"

    def argv(config):
        return [python, server, "--engine", "strata", "--config", str(config), *adapter_args]

    return cfg, argv, path, adapter_env


def native(settings, run_config, worker_env, options, portable):
    backend = settings["backend"]
    prompt_file, budget, token_output = portable
    cwd = Path.cwd()
    if backend == "q4e":
        if not settings["model"] or (prompt_file is None and not options.get("--prompts")):
            raise ValueError("q4e native requires model and prompt_file or q4e_prompt_file")
        if settings["context"] is not None:
            worker_env["Q4E_CTX"] = str(settings["context"])
        if prompt_file is None:
            require_supported((flag for flag, value in options.items() if list(occurrences(value))),
                              Q4E_DIRECT_FLAGS, "standalone q4e native prompt-file mode")
        else:
            options["--native"] = options.pop("--model")
        args = list(option_args(options))
    elif backend == "ink2_v1":
        data = Path(settings["data_dir"]).absolute() if settings["data_dir"] else None
        options = megla_worker_options(settings, options, data)
        if not options.get("--model") or (prompt_file is None and not (options.get("--tokens") or options.get("--serve"))):
            raise ValueError("Megla native requires model or data_dir and binary_token_file, prompt_file or a service socket")
        args = list(option_args(options))
    else:
        args, cwd = strata_native_run(settings, settings["binary"], options, run_config)
        if {"--sampling", "--num-passes"} & set(args):
            raise ValueError(f"standalone {backend} cannot translate saved Unified --sampling or --num-passes")
    if prompt_file is None:
        if backend == "strata-split" and "--serve" not in args:
            raise ValueError("strata-split native requires engine_options.serve=true or prompt_file")
        return None, args, cwd
    if backend == "ink2_v1" and "--serve" in args:
        raise ValueError("Megla prompt_file cannot be combined with a service socket")
    if {"--tokens", "--tokens-file", "--prompts", "--prompt-ids", "--dump", "--max-new", "--gen"} & set(args):
        raise ValueError("prompt_file conflicts with a native prompt, dump or generation flag")
    cfg = {"backend": backend, "worker_args": args, "prompt_file": prompt_file,
           "max_new_tokens": budget, "token_output_file": token_output}
    return cfg, None, cwd


def complete_http_plan(template_path, settings, worker_env):
    template = read_document(template_path)
    for key in ("model", "requests", "devices"):
        if not isinstance(template.get(key), str) or not template[key].strip():
            raise ValueError(f"benchmark plan template requires {key}")
    host = ipaddress.ip_address(settings["host"])
    if not host.is_loopback:
        raise ValueError("model_pairs requires a loopback listener")
    declared = settings["env"]
    if ("CUDA_VISIBLE_DEVICES" in declared and worker_env.get("CUDA_VISIBLE_DEVICES") != template["devices"]
            or "CUDA_DEVICE_ORDER" in declared and worker_env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise ValueError("recipe CUDA selection must agree with the model benchmark plan devices and PCI_BUS_ID order")
    for key in ("requests", "token_file"):
        if template.get(key) is not None:
            template[key] = str((template_path.absolute().parent / template[key]).resolve(strict=True))
    address = f"[{host}]" if host.version == 6 else str(host)
    template["url"] = f"http://{address}:{settings['port']}"
    return template


def template_artifacts(spec):
    if not isinstance(spec, dict):
        raise ValueError("benchmark template launch must be an object")
    artifacts = spec.get("artifacts", [])
    if not isinstance(artifacts, list) or not all(isinstance(path, str) and path for path in artifacts):
        raise ValueError("benchmark template artifacts must be a list of file paths")
    cwd = Path(spec.get("cwd") or ".")
    return [str((cwd / path).resolve(strict=True)) for path in artifacts]


def build_launch(args, recipe_args, ambient):
    settings, run_config, adapter_env, worker_env, options, portable, provenance = resolve_inputs(recipe_args, ambient)
    backend, mode = settings["backend"], settings["mode"]
    original_cwd = run_config.get("cwd") or Path.cwd()
    worker = select_executable(args.worker, run_config, original_cwd)
    expected = ALIASES.get(backend, "ink2_v1")
    if backend == "ink2_v1":
        cards = list(occurrences(options.pop("--inkling-cards", None)))
        if cards and cards not in ([["1"]], [["2"]]):
            raise ValueError("engine_options.inkling_cards must provide one operand, 1 or 2")
        requested = cards[0][0] if cards else "2"
        if worker_env.get("INK2_CARDS", requested) != requested:
            raise ValueError("select Megla card count explicitly with engine_options.inkling_cards")
        if requested == "1":
            expected = "ink2_1c"
        if (Path(worker).name == "ink2_1c") != (requested == "1"):
            raise ValueError(f"select the discrete Megla {expected} worker for {requested} card(s)")
    workers = {"baseline": worker}
    if args.unified_worker is not None:
        if mode != "serve":
            raise ValueError("worker-only HTTP pairs require serve mode; materialize native runs separately")
        if args.unified_worker.name != expected:
            raise ValueError(f"select the Unified {expected} dispatcher alias")
        unified_worker = require_file(args.unified_worker, "Unified worker alias", executable=True)
        if Path(unified_worker).samefile(worker):
            raise ValueError("the paired workers must be different executables")
        dispatcher = {
            "strata": "scream-alias-strata",
            "strata-split": "scream-alias-strata-split",
        }.get(backend, "scream-p100")
        native_artifacts = unified_worker_artifacts(Path(unified_worker))
        if (Path(unified_worker).resolve().name != dispatcher or not native_artifacts
                or not all(path.is_file() for path in native_artifacts)):
            raise ValueError("the Unified worker alias must select its installed dispatcher and native module")
        workers["candidate"] = unified_worker

    out = args.directory.absolute()
    if mode == "serve":
        cfg, command, cwd, env = serving(
            settings, run_config, adapter_env, worker_env, options, portable, ambient)
    else:
        cfg, flags, cwd = native(settings, run_config, worker_env, options, portable)
        command, env = wrapper, worker_env

    launch = {}
    template = getattr(args, "plan_template", None)
    if template is not None:
        if len(workers) != 2:
            raise ValueError("--plan-template requires a serving pair with --unified-worker")
        launch.update(complete_http_plan(template, settings, worker_env))
    launch["recipe"] = provenance
    if mode == "serve" and template is None:
        launch["listener"] = {"host": settings["host"], "port": settings["port"]}
    files = {}
    for role, exe in workers.items():
        if cfg is None:
            argv = [exe, *flags]
        else:
            path = out / f"{role}-run.json"
            files[path] = {**cfg, "exe": exe}
            argv = command(path)
        inherited_artifacts = template_artifacts(launch.get(role, {}))
        launch[role] = launch_spec(argv, cwd, env, ambient)
        launch[role]["artifacts"].extend(inherited_artifacts)
        if cfg and "adapter" in cfg:
            launch[role]["artifacts"].extend(cfg["adapter"][:2])
        if cfg and ("adapter" in cfg or "prompt_file" in cfg):
            unified_dir = Path(__file__).resolve().parents[2] / "unified"
            launch[role]["artifacts"].extend(str(unified_dir / name)
                                             for name in ("scream.py", "native_prompt_file.py"))
    if len(workers) == 2:
        launch["worker_only"] = True
    files[out / "launch.json"] = launch
    for payload in files.values():
        reject_credentials(payload)
    out.mkdir(mode=0o700, parents=True)
    for path, data in files.items():
        write_private(path, data)
    return out / "launch.json"


def run_configured(path):
    cfg = read_document(path)
    command = [cfg["exe"], *cfg["worker_args"]]
    if "adapter" in cfg:
        def interrupted(signum, _frame):
            for sig in STOP_SIGNALS:
                signal.signal(sig, signal.SIG_IGN)
            raise Interrupted(signum)
        for sig in STOP_SIGNALS:
            signal.signal(sig, interrupted)
        try:
            return run_megla_service(command, cfg["adapter"], dict(os.environ))
        except Interrupted as error:
            return 128 + error.signum
    return run_prompt_file(cfg["exe"], cfg["backend"], cfg["worker_args"], dict(os.environ),
                           cfg["prompt_file"], cfg["max_new_tokens"], cfg["token_output_file"], standalone=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Place the Unified --cookbook, --recipe and other overrides after --.")
    if argv[:1] == ["_run"]:
        parser.add_argument("--config", required=True)
        try:
            return run_configured(parser.parse_args(argv[1:]).config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    parser.add_argument("directory", type=Path, help="new private output directory")
    parser.add_argument("--worker", type=Path, help="discrete executable (defaults to the imported run file's exe)")
    parser.add_argument("--unified-worker", type=Path, help="optional Unified worker alias for a serving pair")
    parser.add_argument("--plan-template", type=Path, help="existing HTTP workload plan to fill with the generated serving pair")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    try:
        path = build_launch(args, argv[split + 1:], dict(os.environ))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
