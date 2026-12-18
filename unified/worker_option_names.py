"""Configuration names whose worker spelling or operand semantics vary."""
SLOTS = ("--concurrent-requests", "--batch")
KV = ("--kv-cache-format", "--kv", "--kv-dtype")
VOCAB = ("--draft-vocab",)
LENGTH = "--max-new-tokens"

WORKER_FLAGS = {
    "ink2_v1": {
        "--draft-vocab": VOCAB,
        "--draft-model-file": ("--draft-model-file", "--mtp"),
        LENGTH: (LENGTH, "--gen"),
        "--layer-dump-directory": ("--layer-dump-directory", "--dump"),
        "--tokens": ("--binary-token-file", "--tokens"),
    },
    "strata-inkling": {
        "--parallel": (*SLOTS, "--parallel", "--slots"),
        "--kv": KV,
        "--draft-model-file": ("--draft-model-file", "--dspark"),
        "--benchmark-new-tokens": ("--benchmark-new-tokens", "--gen"),
        "--prompt-ids": ("--benchmark-prompt-ids", "--prompt-ids"),
        "--vision": ("--vision-pack", "--vision"),
    },
    "strata": {
        "--batch": (*SLOTS, "--slots"),
        "--kv": ("--kv-cache-format", "--kv"),
        "--mtp-draft-vocab": (*VOCAB, "--mtp-draft-vocab"),
        "--mtp-runtime-directory": ("--mtp-runtime-directory", "--mtp"),
        LENGTH: (LENGTH, "--max-new"),
        "--greedy-decoding": ("--greedy-decoding", "--greedy"),
        "--tokens": ("--inline-token-ids", "--tokens"),
        "--tokens-file": ("--text-token-file", "--tokens-file"),
    },
    "strata-split": {
        "--batch": SLOTS,
        "--draft-vocab": VOCAB,
        "--mtp-runtime-directory": ("--mtp-runtime-directory", "--mtp"),
    },
    "q4e": {
        "--batch": SLOTS,
        "--draft-vocab": VOCAB,
        LENGTH: (LENGTH, "--greedy"),
        "--q4e-prompt-file": ("--q4e-prompt-file", "--prompts"),
        "--q4e-dump-prefix": ("--q4e-dump-prefix", "--dump"),
    },
}

# These names describe launcher workflows and are consumed before exec.
PORTABLE_OPTIONS = ("--prompt-file", "--token-output-file", LENGTH)
INKLING_KV_ALIASES = {"f16": "fp16", "fp8_e4m3": "fp8", "i8": "k8v8", "q8": "k8v8"}


def option_names(backend):
    return WORKER_FLAGS.get(backend, {})


def worker_equivalences(backend):
    return tuple(set(flags) | {worker} for worker, flags in option_names(backend).items())


def canonicalize_options(options, backend, controls, select_name):
    result = options.copy()
    if backend == "q4e" and "--mtp" in options and not controls["legacy_names"]:
        raise ValueError("q4e uses its embedded draft layer; set engine_options.spec to control it")
    for names in option_names(backend).values():
        canonical, *aliases = names
        if not controls["legacy_names"]:
            old = next((alias for alias in aliases if alias in options), None)
            if old is not None:
                raise ValueError(f"{old} is a legacy name on {backend}; use engine_options.{canonical[2:].replace('-', '_')} "
                                 "or enable --legacy-names")
        selected = select_name(canonical, aliases, options, controls["legacy_name_precedence"] == "legacy")
        if selected is not None:
            for name in names:
                result.pop(name, None)
            result[canonical] = options[selected]
    if backend == "strata-inkling" and "--kv-cache-format" in result:
        raw = result["--kv-cache-format"]
        value = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
        if isinstance(value, str) and value in INKLING_KV_ALIASES:
            standard = INKLING_KV_ALIASES[value]
            if not controls["legacy_names"]:
                raise ValueError(f"{value} is a legacy KV format; use {standard} or enable --legacy-names")
            result["--kv-cache-format"] = standard
    return result


def translate_options(options, backend):
    translations = {
        flags[0]: {"--draft-model-file": "--dspark" if backend == "strata-inkling" else "--mtp",
                   "--mtp-runtime-directory": "--mtp",
                   "--benchmark-new-tokens": "--gen",
                   "--layer-dump-directory": "--dump",
                   "--q4e-prompt-file": "--prompts",
                   "--q4e-dump-prefix": "--dump",
                   "--greedy-decoding": "--greedy",
                   LENGTH: {"ink2_v1": "--gen", "strata": "--max-new", "q4e": "--greedy"}.get(backend, LENGTH),
                   }.get(worker, worker)
        for worker, flags in option_names(backend).items()
    }
    return {(translations.get(flag, flag)): value for flag, value in options.items()}
