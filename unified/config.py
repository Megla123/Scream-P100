"""Resolve the Scream P100 launcher configuration before starting any process."""
import argparse
import json
import math
import os
import re
from pathlib import Path

from config_names import (DEFAULT_ENVIRONMENT_PREFIX, ENV_NAME, FLAG, LEGACY_LAUNCHER_PREFIX, LEGACY_SERVER_FLAGS,
                          LEGACY_SETTING_ENV, LEGACY_SETTING_FLAGS, MEGLA_ONE_CARD_ENV_ALIASES, NAMING_DEFAULTS, PREFIX,
                          collision, environment_members,
                          inherited_environment, launcher_environment, naming_controls, normalize_map, option_key,
                          select_name, setting_env, setting_flag)
from runtime_settings import FLOAT32_MAX, configured_reserves

BACKENDS = ("ink2_v1", "strata-inkling", "strata", "strata-split", "llama-cpp")
INSTALL_ROOT = Path(__file__).resolve().parents[1]
ENTRY_BINARY = os.environ.get("SCREAM_ENTRY_BINARY")
DEFAULTS = {
    "backend": None,
    "mode": "serve",
    "binary": ENTRY_BINARY or str(INSTALL_ROOT / "build-unified" / "scream-p100"),
    "llama_server": None,
    "host": "127.0.0.1",
    "port": 8080,
    "data_dir": None,
    "model": None,
    "context": None,
    "num_passes": None,
    "inkling_cards": None,
    "inkling_drafter": "auto",
    "inkling_draft_verification": "native",
    "sampler": "native",
    "sampling": {},
    "tool_streaming": "native",
    "vision_device": None,
    "vision_residency": "auto",
    "server_directory": None,
    "server_python": None,
    "strata_config": None,
    "engine_options": {},
    "server_options": {},
    "env": {},
    "strata_settings": {},
}
CONTROL_DEFAULTS = {"profile": None, "ignore_default_profile": False, "environment_precedence": "config"}
MAP_SETTINGS = {"engine_options", "server_options", "env", "strata_settings", "sampling"}
STRATA_OWNED_FIELDS = {"exe", "args", "env", "host", "port"}
INKLING_FLAG_GROUPS = (("--parallel", "--batch", "--slots"), ("--kv", "--kv-dtype"))
INKLING_EQUIVALENTS = (*INKLING_FLAG_GROUPS, ("--gpus", "--devices"), ("--repetition-guard", "--no-anti-loop"))
PROTECTED_WORKER_FLAGS = {"--model", "--native", "--ctx", "--max-context", "--num-passes", "--sampler", "--sampling",
                          "--inkling-draft-verification", "--inkling-cards"}
INTEGER_SETTINGS = {"port": (0, 65535), "context": (1, 2**31 - 1), "num_passes": (1, 2**31 - 1),
                    "inkling_cards": (1, 2)}
MEGLA_ONE_CARD_ENV = {
    "INK2_1C_PLAN": str(INSTALL_ROOT / "engine-inkling2/data/plan_1c.txt"),
    "INK2_1C_CACHE_MB": "1536",
    "INK2_1C_MARGIN_MB": "150",
    "INK2_1C_SHARE": "1",
    "INK2_1C_SCRATCH_MB": "0",
}
STRATA_SAMPLING_FLAGS = {"--temperature": "temperature", "--greedy": "temperature",
                         "--top-p": "top_p", "--top-k": "top_k", "--seed": "seed"}
NATIVE_ENV_FLAGS = {
    "strata-split": {"FNX_ROPE_SCALE": ("--rope-scale",)},
    "strata-inkling": {
        "IK2_EP_SPLIT": ("--ep-split",),
        "IK2_GPUS": ("--gpus", "--devices"),
        "STRATA_INK_SPEC_BEAM": ("--draft-beam",),
        "STRATA_INK_SPEC_COST": ("--draft-cost",),
        "STRATA_INK_SPEC_PLAIN": ("--draft-plain",),
    },
}
MEGLA_LOOP_ENV = {"INK2_LOOP_MINP": "50", "INK2_LOOP_LAST": "0"}
BACKEND_STARTUP_ENV = {
    "ink2_v1": {
        *MEGLA_LOOP_ENV,
        # Native worker controls passed through to the CUDA engine.
        "INK2_1C_EXP_MB", "INK2_1C_Q8_FP4", "INK2_AMAX", "INK2_ATTN_OLD",
        "INK2_ATT_PV", "INK2_ATT_ROWS", "INK2_ATT_W", "INK2_ATT_W_MIN", "INK2_CATM", "INK2_CKPT",
        "INK2_CKPT_EVERY", "INK2_CKPT_GAP", "INK2_CKPT_MB", "INK2_CKSPARE", "INK2_COMB2", "INK2_COMB4_MIN",
        "INK2_D2_QMIN", "INK2_D2_ROWS", "INK2_DS_PMIN", "INK2_DS_RING", "INK2_DS_ROWS", "INK2_DS_T1",
        "INK2_FEED_T", "INK2_FP4_ILV", "INK2_FUSE2", "INK2_FUSE_OFF", "INK2_G1W", "INK2_G1WPB", "INK2_G6",
        "INK2_GEMM2", "INK2_GEMM5", "INK2_GRAF", "INK2_KV8", "INK2_KV8_F16", "INK2_KV8_PART",
        "INK2_KV8_ROT", "INK2_MIX3", "INK2_MT", "INK2_NG_MIN", "INK2_NUMA", "INK2_PARK_MB", "INK2_PARK_MIN",
        "INK2_PERM", "INK2_PF_ATTB", "INK2_PF_CHUNK", "INK2_PF_DEQ", "INK2_PF_MIN", "INK2_PF_OFF",
        "INK2_PF_QSF", "INK2_PF_QSF_MAX", "INK2_PF_RB", "INK2_PF_SMB", "INK2_PF_ZIP", "INK2_PV_SPLIT",
        "INK2_Q8G", "INK2_R6WPB", "INK2_R7TPB", "INK2_ROWS2", "INK2_ROWS3", "INK2_SHARE", "INK2_SNAP",
        "INK2_STARE", "INK2_T1TT", "INK2_TILE_S", "INK2_VRAM_LOG", "INK2_WIN_SEG", "INK2_XLL",
        "INK2_XSPLIT", "INK2_READ_EXPERTS", "INK2_READ_EXACT",
        # Controls read by the HTTP adapter and launcher.
        "INK2_PICTURES", "INK2_VISION_TIMEOUT_SECONDS", "INK2_WATCH",
        "INK2_ANSWER_RESERVE", "INK2_EFFORT", "INK2_EMPTY_NOTE", "INK2_EMPTY_STEP",
        "INK2_ENGINE_SECONDS", "INK2_FORCE_MIN_P", "INK2_FORCE_TEMP", "INK2_IMG_DIR",
        "INK2_JSON_SCHEMA", "INK2_LENIENT", "INK2_LOG_EVERY", "INK2_MIN_P", "INK2_OA_LOOKUP",
        "INK2_OA_MTP", "INK2_SAMPLING", "INK2_STREAM_TOOL_ARGUMENTS", "INK2_THINK_BUDGET",
        "INK2_THINK_BUDGET_TOOLS", "INK2_THINK_ONCE", "INK2_TOOL_ERROR",
        "INK2_LOOP_BAN", "INK2_LOOP_CALL", "INK2_LOOP_CALL_NOTE", "INK2_LOOP_COLLAPSE",
        "INK2_LOOP_CYCLE", "INK2_LOOP_CYCLE_MAX", "INK2_LOOP_DROP", "INK2_LOOP_MASK",
        "INK2_LOOP_MODE", "INK2_LOOP_NORM", "INK2_LOOP_NOTE", "INK2_LOOP_PAR",
        "INK2_LOOP_RESAMPLE", "INK2_LOOP_SEED", "INK2_LOOP_SIG", "INK2_LOOP_SYSTEM",
        "INK2_LOOP_TEXT", "INK2_LOOP_TURNS", "INK2_LOOP_USER", "INK2_LOOP_USER_MSG",
    },
    "strata": {"FNX_PF_STAGE_USED"},
    "strata-split": {"FNX_PF_STAGE_USED", "FNX_SSD_EXPERTS", "FNX_SSD_RAM_GIB", "FNX_SSD_AHEAD", "FNX_SSD_THREADS", "FNX_SSD_COPIERS"},
}
SAMPLING_ORDER = (
    "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "frequency_penalty",
    "presence_penalty", "penalty_last_n", "seed",
)
SAMPLING_KEYS = set(SAMPLING_ORDER)
SAMPLING_INTEGER_KEYS = {"top_k", "penalty_last_n", "seed"}
STRATA_SAMPLING_ALIASES = {"repeat_penalty": "repetition_penalty", "repeat_last_n": "penalty_last_n"}
JOINED_FLAG = re.compile(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$")
LAUNCHER_ENV = {"INK2_ENGINE_PID", "INK2_STRATA_SAMPLER", "INK2_SAMPLING_DEFAULTS", "SCREAM_INKLING_TOOL_STREAM"}


def object_with_unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def json_value(text):
    def invalid_constant(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(text, object_pairs_hook=object_with_unique_keys, parse_constant=invalid_constant)


def mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def check_keys(values, allowed, name):
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"unknown {name}: {', '.join(sorted(unknown))}")


def merge(lower, higher):
    result = lower.copy()
    for key, value in higher.items():
        if key == "strata_settings":
            result[key] = merge_nested(result.get(key, {}), mapping(value, key))
        elif key in ("engine_options", "server_options"):
            overlay = mapping(value, key)
            result[key] = {name: item for name, item in result.get(key, {}).items() if name not in overlay}
            result[key].update(overlay)
        elif key in MAP_SETTINGS:
            result[key] = {**result.get(key, {}), **mapping(value, key)}
        else:
            result[key] = value
    return result


def merge_nested(lower, higher):
    result = lower.copy()
    for key, value in higher.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_nested(result[key], value)
        else:
            result[key] = value
    return result


def packaged_resource(name):
    if ENTRY_BINARY:
        built = Path(ENTRY_BINARY).with_name("scream-" + name.replace("_", "-"))
        if built.is_file():
            return built
    return Path(__file__).with_name(name)


def profiles_from(document, legacy_wins):
    path = packaged_resource("builtin_profiles.json")
    profiles = {}
    for entries in (read_document(path), mapping(document.get("profiles", {}), "profiles")):
        merge_profiles(profiles, entries, legacy_wins)
    if "default" not in profiles:
        raise ValueError(f"{path} must define the default profile")
    return profiles


def normalize_settings(layer, legacy_wins):
    return {key: normalize_map(key, value, legacy_wins) if key in MAP_SETTINGS else value
            for key, value in layer.items()}


INGREDIENT_SOURCE = {"url", "repository", "revision", "file"}
INGREDIENT_COMPONENT = {"description", "local_path", "working_directory", "required", "source", "install", "build", "run"}


def ingredient_text(value, path):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{path} must be a nonempty string")


def validate_ingredient_fields(fields, allowed, path):
    check_keys(mapping(fields, path), allowed, f"field in {path}")
    for name, value in fields.items():
        key = f"{path}.{name}"
        if value is None:
            continue
        if name == "source":
            validate_ingredient_fields(value, INGREDIENT_SOURCE, key)
        elif name == "required":
            if type(value) is not bool:
                raise ValueError(f"{key} must be true or false")
        elif name in {"install", "build", "run"}:
            if not isinstance(value, list):
                raise ValueError(f"{key} must be an array of command strings")
            for command in value:
                ingredient_text(command, key)
        else:
            ingredient_text(value, key)


def validate_ingredients(value, path="ingredients"):
    ingredients = mapping(value, path)
    check_keys(ingredients, {"model", "prerequisites", "services"}, f"section in {path}")
    validate_ingredient_fields(ingredients.get("model", {}), {"file", "reference", "source"}, f"{path}.model")
    for section in ("prerequisites", "services"):
        key = f"{path}.{section}"
        for name, component in mapping(ingredients.get(section, {}), key).items():
            ingredient_text(name, f"{key} name")
            if component is not None:
                validate_ingredient_fields(component, INGREDIENT_COMPONENT, f"{key}.{name}")
    return ingredients


def with_model_ingredient(settings, ingredients):
    model = ingredients.get("model", {})
    if "file" in model and "model" not in settings:
        return {**settings, "model": model["file"]}
    return settings


def merge_profiles(profiles, entries, legacy_wins):
    for name, value in entries.items():
        if not name.strip():
            raise ValueError("profile names cannot be empty")
        entry = mapping(value, f"profile {name!r}")
        check_keys(entry, {"extends", "settings", "ingredients"}, f"field in profile {name!r}")
        previous = profiles.get(name, {})
        settings = mapping(entry.get("settings", {}), f"settings for {name!r}")
        check_keys(settings, DEFAULTS.keys(), f"setting in profile {name!r}")
        parent = entry.get("extends", previous.get("extends"))
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ValueError(f"parent of profile {name!r} must be a profile name")
        if name == "default" and parent is not None:
            raise ValueError("the default profile cannot extend another profile")
        ingredients = validate_ingredients(entry.get("ingredients", {}), f"profile {name!r}.ingredients")
        settings = with_model_ingredient(normalize_settings(settings, legacy_wins), ingredients)
        profiles[name] = {"extends": parent,
                          "settings": merge(previous.get("settings", {}), settings),
                          "ingredients": merge_nested(previous.get("ingredients", {}), ingredients)}


def lineage(profiles, name):
    chain = []
    seen = set()
    while name is not None:
        if name in seen:
            raise ValueError(f"profile inheritance cycle: {' -> '.join([*chain, name])}")
        if name not in profiles:
            raise ValueError(f"unknown profile {name!r}")
        seen.add(name)
        chain.append(name)
        name = profiles[name].get("extends")
    return reversed(chain)


def validate_settings(values):
    if values["backend"] is not None and values["backend"] not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}")
    if values["mode"] not in ("serve", "native"):
        raise ValueError("mode must be serve or native")
    sampler, backend = values["sampler"], values["backend"]
    drafter = values["inkling_drafter"]
    if backend == "ink2_v1":
        for name, limit in (("INK2_LOOP_MINP", 999), ("INK2_LOOP_LAST", None), ("INK2_READ_EXACT", 2147483647)):
            value = values["env"].get(name)
            if value is None:
                continue
            try:
                raw = scalar_text(value)
                number = int(raw) if re.fullmatch(r"[+-]?[0-9]+", raw) else -1
            except ValueError:
                number = -1
            if number < 0 or (limit is not None and number > limit):
                valid = f"an integer from 0 to {limit}" if limit is not None else "a nonnegative integer"
                raise ValueError(f"env.{name.lower()} must be {valid}")
        experts = values["env"].get("INK2_READ_EXPERTS")
        if experts is not None:
            counts = scalar_text(experts).split(",")
            if not 1 <= len(counts) <= 3 or any(count.strip() not in {"1", "2", "3", "4", "5", "6", "7", "8"} for count in counts):
                raise ValueError("env.ink2_read_experts must contain one to three comma-separated counts from 1 to 8")
        watch = values["env"].get("INK2_WATCH")
        if watch is not None and scalar_text(watch) not in ("0", "1"):
            raise ValueError("env.ink2_watch must be 0 or 1")
    stage_used = values["env"].get("FNX_PF_STAGE_USED")
    if backend in ("strata", "strata-split") and stage_used is not None:
        try:
            raw = scalar_text(stage_used)
            rows = int(raw) if re.fullmatch(r"[+-]?[0-9]+", raw) else -1
        except ValueError:
            rows = -1
        if not 0 <= rows <= 2147483647:
            raise ValueError("env.fnx_pf_stage_used must be an integer from 0 to 2147483647")
    if drafter not in ("auto", "dspark", "dflash2", "off"):
        raise ValueError("inkling_drafter must be auto, dspark, dflash2 or off")
    if drafter != "auto" and backend not in (None, "ink2_v1"):
        raise ValueError("inkling_drafter applies to the Megla Inkling backend")
    if values["inkling_cards"] is not None and backend not in (None, "ink2_v1"):
        raise ValueError("inkling_cards applies to the Megla Inkling backend")
    if backend == "llama-cpp":
        if values["mode"] != "serve":
            raise ValueError("llama-cpp requires mode=serve")
        if values["num_passes"] is not None:
            raise ValueError("num_passes applies to the native Scream backends")
        if values["vision_device"] is not None or values["vision_residency"] != "auto":
            raise ValueError("llama-cpp configures its projector through llama-server options")
    if sampler not in ("native", "strata-inkling"):
        raise ValueError("sampler must be native or strata-inkling")
    if sampler == "strata-inkling" and backend not in (None, "ink2_v1", "strata-inkling"):
        raise ValueError("the Strata Inkling sampler requires an Inkling execution path")
    verification = values["inkling_draft_verification"]
    if verification not in ("native", "target", "rejection"):
        raise ValueError("inkling_draft_verification must be native, target or rejection")
    if verification != "native" and backend not in (None, "ink2_v1", "strata-inkling"):
        raise ValueError("inkling_draft_verification requires an Inkling execution path")
    if verification == "rejection" and backend == "ink2_v1" and sampler != "strata-inkling":
        raise ValueError("Megla rejection draft verification requires sampler=strata-inkling")
    streaming = values["tool_streaming"]
    if streaming not in ("native", "incremental", "buffered"):
        raise ValueError("tool_streaming must be native, incremental or buffered")
    if streaming != "native" and backend not in (None, "ink2_v1", "strata-inkling"):
        raise ValueError("tool_streaming requires an Inkling execution path")
    if values["vision_residency"] not in ("auto", "resident", "on-demand"):
        raise ValueError("vision_residency must be auto, resident or on-demand")
    if backend == "ink2_v1" and sampler == "native" and any(value is not None for value in values["sampling"].values()):
        raise ValueError("Megla sampling defaults require sampler=strata-inkling")
    check_keys(values["sampling"], SAMPLING_KEYS, "sampling setting")
    for key, value in values["sampling"].items():
        if value is None:
            continue
        if key in SAMPLING_INTEGER_KEYS:
            if type(value) is not int:
                raise ValueError(f"sampling.{key} must be an integer")
        elif type(value) not in (int, float) or not -FLOAT32_MAX <= value <= FLOAT32_MAX:
            raise ValueError(f"sampling.{key} must be a finite number representable by the sampler")
    for key in ("host", "binary", "llama_server", "data_dir", "model", "vision_device", "server_directory", "server_python", "strata_config"):
        value = values[key]
        if value is None and DEFAULTS[key] is None:
            continue
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError(f"{key} must be a nonempty string")
    for key, (low, high) in INTEGER_SETTINGS.items():
        value = values[key]
        if value is None and DEFAULTS[key] is None:
            continue
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
    if drafter in ("dflash2", "dspark") and values["num_passes"] not in (None, 3):
        raise ValueError("the selected Inkling drafter requires three passes")
    for key, value in values["env"].items():
        if not ENV_NAME.fullmatch(key) or key in LAUNCHER_ENV:
            raise ValueError(f"{key!r} cannot be set in env")
        if value is not None:
            scalar_text(value)
    for group in ("engine_options", "server_options"):
        for key, value in values[group].items():
            if not FLAG.fullmatch(key):
                raise ValueError(f"invalid {group} flag {key!r}")
            try:
                tuple(occurrences(value))
            except ValueError as error:
                raise ValueError(f"{group} {key!r}: {error}") from error
    check_keys(
        {key: None for key in values["strata_settings"] if key in STRATA_OWNED_FIELDS},
        set(),
        "launcher-owned strata_settings field",
    )
    if "vram_reserves" in values["strata_settings"]:
        configured_reserves(values["strata_settings"]["vram_reserves"])


def scalar_text(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str) and "\0" not in value:
        return value
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return str(value)
    raise ValueError(f"expected a string, number or boolean, received {value!r}")


def occurrences(value):
    if value is False or value is None:
        return
    if value is True:
        yield []
        return
    if not isinstance(value, list):
        value = [value]
    groups = value if any(isinstance(item, list) for item in value) else [value]
    for group in groups:
        if not isinstance(group, list):
            raise ValueError("use an array of arrays for repeated options")
        tokens = [scalar_text(item) for item in group]
        if any(token.startswith("--") for token in tokens):
            raise ValueError("option operands cannot contain another long option")
        yield tokens


def normalize_strata_args(args, key):
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"Strata run configuration {key} must be an array of strings")
    result = []
    for arg in args:
        joined = JOINED_FLAG.fullmatch(arg)
        # Match Strata's treatment of an operand following a standalone flag.
        if joined and not (result and FLAG.fullmatch(result[-1]) and not arg.startswith(joined[1] + "=")):
            result.extend((joined[1], joined[2].strip()))
        else:
            result.append(arg)
    return result


def env_setting(name, text):
    if name in {*INTEGER_SETTINGS, "ignore_default_profile", *MAP_SETTINGS}:
        return json_value(text)
    return text


def strata_inkling_layer(layer, native, legacy_wins):
    flags = mapping(layer.get("engine_options", {}), "engine_options")
    if not flags:
        return layer
    aliases = {}
    for group in INKLING_EQUIVALENTS:
        selected = select_name(group[0], group[1:], flags, legacy_wins)
        if selected is None:
            continue
        for flag in group:
            aliases[flag] = None
        # One operand to --gpus is a count. One operand to --devices is an ordinal.
        aliases[selected] = selected if selected == "--devices" else group[0]
    canonical = {}
    for flag, value in flags.items():
        name = aliases.get(flag, flag)
        if name is None:
            continue
        if flag == "--no-anti-loop":
            if value is not None and type(value) is not bool:
                raise ValueError("--no-anti-loop must be a switch")
            value = "off" if value else None
        canonical[name] = value
    layer = {**layer, "engine_options": canonical}
    if not native or "--temp" not in canonical:
        return layer
    args = list(occurrences(canonical.pop("--temp")))
    if any(len(operands) != 1 for operands in args):
        raise ValueError("--temp requires one numeric value")
    try:
        temperature = float(args[-1][0]) if args else None
    except ValueError as error:
        raise ValueError("--temp requires one numeric value") from error
    sampling = mapping(layer.get("sampling", {}), "sampling").copy()
    if "temperature" in sampling:
        collision("sampling.temperature", ["--temp"], "--temp" if legacy_wins else "sampling.temperature")
    if legacy_wins or "temperature" not in sampling:
        sampling["temperature"] = temperature
    return {**layer, "sampling": sampling}


def normalize_sampling_aliases(block, legacy_wins):
    sample = mapping(block, "sampling").copy()
    for alias, name in STRATA_SAMPLING_ALIASES.items():
        if alias in sample:
            picked = select_name(name, (alias,), sample, legacy_wins)
            sample[name] = sample[picked]
            del sample[alias]
    return sample


def strata_sampling_defaults(block):
    if block is None:
        return dict.fromkeys(SAMPLING_KEYS)
    saved = mapping(block, "Strata run configuration sampling").copy()
    for alias, key in STRATA_SAMPLING_ALIASES.items():
        if alias in saved:
            if saved[alias] is not None and saved.get(key) is not None:
                raise ValueError(f"Strata sampling specifies both {key} and {alias}")
            if saved.get(key) is None:
                saved[key] = saved[alias]
    values = {key: value for key, value in saved.items() if key in SAMPLING_KEYS}
    for key in values.keys() & SAMPLING_INTEGER_KEYS:
        value = values[key]
        if type(value) is float and value.is_integer():
            values[key] = int(value)
    return values


def strata_sampling_layer(layer):
    nested = mapping(layer.get("strata_settings", {}), "strata_settings")
    if "sampling" not in nested:
        return layer
    return {**layer, "sampling": {**strata_sampling_defaults(nested["sampling"]),
                                   **mapping(layer.get("sampling", {}), "sampling")}}


def strata_sampling_flags(layer, named_temperature, legacy_wins):
    flags = mapping(layer.get("engine_options", {}), "engine_options")
    named = mapping(layer.get("sampling", {}), "sampling")
    kept, sampling = {}, {}
    for flag, value in flags.items():
        key = STRATA_SAMPLING_FLAGS.get(flag)
        if key is None or (key == "temperature" and not named_temperature):
            kept[flag] = value
            continue
        if flag == "--seed":
            # The legacy native flag enables sampling as well as assigning the seed. A seed in the
            # sparse sampling block assigns the number only, so keep the separate mode switch.
            kept[flag] = value
        args = list(occurrences(value))
        if flag == "--greedy":
            if args not in ([], [[]]):
                raise ValueError("--greedy must be a switch")
            sampling[key] = 0.0 if args else None
            continue
        if any(len(operands) != 1 for operands in args):
            raise ValueError(f"{flag} requires one numeric value")
        try:
            number = (int if key in SAMPLING_INTEGER_KEYS else float)(args[-1][0]) if args else None
        except ValueError as error:
            raise ValueError(f"{flag} requires one numeric value") from error
        # The layer engine treats zero or a wider shortlist as the full 64 candidates.
        if key == "top_k" and number is not None and (number == 0 or number > 64):
            number = 64
        sampling[key] = number
    if "seed" in named and named["seed"] is None:
        kept["--seed"] = None
    for member in sampling.keys() & named.keys():
        aliases = [flag for flag in flags if STRATA_SAMPLING_FLAGS.get(flag) == member]
        key = f"sampling.{member}"
        collision(key, aliases, aliases[-1] if legacy_wins else key)
    return {**layer, "engine_options": kept, "sampling": {**named, **sampling} if legacy_wins else {**sampling, **named}}


def configuration_sources(document, cli, environ):
    document = mapping(document, "configuration")
    check_keys(document, {*CONTROL_DEFAULTS, *NAMING_DEFAULTS, "settings", "profiles"}, "configuration field")
    naming = naming_controls(document, cli, environ, json_value)
    keys = (DEFAULTS.keys() | CONTROL_DEFAULTS.keys()) - LEGACY_SETTING_ENV.keys()
    named = launcher_environment(environ, naming, keys)
    settings = mapping(document.get("settings", {}), "settings")
    check_keys(settings, DEFAULTS.keys(), "setting")
    profiles = profiles_from(document, naming["legacy_name_precedence"] == "legacy")
    for name in profiles:
        tuple(lineage(profiles, name))

    order = cli.get("environment_precedence", document.get("environment_precedence",
                    named.get("environment_precedence", CONTROL_DEFAULTS["environment_precedence"])))
    if order not in ("config", "environment"):
        raise ValueError("environment_precedence must be config or environment")
    controls = {**CONTROL_DEFAULTS, **naming, "environment_precedence": order}
    for key in ("profile", "ignore_default_profile"):
        if key in cli:
            controls[key] = cli[key]
        elif key in named and (order == "environment" or key not in document):
            controls[key] = env_setting(key, named[key])
        elif key in document:
            controls[key] = document[key]
    if type(controls["ignore_default_profile"]) is not bool:
        raise ValueError("ignore_default_profile must be true or false")
    selected = controls["profile"]
    if selected is not None and (not isinstance(selected, str) or not selected):
        raise ValueError("profile must be a profile name")

    chain = list(lineage(profiles, selected))
    if not controls["ignore_default_profile"] and "default" not in chain:
        chain.insert(0, "default")
    controls["profile"] = selected or (chain[-1] if chain else None)

    layers = [settings, *(profiles[name].get("settings", {}) for name in chain)]
    ingredients = {}
    for name in chain:
        ingredients = merge_nested(ingredients, profiles[name]["ingredients"])
    if ingredients:
        controls["ingredients"] = ingredients
    backend = scalar_setting("backend", layers, controls, cli, named)
    named.update(launcher_environment(environ, naming, LEGACY_SETTING_ENV,
                                      backend=backend if isinstance(backend, str) else None))
    return controls, layers, named


def scalar_setting(key, config_layers, controls, cli, named):
    if key in cli:
        return cli[key]
    if controls["environment_precedence"] == "environment" and key in named:
        return env_setting(key, named[key])
    for layer in reversed(config_layers):
        if key in layer:
            return layer[key]
    return env_setting(key, named[key]) if key in named else DEFAULTS[key]


def apply_native_precedence(values, bindings, ranks, run_config, saved_rank, user_rank):
    env, options = values["env"], values["engine_options"]
    saved = merge_nested(run_config, values["strata_settings"])
    args, user, written = (normalize_strata_args(saved[key], key) if isinstance(saved.get(key), list) else []
                           for key in ("args", "user_args", "args_written"))
    explicit_user = {}
    if user_rank is not None:
        bound_flags = {flag for flags in bindings.values() for flag in flags}
        for i, flag in enumerate(user):
            if not isinstance(flag, str) or flag not in bound_flags:
                continue
            if i + 1 >= len(user) or not isinstance(user[i + 1], str) or FLAG.fullmatch(user[i + 1]):
                raise ValueError(f"Strata run configuration user_args {flag} requires one operand")
            explicit_user.pop(flag, None)
            explicit_user[flag] = user[i + 1]
    for key, flags in bindings.items():
        flags_from_user = {flag: arg for flag, arg in explicit_user.items() if flag in flags}
        option_rank = max(ranks["engine_options"].get(flag, -1) for flag in flags)
        if flags_from_user and user_rank > option_rank:
            # These options were provided through the unified configuration, so they take precedence
            # over the imported args and their edit history just like engine_options would.
            for flag in flags:
                if flag in options:
                    options[flag] = None
            for flag, arg in flags_from_user.items():
                options.pop(flag, None)
                options[flag] = arg
                ranks["engine_options"][flag] = user_rank
        overrides_saved = any(flag in options for flag in flags)
        active = {}
        for flag in flags:
            if flag in options:
                if options[flag] is not None and options[flag] is not False:
                    active[flag] = ranks["engine_options"][flag]
            elif not overrides_saved and (flag in args or (flag in user and flag not in written)):
                # Strata's saved user arguments stop applying when removed from edited args.
                active[flag] = saved_rank
        flag_rank = max([*(ranks["engine_options"].get(flag, -1) for flag in flags), *active.values()])
        for flag, rank in active.copy().items():
            if rank < flag_rank:
                options[flag] = None
                del active[flag]
        if not active:
            continue
        env_value = env.get(key)
        blank_is_unset = key in ("IK2_GPUS", "IK2_EP_SPLIT") and env_value == ""
        if env_value is not None and not blank_is_unset and ranks["env"][key] > flag_rank:
            options.update(dict.fromkeys(active))
            continue
        if env_value is not None:
            env[key] = None


def promote_user_options(layers, backend, sampler_flags):
    # Saved user_args is an array replacement. Only the highest source supplying that array wins.
    # Hoist conflicting options into that source so arg serialization cannot reorder their precedence.
    options = {flag for layer in layers for flag in layer.get("engine_options", {})}
    if backend == "strata-inkling":
        for equivalents in INKLING_EQUIVALENTS:
            if options.intersection(equivalents):
                options.update(equivalents)
    options = (options | set(sampler_flags)) - PROTECTED_WORKER_FLAGS
    for index in reversed(range(len(layers))):
        layer = layers[index]
        nested = layer.get("strata_settings", {})
        if "user_args" not in nested:
            continue
        args = normalize_strata_args(nested["user_args"], "user_args")
        promoted = {}
        for i, flag in enumerate(args):
            if flag not in options:
                continue
            end = next((j for j in range(i + 1, len(args)) if FLAG.fullmatch(args[j])), len(args))
            value = args[i + 1:end] or True
            promoted.setdefault(flag, []).append(value)
        if promoted:
            promoted = {key: values[-1] if key in sampler_flags or any(key in group for group in INKLING_EQUIVALENTS)
                        else values[0] if len(values) == 1 else values for key, values in promoted.items()}
            layers[index] = merge({"engine_options": promoted}, layer)
        return


def resolve(document, cli, environ, *, config_defaults=None, sources=None, run_config=None,
            worker_environment=None, adapter_environment=None, include_device_defaults=True):
    controls, config_layers, named = sources if sources is not None else configuration_sources(document, cli, environ)
    legacy_wins = controls["legacy_name_precedence"] == "legacy"
    config_layers = [config_defaults or {}, *config_layers]
    values = {key: scalar_setting(key, config_layers, controls, cli, named)
              for key in DEFAULTS if key not in MAP_SETTINGS}
    one_card = include_device_defaults and values["backend"] == "ink2_v1" and values["inkling_cards"] == 1
    internal = DEFAULTS
    if include_device_defaults and values["backend"] == "ink2_v1":
        internal = {**DEFAULTS, "env": {**MEGLA_LOOP_ENV, **(MEGLA_ONE_CARD_ENV if one_card else {})}}
    if one_card and controls["legacy_names"]:
        # The one-card wrapper uses its defaults for empty ambient values.
        environ = {key: value for key, value in environ.items() if key not in MEGLA_ONE_CARD_ENV or value != ""}
    cli = merge_legacy_options(cli, values["backend"], legacy_wins)
    is_strata = values["backend"] in ("strata", "strata-split", "strata-inkling")
    if is_strata and run_config and "sampling" in run_config:
        defaults = {"sampling": strata_sampling_defaults(run_config["sampling"])}
        config_layers[0] = merge(defaults, config_layers[0])
    env_values = {key: normalize_map(key, env_setting(key, named[key]), legacy_wins)
                  for key in MAP_SETTINGS - {"env"} if key in named}
    if values["backend"] == "ink2_v1" and "inkling_drafter" in named:
        env_values["inkling_drafter"] = env_setting("inkling_drafter", named["inkling_drafter"])
    if values["backend"] == "ink2_v1" and controls["legacy_names"] and "sampling" in env_values:
        env_values["sampling"] = normalize_sampling_aliases(env_values["sampling"], legacy_wins)
    members = environment_members(environ, controls, MAP_SETTINGS - {"env", "strata_settings"}, json_value)
    members = normalize_settings(members, legacy_wins)
    if values["backend"] == "strata-inkling":
        for aliases in INKLING_EQUIVALENTS:
            if members.get("engine_options", {}).keys() & set(aliases):
                for flag in aliases:
                    env_values.get("engine_options", {}).pop(flag, None)
    env_values = merge(env_values, members)
    bindings = NATIVE_ENV_FLAGS.get(values["backend"], {}) if isinstance(values["backend"], str) else {}
    # An ambient value for a declared worker setting competes in the environment
    # layer. The remaining process variables do not need source precedence.
    ambient = inherited_environment(environ, controls)
    declared_env = {option_key("env", name) for layer in (*config_layers, cli)
                    for name in mapping(layer.get("env", {}), "env")}
    declared_env.update(internal["env"])
    if one_card:
        declared_env.add("INK2_1C_STAGE_MB")
    declared_env.update(BACKEND_STARTUP_ENV.get(values["backend"], ()) if isinstance(values["backend"], str) else ())
    native_aliases = worker_launcher_aliases(values["backend"])
    inherited = {key: ambient[key] for key in (declared_env | bindings.keys()) & ambient.keys()
                 if key not in native_aliases and key not in LAUNCHER_ENV}
    # The original one-card wrapper turns requantization on only for INK2_LOSSY=1.
    layout_aliases = MEGLA_ONE_CARD_ENV_ALIASES if one_card and environ.get("INK2_LOSSY") == "1" else {}
    explicit_env = worker_environment_map(environ, controls, json_value(named["env"]) if "env" in named else {},
                                          legacy_aliases=layout_aliases)
    env_options = env_values.get("engine_options", {})
    for legacy, flags in bindings.items():
        if legacy not in inherited or legacy in explicit_env:
            continue
        for flag in flags:
            if flag not in env_options:
                continue
            canonical = setting_env(controls["environment_prefix"], "engine_options") + "__" + flag[2:].replace("-", "_").upper()
            collision(canonical, [legacy], legacy if legacy_wins else canonical)
            if legacy_wins:
                env_options.pop(flag)
    if inherited or explicit_env:
        env_values["env"] = {**inherited, **explicit_env}
    config_first = controls["environment_precedence"] == "config"
    lower = [internal, env_values] if config_first else [internal]
    higher = [cli] if config_first else [env_values, cli]
    layers = [*lower, *config_layers, *higher]
    layers = [normalize_settings(layer, legacy_wins) for layer in layers]
    if is_strata:
        layers = [strata_sampling_layer(layer) for layer in layers]
    native_layer = values["backend"] == "strata" and values["mode"] == "native"
    native_inkling = values["backend"] == "strata-inkling" and values["mode"] == "native"
    if is_strata:
        sampler_flags = STRATA_SAMPLING_FLAGS if native_layer else {"--temp"} if native_inkling else ()
        promote_user_options(layers, values["backend"], sampler_flags)
    named_layer_sampling = [mapping(layer.get("sampling", {}), "sampling") for layer in layers] if native_layer else []
    normalize_layer_sampling = any(named_layer_sampling)
    named_temperature = any("temperature" in layer for layer in named_layer_sampling)
    ranks = {"env": {}, "engine_options": {}}
    user_rank = None
    drafter_rank, mtp_rank = 0, -1
    adapter_entries = {}
    for position, layer in enumerate(layers):
        if values["backend"] == "strata-inkling":
            layer = strata_inkling_layer(layer, native_inkling, legacy_wins)
        elif normalize_layer_sampling:
            layer = strata_sampling_flags(layer, named_temperature, legacy_wins)
        values = merge(values, {key: value for key, value in layer.items() if key in MAP_SETTINGS})
        if "inkling_drafter" in layer:
            drafter_rank = position
        if "--mtp" in layer.get("engine_options", {}):
            mtp_rank = position
        if adapter_environment is not None and position != len(lower):
            adapter_entries.update(layer.get("env", {}))
        if bindings:
            for name in ranks:
                ranks[name].update(dict.fromkeys(layer.get(name, {}), position))
            if "user_args" in layer.get("strata_settings", {}):
                user_rank = position
    if values["backend"] == "ink2_v1" and values["inkling_drafter"] in ("dspark", "dflash2", "off") and mtp_rank >= 0:
        if drafter_rank == mtp_rank:
            raise ValueError("choose inkling_drafter or engine_options.mtp in the same configuration layer")
        if drafter_rank > mtp_rank:
            values["engine_options"].pop("--mtp")
        else:
            values["inkling_drafter"] = "auto"
    validate_settings(values)
    if bindings:
        apply_native_precedence(values, bindings, ranks, run_config or {}, saved_rank=len(lower), user_rank=user_rank)
    if worker_environment is not None:
        worker_environment.update(child_environment(values, controls, environ))
    if adapter_environment is not None:
        adapter_environment.update(child_environment({**values, "env": adapter_entries}, controls, environ))
    return values, controls


def worker_environment_map(environ, controls, whole, *, warn=True, legacy_aliases=None):
    legacy_wins = controls["legacy_name_precedence"] == "legacy"
    explicit = normalize_map("env", whole, legacy_wins, warn=warn)
    aliases = legacy_aliases or {}
    members = environment_members(environ, controls, {"env"}, json_value, warn=warn, legacy_aliases=aliases).get("env", {})
    if controls["legacy_names"]:
        for key in (explicit.keys() | aliases.keys()) - members.keys():
            canonical = setting_env(controls["environment_prefix"], "env") + "." + key.lower()
            names = (key, *aliases.get(key, ()))
            available = {name for name in names if name in environ}
            if key in explicit:
                available.add(canonical)
            selected = select_name(canonical, names, available, legacy_wins, warn=warn)
            if selected is not None and selected != canonical:
                explicit[key] = environ[selected]
    return {**explicit, **members}


def worker_launcher_aliases(backend):
    if not isinstance(backend, str):
        return set()
    result = {alias for aliases in LEGACY_SETTING_ENV.values() for alias in aliases.get(backend, ())}
    if backend == "ink2_v1":
        result.update(alias for names in MEGLA_ONE_CARD_ENV_ALIASES.values() for alias in names)
    return result


def child_environment(settings, controls, environ):
    env = inherited_environment(environ, controls)
    for alias in worker_launcher_aliases(settings["backend"]):
        env.pop(alias, None)
    for key, value in settings["env"].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = scalar_text(value)
    return env


def read_document(path):
    return mapping(json_value(Path(path).read_text(encoding="utf-8-sig")), str(path))


def configuration_arguments(parser):
    parser.add_argument("--config", "--cookbook", help=f"configuration JSON (or {setting_env(DEFAULT_ENVIRONMENT_PREFIX, 'config')})")
    parser.add_argument("--environment-prefix", help="environment namespace for launcher settings")
    parser.add_argument("--legacy-names", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--legacy-name-precedence", choices=("canonical", "legacy"))


def legacy_options(args):
    result = {}
    pending = None
    for arg in args:
        flag, separator, operand = arg.partition("=")
        if FLAG.fullmatch(flag):
            group = "server_options" if flag in LEGACY_SERVER_FLAGS else "engine_options"
            options = result.setdefault(group, {})
            pending = options.pop(flag, [])
            options[flag] = pending
            pending.append([operand] if separator else [])
        elif pending is None or arg.startswith("--"):
            raise ValueError(f"unrecognized argument {arg!r}")
        else:
            pending[-1].append(arg)
    return {group: {flag: (values[0] or True) if len(values) == 1 else values for flag, values in flags.items()}
            for group, flags in result.items()}


def merge_legacy_options(cli, backend, legacy_wins):
    if "_legacy_options" not in cli:
        return cli
    cli = cli.copy()
    for group, args in cli.pop("_legacy_options").items():
        modern = normalize_map(group, cli.get(group, {}), legacy_wins)
        canonical_flags = set(modern)
        matches = ()
        if backend == "strata-inkling" and group == "engine_options":
            matches = INKLING_EQUIVALENTS
        preferred = args.copy()
        for equivalents in matches:
            supplied = [flag for flag in args if flag in equivalents]
            if not supplied:
                continue
            for flag in supplied[:-1]:
                preferred.pop(flag)
            selected = supplied[-1]
            value = preferred[selected]
            if isinstance(value, list) and value and isinstance(value[0], list):
                preferred[selected] = value[-1] or True
        for flag, value in preferred.items():
            equivalents = next((names for names in matches if flag in names), (flag,))
            overlap = [other for other in equivalents if other in canonical_flags]
            if overlap:
                canonical = f"{setting_flag(group)} {overlap[0].lstrip('-').replace('-', '_')}"
                collision(canonical, [flag], flag if legacy_wins else canonical)
                if not legacy_wins:
                    continue
                for other in overlap:
                    modern.pop(other, None)
            modern[flag] = value
        cli[group] = modern
    return cli


def cli_map(key, raw, legacy_names):
    try:
        return mapping(json_value(raw), key)
    except ValueError:
        if key != "sampling" or not legacy_names:
            raise
    fields = raw.split()
    if len(fields) != len(SAMPLING_ORDER):
        raise ValueError("--sampling requires a JSON object or the legacy nine sampling operands in one argument")
    return {name: (int if name in SAMPLING_INTEGER_KEYS else float)(field)
            for name, field in zip(SAMPLING_ORDER, fields) if field != "-"}


def arguments(argv, environ=None):
    environ = os.environ if environ is None else environ
    bootstrap = argparse.ArgumentParser(prog="scream-p100", add_help=False, allow_abbrev=False)
    configuration_arguments(bootstrap)
    bootstrap.add_argument("-h", "--help", action="store_true")
    bootstrap.add_argument("--help-settings", nargs="?", const="", metavar="NAME")
    bootstrap.add_argument("--import-profile", "--import-recipe", metavar="FILE")
    discovery, _ = bootstrap.parse_known_args(argv)
    if discovery.help or discovery.help_settings is not None:
        from settings_help import load_reference, reference_text, short_help

        reference = load_reference()
        prefix = discovery.environment_prefix or environ.get(setting_env(DEFAULT_ENVIRONMENT_PREFIX, "environment_prefix"), "")
        prefix = prefix if PREFIX.fullmatch(prefix) else DEFAULT_ENVIRONMENT_PREFIX
        print(short_help(reference) if discovery.help else reference_text(reference, discovery.help_settings, prefix=prefix))
        bootstrap.exit()
    bootstrap_cli = {name: value for name, value in vars(discovery).items() if name in NAMING_DEFAULTS and value is not None}
    initial = naming_controls({}, bootstrap_cli, environ, json_value)
    config_env = setting_env(initial["environment_prefix"], "config")
    default_config = setting_env(DEFAULT_ENVIRONMENT_PREFIX, "config")
    if config_env not in environ:
        config_env = default_config
    legacy_config = (setting_env(LEGACY_LAUNCHER_PREFIX, "config"),) if initial["legacy_names"] else ()
    path = discovery.config
    if not path:
        name = select_name(config_env, legacy_config, environ, initial["legacy_name_precedence"] == "legacy")
        path = environ[name] if name else None
    try:
        document = read_document(path) if path else {}
    except FileNotFoundError:
        if discovery.import_profile is None:
            raise
        document = {}
    naming = naming_controls(document, bootstrap_cli, environ, json_value)
    legacy_wins = naming["legacy_name_precedence"] == "legacy"

    ap = argparse.ArgumentParser(prog="scream-p100", description="Run the unified Scream P100 engine", add_help=False,
                                 allow_abbrev=False, parents=[bootstrap])
    ap.add_argument("--profile", "--recipe", help="profile name, defaults to the default profile")
    ap.add_argument("--ignore-default-profile", "--ignore-default-recipe", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--environment-precedence", choices=("config", "environment"))
    ap.add_argument("--export-profile", "--export-recipe", metavar="FILE")
    ap.add_argument("--create-recipe", metavar="FILE", help="write a recipe from resolved settings without launching")
    ap.add_argument("--parent-profile", "--parent-recipe", metavar="NAME")
    for key in sorted(DEFAULTS):
        ap.add_argument(setting_flag(key), metavar="JSON" if key in MAP_SETTINGS else None)
    if naming["legacy_names"]:
        for flag in LEGACY_SETTING_FLAGS:
            ap.add_argument(flag, dest=flag, help=argparse.SUPPRESS)
    ap.add_argument("--set", action="append", metavar="KEY=JSON", default=[],
                    help="override a setting; use map.FLAG=JSON to override a single map entry")
    ap.add_argument("--print-settings", action="store_true", help="print resolved settings without launching")
    if naming["legacy_names"]:
        parsed, remaining = ap.parse_known_args(argv)
    else:
        parsed, remaining = ap.parse_args(argv), []
    inputs = vars(parsed)
    cli = {key: cli_map(key, inputs[key], naming["legacy_names"]) for key in MAP_SETTINGS if inputs[key] is not None}
    for assignment in parsed.set:
        setting, sep, raw = assignment.partition("=")
        key, dot, member = setting.partition(".")
        try:
            if not sep or key not in DEFAULTS or (dot and (key not in MAP_SETTINGS or not member)):
                raise ValueError(f"invalid --set setting {setting!r}")
            value = json_value(raw)
            cli = merge(cli, {key: {member: value} if dot else value})
        except ValueError as error:
            ap.error(str(error))
    for key in DEFAULTS.keys() - MAP_SETTINGS | CONTROL_DEFAULTS.keys() | NAMING_DEFAULTS.keys():
        available = {setting_flag(key): inputs[key]} if inputs[key] is not None else {}
        aliases = [alias for alias, target in LEGACY_SETTING_FLAGS.items() if target == key and inputs.get(alias) is not None]
        available.update({alias: inputs[alias] for alias in aliases})
        if key in cli and aliases:
            available.setdefault(setting_flag(key), cli[key])
        picked = select_name(setting_flag(key), aliases, available, legacy_wins)
        if picked is not None:
            if picked == setting_flag(key) and inputs[key] is None:
                continue
            value = available[picked]
            try:
                cli[key] = int(value) if key in INTEGER_SETTINGS else value
            except ValueError:
                ap.error(f"{picked} requires an integer")
    if remaining:
        cli["_legacy_options"] = legacy_options(remaining)
    if path:
        cli["_config_path"] = str(Path(path).absolute())
    if sum((parsed.print_settings, parsed.export_profile is not None, parsed.import_profile is not None,
            parsed.create_recipe is not None)) > 1:
        ap.error("choose one of --print-settings, --create-recipe, --export-profile and --import-profile")
    if parsed.parent_profile is not None and parsed.import_profile is None:
        ap.error("--parent-profile requires --import-profile")
    if parsed.export_profile is not None:
        cli["_export_profile"] = parsed.export_profile
    if parsed.create_recipe is not None:
        cli["_create_recipe"] = parsed.create_recipe
    if parsed.import_profile is not None:
        if not path:
            ap.error("--import-profile requires a destination configuration file")
        cli["_import_profile"] = parsed.import_profile
        cli["_parent_profile"] = parsed.parent_profile
    if (parsed.export_profile is not None or parsed.import_profile is not None) and (
            cli.keys() & DEFAULTS.keys() or "_legacy_options" in cli):
        ap.error("profile import and export operate on configuration files, without launch setting overrides")
    return ap, document, cli, parsed.print_settings
