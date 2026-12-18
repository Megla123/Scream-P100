"""Apply documented backend and mode restrictions before a configured launch."""
import json
import math
from pathlib import Path
import re
import sys


def load_rules():
    return json.loads(Path(__file__).with_name("backend_settings.json").read_text(encoding="utf-8"))


def setting_rule(rules, name, backend):
    rule = rules["settings"].get(name)
    if rule is None:
        rule = next((rule for prefix, rule in rules["prefixes"].items() if name.startswith(prefix)), {})
    return {**rule, **rule.get("rules", {}).get(backend, {})}


def unused(rule, backend, mode):
    return bool(rule.get("unused") or ("backends" in rule and backend not in rule["backends"]) or
                ("mode" in rule and mode != rule["mode"]))


def validate_value(name, value, rule, target):
    if rule.get("string") and (not isinstance(value, str) or not value.strip() or "\0" in value):
        raise ValueError(f"{target}: {name} must be nonempty text")
    if "integer" in rule:
        low, high = rule["integer"]
        if not ((type(value) is int or isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value))
                and low <= int(value) <= high):
            raise ValueError(f"{target}: {name} must be an integer from {low} to {high}")
    if {"fraction", "minimum", "rope_scale"} & rule.keys():
        try:
            number = float(value) if type(value) in (str, int, float) else math.nan
        except (OverflowError, ValueError):
            number = math.nan
        if "fraction" in rule:
            valid, expected = 0 < number < 1, "a number greater than 0 and less than 1"
        elif "minimum" in rule:
            limit = rule["minimum"]
            valid, expected = number >= limit, f"a number of at least {limit}"
        else:
            valid, expected = number == 0 or number >= 1, "zero or a number of at least 1"
        if not valid or not math.isfinite(number):
            raise ValueError(f"{target}: {name} must be {expected}")
    if "choices" in rule and value not in rule["choices"]:
        raise ValueError(f"{target}: {name} must be one of {', '.join(rule['choices'])}")


def prepare_launch(settings, defaults, occurrences):
    """Return effective settings and native environment keys omitted for this backend."""
    backend, mode = settings["backend"], settings["mode"]
    target = f"{backend} ({mode})"
    rules = load_rules()
    effective = settings.copy()
    ignored_environment = set()

    def keep(name, value, *, flag=False):
        rule = setting_rule(rules, name, backend)
        if flag and backend in rules["strict_worker_options"]:
            supported = rules["strict_worker_options"][backend]
            if name.removeprefix("engine_options.") not in supported:
                rule = {**rule, "unused": True}
        if unused(rule, backend, mode):
            print(f"scream-p100: warning: {target} does not use {name}; ignoring it", file=sys.stderr)
            return False
        if flag:
            if rule.get("boolean") and type(value) is not bool:
                raise ValueError(f"{target}: {name} must be true or false")
            for operands in occurrences(value):
                if {"integer", "choices", "fraction", "minimum", "rope_scale", "string"} & rule.keys():
                    validate_value(name, operands[0] if len(operands) == 1 else None, rule, target)
        else:
            validate_value(name, value, rule, target)
        return True

    for key, value in settings.items():
        if key in ("env", "engine_options", "server_options", "sampling", "strata_settings"):
            filtered = {}
            for member, item in value.items():
                suffix = member.removeprefix("--").lower().replace("-", "_")
                if item is None or (key.endswith("_options") and item is False):
                    filtered[member] = item
                elif keep(f"{key}.{suffix}", item, flag=key == "engine_options"):
                    filtered[member] = item
                elif key == "env":
                    ignored_environment.add(member)
            effective[key] = filtered
        elif value is not None and value != defaults.get(key) and not keep(key, value):
            effective[key] = defaults.get(key)
    return effective, ignored_environment
