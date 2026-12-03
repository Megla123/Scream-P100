"""Deferred settings for one configured HTTP service."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import fcntl
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from threading import Lock
from types import MappingProxyType
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


STARTUP_FIELDS = frozenset({
    "sampling.temperature", "sampling.top_p", "sampling.top_k", "sampling.min_p",
    "reasoning_budget_tokens", "fit_max_tokens", "anthropic_thinking", "effort_position",
    "aliases", "idle_unload_s", "mtp", "lazy_load", "engine_silence_s", "api_monitor",
    "open_browser", "vram_reserve_mib",
})
FLOAT32_MAX = float.fromhex("0x1.fffffep127")
INT32_MAX = 2**31 - 1
STARTUP_LIMITS = {
    "sampling.temperature": FLOAT32_MAX,
    "idle_unload_s": sys.float_info.max,
    "engine_silence_s": sys.float_info.max,
    "vram_reserve_mib": INT32_MAX,
    "reasoning_budget_tokens": INT32_MAX,
}


def state_path(environ, identity):
    root = Path(environ.get("XDG_STATE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".local/state"
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return root / "scream-p100" / "instances" / f"{digest}.json"


def read_state(path):
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1, "next_start": {}, "shared": None}
    if (not isinstance(state, dict) or set(state) != {"version", "next_start", "shared"}
            or type(state["version"]) is not int or state["version"] != 1
            or not isinstance(state["next_start"], dict)
            or (state["shared"] is not None and not isinstance(state["shared"], dict))
            or state["next_start"].keys() - STARTUP_FIELDS):
        raise ValueError(f"invalid deferred settings file {path}")
    return state


def startup_layer(changes):
    settings = {}
    for key, value in changes.items():
        if key.startswith("sampling."):
            settings.setdefault("sampling", {})[key.partition(".")[2]] = value
        elif key == "vram_reserve_mib":
            settings.setdefault("engine_options", {})["--vram-reserve-mib"] = value
        else:
            settings.setdefault("strata_settings", {})[key] = value
    return settings


def clear_deferred_fields(config, changes):
    # The adapter's API removes these fields on null. Keep that tombstone through
    # source resolution, then omit the key if a higher-priority source left it cleared.
    for key, value in changes.items():
        if value is None and config.get(key) is None and "." not in key and key != "vram_reserve_mib":
            config.pop(key, None)


def configured_reserves(value):
    if not isinstance(value, dict) or value.keys() - {"default", "devices"}:
        raise ValueError("strata_settings.vram_reserves must be an object with default and optional devices")
    devices = value.get("devices", {})
    if not isinstance(devices, dict):
        raise ValueError("strata_settings.vram_reserves.devices must be an object keyed by CUDA device index")
    limits = {}
    for key, amount in devices.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or len(key) > 10:
            raise ValueError("vram_reserves device indexes must be nonnegative integers")
        device = int(key)
        if device > INT32_MAX or str(device) != key:
            raise ValueError("vram_reserves device indexes must be canonical nonnegative integers")
        if type(amount) is not int or not 0 <= amount <= INT32_MAX:
            raise ValueError("vram_reserves device amounts must be nonnegative MiB")
        limits[device] = amount
    default = value.get("default")
    if default is not None and (type(default) is not int or not 0 <= default <= INT32_MAX):
        raise ValueError("vram_reserves.default must be nonnegative MiB or null")
    return (default, "default" in value), limits


CREDENTIAL_NAMES = re.compile(
    r"(?:^|_)(?:api_keys?|api_token|access_key|access_token|auth_token|auth_key|security_token|bearer(?:_token)?|"
    r"credential[s]?|password|passwd|private_key|secret(?:_key)?|telemetry(?:_read)?_key|owner_attest_key|authorization)(?:_|$)"
)
CREDENTIAL_ASSIGNMENT = re.compile(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)(?==)")
CREDENTIAL_OPTION = re.compile(r"(?:^|\s)(--[a-zA-Z0-9-]+)(?=[=\s]|$)")
CREDENTIAL_HEADER = re.compile(r"\b(?:authorization|proxy-authorization|cookie|set-cookie|x-api-key|x-auth-token|x-session-token)\s*:", re.IGNORECASE)
CURL_CREDENTIAL_OPTIONS = frozenset({
    "--cert", "--cookie", "--header", "--oauth2-bearer", "--proxy-cert", "--proxy-header", "--proxy-user", "--user",
})
CURL_CREDENTIAL_SHORT = frozenset("EuUbH")
CURL_SHORT_WITH_VALUE = frozenset("K C c d D F P h m o x Q r e X Y y t z T A w".split())
URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>\"']+")


def credential_name(name, environment=False):
    normalized = name.lstrip("-").replace("-", "_").lower()
    if normalized.startswith("no_"):
        return False
    return (normalized in {"key", "token", "hf_token", "hf_home_token"}
            or (environment and normalized.endswith("_token"))
            or CREDENTIAL_NAMES.search(normalized) is not None)


def clean_url(match):
    original = match.group()
    try:
        url = urlsplit(original)
    except ValueError:
        return "<redacted>"
    query = parse_qsl(url.query, keep_blank_values=True)
    safe_query = [(key, value) for key, value in query if not credential_name(key)
                  and key.lower() not in {"signature", "sig", "x-amz-signature"}]
    if "@" not in url.netloc and len(safe_query) == len(query):
        return original
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, urlencode(safe_query), url.fragment))


def curl_credentials(command):
    if "curl" not in command:
        return False
    command = command.replace(chr(92) + "\n", "")
    try:
        words = shlex.shlex(command, posix=True, punctuation_chars=";&|()<>")
        words.whitespace_split = True
        curl = False
        for word in words:
            if curl:
                # shlex strips quoting. A separator-shaped token may be curl data.
                if word.partition("=")[0] in CURL_CREDENTIAL_OPTIONS:
                    return True
                if word.startswith("-") and not word.startswith("--"):
                    for flag in word[1:]:
                        if flag in CURL_CREDENTIAL_SHORT:
                            return True
                        if flag in CURL_SHORT_WITH_VALUE:
                            break
            elif word.rsplit("/", 1)[-1] == "curl":
                curl = True
    except ValueError:
        # An incomplete shell command cannot be safely inspected.
        return True
    return False


def recipe_metadata(value, *, environment=False):
    if isinstance(value, dict):
        return {key: recipe_metadata(item, environment=key.casefold() == "env") for key, item in value.items()
                if not credential_name(key, environment=environment)
                and not (key.casefold() == "headers" and isinstance(item, dict))}
    if isinstance(value, list):
        result = []
        pending = False
        for item in value:
            if pending:
                pending = False
                if not isinstance(item, str) or not item.startswith("--"):
                    continue
            if isinstance(item, str) and item.startswith("--") and credential_name(item.split("=", 1)[0].split(" ", 1)[0]):
                pending = " " not in item and "=" not in item
                continue
            result.append(recipe_metadata(item))
        return result
    if isinstance(value, str):
        if (CREDENTIAL_HEADER.search(value) or curl_credentials(value)
                or any(credential_name(match.group(1), environment=True) for match in CREDENTIAL_ASSIGNMENT.finditer(value))
                or any(credential_name(match.group(1)) for match in CREDENTIAL_OPTION.finditer(value))):
            return "<redacted>"
        return URL.sub(clean_url, value)
    return value


def applied_worker_settings(settings, worker):
    """Project a successful Strata launch onto the existing importable settings."""
    config, args = worker
    backend = config["scream_backend"]
    environment = dict(settings.get("env", {})) if settings["backend"] == backend else {}
    environment.update(config.get("env") or {})
    omitted = {"args", "args_written", "env", "exe", "host", "port", "split_fallback",
               "scream_backend", "scream_runtime_settings"}
    strata = {key: value for key, value in config.items() if key not in omitted}
    strata["user_args"] = list(args)
    flags = {flag: value for flag, value in zip(args, args[1:])
             if flag in {"--draft", "--spec", "--native", "--max-context"} and not value.startswith("--")}
    if backend == "strata" and ("drafting" in strata or "--mtp" in args or "--draft" in flags):
        if flags.get("--draft") == "dflash2":
            strata["drafting"] = "dflash2"
        elif flags.get("--spec") == "0" or "--mtp" not in args:
            strata["drafting"] = "off"
        else:
            strata["drafting"] = "mtp"
    settings.update(backend=backend, strata_config=None, engine_options={}, env=environment, strata_settings=strata)
    if "--native" in flags:
        settings["model"] = str(Path(config["cwd"]) / flags["--native"])
    if "--max-context" in flags:
        settings["context"] = int(flags["--max-context"])
    return recipe_metadata(settings)


class RuntimeSettings:
    def __init__(self, config, plan, validate_shared):
        self._lock = Lock()
        self._file = Path(plan["path"]) if plan["path"] else None
        self._startup = deepcopy(config)
        self._proposed = self._startup
        self.startup_fields = STARTUP_FIELDS
        if config.get("scream_backend") == "strata-split":
            self.startup_fields = STARTUP_FIELDS - {"vram_reserve_mib"}
        saved = plan["state"]["shared"]
        self._shared = MappingProxyType(validate_shared(config.get("shared_defaults", {}) if saved is None else saved))
        self._recipe = deepcopy(plan.get("active_recipe"))
        self._pending = None
        self._revision = self._applied_revision = 0
        self._request = ContextVar("scream_request_settings", default=None)
        self._reserve, self._device_reserves = configured_reserves(config.get("vram_reserves", {}))
        self._applied_reserves = {}

    def _persist(self, *, changes=None, shared=None):
        if self._file is None:
            return []
        self._file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._file.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = read_state(self._file)
            recorded = []
            if changes is not None:
                saved = state["next_start"]
                recorded = [key for key, value in changes.items() if key not in saved or saved[key] != value]
                if not recorded and shared is None:
                    return recorded
                state["next_start"].update(changes)
            if shared is not None:
                state["shared"] = dict(shared)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._file.parent, delete=False) as file:
                    temporary = Path(file.name)
                    json.dump(state, file, allow_nan=False)
                    file.flush()
                    os.fsync(file.fileno())
                temporary.replace(self._file)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            return recorded

    @contextmanager
    def request(self):
        # Preparing a request may fail or be cancelled, so capturing a snapshot does not publish it.
        with self._lock:
            snapshot = self._shared if self._pending is None else self._pending
            revision = self._applied_revision if self._pending is None else self._revision
        token = self._request.set((snapshot, revision))
        try:
            yield
        finally:
            self._request.reset(token)

    def complete(self):
        request = self._request.get()
        if request is None:
            return
        snapshot, revision = request
        with self._lock:
            if revision > self._applied_revision:
                self._shared = snapshot
                self._applied_revision = revision
            if self._pending is snapshot:
                self._pending = None

    def shared(self):
        snapshot = self._request.get()
        return self._shared if snapshot is None else snapshot[0]

    def shared_status(self):
        with self._lock:
            settings = self._shared if self._pending is None else self._pending
            return {"shared": bool(settings), "defaults": dict(settings), "pending": self._pending is not None}

    def active_recipe(self, worker=None):
        with self._lock:
            if self._recipe is None:
                return None
            recipe = deepcopy(self._recipe)
            if worker is not None:
                recipe["settings"] = applied_worker_settings(recipe["settings"], worker)
            strata = recipe["settings"].setdefault("strata_settings", {})
            strata["shared_defaults"] = dict(self._shared)
            strata.pop("vram_reserves", None)
            if self._applied_reserves:
                reserves = {"default": self._applied_reserves[None]} if None in self._applied_reserves else {}
                devices = {str(device): value for device, value in self._applied_reserves.items() if device is not None}
                if devices:
                    reserves["devices"] = devices
                strata["vram_reserves"] = reserves
            return recipe

    def queue_shared(self, settings):
        with self._lock:
            self._persist(shared=settings)
            self._pending = MappingProxyType(settings.copy())
            self._revision += 1
        return settings

    def config(self, *, proposed=False):
        with self._lock:
            return deepcopy(self._proposed if proposed else self._startup)

    def queue_startup(self, changes, apply, value_of):
        with self._lock:
            if isinstance(changes, dict):
                if unknown := changes.keys() - self.startup_fields:
                    raise ValueError(f"unsupported startup settings: {', '.join(sorted(unknown))}")
                for key, value in changes.items():
                    if ((type(value) is float and not isfinite(value))
                            or (key in STARTUP_LIMITS and type(value) in (int, float) and value > STARTUP_LIMITS[key])):
                        raise ValueError(f"{key} must be finite and representable by its backend")
            proposed, changed = apply(self._proposed, changes)
            edits = {key: value_of(proposed, key) for key in changes}
            recorded = self._persist(changes=edits)
            self._proposed = proposed
            return deepcopy(proposed), [key for key in changes if key in changed or key in recorded]

    def reserve(self):
        with self._lock:
            return self._reserve

    def reserve_devices(self):
        with self._lock:
            return self._device_reserves.copy()

    def record_reserve(self, value, device=None, *, applied=True):
        # The adapter holds its FIFO/control gate when queuing a reserve or applying it.
        with self._lock:
            if device is None:
                self._reserve = (value, True)
                self._device_reserves.clear()
            else:
                self._device_reserves[device] = value
            if applied:
                if device is None:
                    self._applied_reserves.clear()
                self._applied_reserves[device] = value

    def reset_applied_reserves(self):
        with self._lock:
            self._applied_reserves.clear()

    def mark_reserve_applied(self, value, device):
        with self._lock:
            self._applied_reserves[device] = value
