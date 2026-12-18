#!/usr/bin/env python3
"""Render the portable configuration reference from the launcher's rule catalog."""
import json
from pathlib import Path

from backend_settings import load_rules
from settings_help import details, load_reference

SOURCE = Path(__file__).resolve().parent
TARGET = SOURCE.parent / "docs" / "unified-configuration-options.html"


def main():
    entries = load_reference()
    rules = load_rules()
    for name in rules["settings"].keys() - entries.keys():
        entries[name] = {"kind": "setting", "summary": "Backend-specific worker input.", "values": "See the engine and mode limits above."}
    rows = [{"name": name, "summary": entry["summary"], "details": details(name, entry)}
            for name, entry in sorted(entries.items()) if "<" not in name]
    data = json.dumps({"rules": rules, "rows": rows}, ensure_ascii=False).replace("<", "\\u003c")
    page = (SOURCE / "configuration_options.html.in").read_text(encoding="utf-8")
    TARGET.write_text(page.replace("<!-- DATA -->", data), encoding="utf-8")


if __name__ == "__main__":
    main()
