"""Turn a dataclass config into command-line flags.

Every field of a config becomes `--field`, and nested configs become
`--data.field`. Types come from the default value, so there is nothing to keep
in sync with `printpipe.config`.
"""

from __future__ import annotations

import argparse
import dataclasses
from typing import Any, TypeVar

T = TypeVar("T")


def _parse(text: str, default: Any) -> Any:
    if isinstance(default, bool):
        return text.lower() in {"1", "true", "yes", "on"}
    if isinstance(default, tuple):
        kind = type(default[0])
        return tuple(kind(piece.strip()) for piece in text.split(","))
    if isinstance(default, (int, float)):
        return type(default)(text)
    return text


def _fields(config: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten a (possibly nested) config into [(dotted name, default value)]."""
    found = []
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        if dataclasses.is_dataclass(value):
            found += _fields(value, f"{prefix}{field.name}.")
        else:
            found.append((f"{prefix}{field.name}", value))
    return found


def _assign(config: Any, dotted: str, value: Any) -> None:
    *path, name = dotted.split(".")
    for part in path:
        config = getattr(config, part)
    setattr(config, name, value)


def from_command_line(config: T, description: str) -> T:
    """Override config fields from `--flag value` arguments."""
    defaults = dict(_fields(config))
    parser = argparse.ArgumentParser(description=description)
    for name, default in defaults.items():
        parser.add_argument(f"--{name}", default=None, help=f"(default: {default})")

    for name, text in vars(parser.parse_args()).items():
        if text is not None:
            _assign(config, name, _parse(text, defaults[name]))
    return config
