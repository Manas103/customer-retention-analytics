"""A report is plain text lines (what a person reads) plus a JSON dict (what code and tests read).
Both land in the output folder; numbers quoted anywhere else are copied from these files."""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

from .paths import out_dir


class Report:
    def __init__(self, name: str):
        self.name = name
        self.lines: list[str] = []
        self.data: dict = {}

    def line(self, s: str = "") -> None:
        print(s, flush=True)
        self.lines.append(s)

    def section(self, title: str) -> None:
        self.line("")
        self.line(f"== {title}")

    def table(self, df, floatfmt: str = "{:.4f}") -> None:
        txt = df.to_string(index=False, float_format=lambda v: floatfmt.format(v))
        for s in txt.splitlines():
            self.line(s)

    def save(self, out: Path | None = None) -> Path:
        out = out or out_dir()
        p = out / f"{self.name}_output.txt"
        p.write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")
        (out / f"{self.name}_results.json").write_text(json.dumps(self.data, indent=2, default=_jsonable) + "\n",
                                                       encoding="utf-8", newline="\n")
        return p


def _jsonable(v):
    if hasattr(v, "item"):
        return v.item()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return str(v)


def env_line() -> str:
    return f"python {sys.version.split()[0]} on {platform.system()} {platform.release()}"
