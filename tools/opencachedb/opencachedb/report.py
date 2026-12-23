"""Render query results as JSON or Markdown."""

from __future__ import annotations

import datetime as dt
import decimal
import json
import math
import unicodedata
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Section:
    name: str
    description: str
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool = False
    missing_source: str | None = None


def _json_value(v: Any) -> Any:
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None  # NaN/Infinity are not valid JSON
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).hex()
    if isinstance(v, (list, tuple)):
        return [_json_value(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def to_json(meta: dict[str, Any], sections: list[Section]) -> str:
    doc = {
        **meta,
        "views": {
            s.name: {
                "columns": s.columns,
                "truncated": s.truncated,
                "missing_source": s.missing_source,
                "rows": [dict(zip(s.columns, map(_json_value, r))) for r in s.rows],
            }
            for s in sections
        },
    }
    return json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _cell(v: Any) -> str:
    v = _json_value(v)
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return ", ".join(map(_cell, v)) or "–"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    # Keys come from users: they must not break the table or smuggle in markup.
    text = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in str(v))
    for ch in "\\`|<>[]*_":
        text = text.replace(ch, "\\" + ch)
    return text


def to_markdown(meta: dict[str, Any], sections: list[Section]) -> str:
    out = ["# openCacheDB report", ""]
    out += [f"- {k}: {_cell(v)}" for k, v in meta.items()]
    for s in sections:
        out += ["", f"## {s.name}", ""]
        if s.description:
            out += [s.description, ""]
        if s.missing_source:
            out += [f"**No data source:** `{s.missing_source}.parquet` is not part of this snapshot.", ""]
        if not s.rows:
            out.append("No rows.")
            continue
        out.append("| " + " | ".join(s.columns) + " |")
        out.append("|" + "---|" * len(s.columns))
        out += ["| " + " | ".join(map(_cell, r)) + " |" for r in s.rows]
        if s.truncated:
            out += ["", f"Only the first {len(s.rows)} rows are shown. Raise `--limit` for more."]
    return "\n".join(out) + "\n"
