"""Helpers for clean terminal output (no extra libraries needed)."""
import os
import re
import sys

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
WIDTH = 86
_ANSI = re.compile(r"\033\[[0-9;]*m")


def set_color(enabled: bool):
    global USE_COLOR
    USE_COLOR = enabled


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)


def bold(t): return c(t, "1")
def dim(t): return c(t, "2")
def green(t): return c(t, "32")
def red(t): return c(t, "31")
def yellow(t): return c(t, "33")
def cyan(t): return c(t, "36")


def visible_len(s) -> int:
    return len(_ANSI.sub("", str(s)))


def header(title: str):
    print()
    print(cyan("=" * WIDTH))
    print(bold(f" {title}"))
    print(cyan("=" * WIDTH))


def section(step: int, title: str):
    print()
    print(bold(cyan(f"[{step}] ") + title))
    print(dim("-" * WIDTH))


def info(label: str, value, label_width: int = 26):
    print(f"  {label:<{label_width}} {value}")


def table(rows, columns, left=("Model", "Chain", "Feature")):
    """Here it print a list of dicts as an aligned table. Also remember that the values may already contain colour codes."""
    cells = [[str(r.get(col, "")) for col in columns] for r in rows]
    widths = [max(visible_len(col), *(visible_len(row[i]) for row in cells)) for i, col in enumerate(columns)]

    def fmt(values, is_header=False):
        out = []
        for i, v in enumerate(values):
            pad = " " * (widths[i] - visible_len(v))
            out.append(v + pad if columns[i] in left else pad + v)
        line = "  " + "  ".join(out)
        return bold(line) if is_header else line

    print(fmt(columns, True))
    print(dim("  " + "  ".join("-" * w for w in widths)))
    for row in cells:
        print(fmt(row))


def bar(value, max_value, width=26):
    n = 0 if max_value <= 0 else int(round(width * min(value, max_value) / max_value))
    return cyan("█" * n) + dim("·" * (width - n))


def money(x):
    x = float(x)
    if abs(x) >= 1e9:
        return f"${x / 1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    return f"${x:,.0f}"


def signed_pct(x, decimals=1):
    s = f"{x:+.{decimals}f}%"
    return green(s) if x > 0 else red(s) if x < 0 else s
