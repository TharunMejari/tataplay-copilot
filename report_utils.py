"""Shared reporting helpers: print every reported figure as `got: X | ref: Y` and collect markdown for reports/<script>.md."""
import math
import os

import pandas as pd


def _fmt(v):
    """Format a value for display: floats to 4 significant decimals, everything else via str()."""
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if not math.isnan(v) else "nan"
    return str(v)


class Report:
    """Collects markdown sections and reference checks for one script, then writes reports/<name>.md."""

    def __init__(self, name, title):
        """Start a report called `name` (the script name, used as the file name) with a top-level `title`."""
        self.name, self.parts, self.mismatches = name, [f"# {title}\n"], []
        self._checks = None

    def h(self, text, level=2):
        """Add a heading and close any open check table."""
        self._close_checks()
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text):
        """Add a paragraph of plain text."""
        self._close_checks()
        self.parts.append(f"\n{text}\n")

    def table(self, df, index=False):
        """Add a DataFrame as a markdown table."""
        self._close_checks()
        self.parts.append("\n" + _to_md(df, index) + "\n")      # own writer: DataFrame.to_markdown needs tabulate (not allowed)

    def check(self, label, got, ref, tol=None):
        """Print `label  got: X | ref: Y`, record a mismatch if outside `tol` (exact when tol is None), add a table row."""
        if tol is None:
            ok = got == ref
        else:
            ok = abs(float(got) - float(ref)) <= tol + 1e-9      # epsilon absorbs float drift (e.g. 0.4 - 0.3)
        line = f"{label}  got: {_fmt(got)} | ref: {_fmt(ref)}" + ("" if ok else "   <-- MISMATCH")
        print(line)
        if not ok:
            self.mismatches.append(line)
        if self._checks is None:
            self._checks = []
        self._checks.append((label, _fmt(got), _fmt(ref) + (f" (±{tol})" if tol is not None else ""), "yes" if ok else "**NO**"))

    def _close_checks(self):
        """Flush pending check rows into a markdown table."""
        if self._checks:
            df = pd.DataFrame(self._checks, columns=["figure", "got", "reference", "match"])
            self.parts.append("\n" + _to_md(df, False) + "\n")
        self._checks = None

    def write(self):
        """Write reports/<name>.md and print a summary of mismatches."""
        self._close_checks()
        os.makedirs("reports", exist_ok=True)
        path = os.path.join("reports", f"{self.name}.md")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(self.parts))
        print(f"\nwrote {path}")
        print(f"mismatches: {len(self.mismatches)}")
        for m in self.mismatches:
            print("  " + m)


def _to_md(df, index):
    """Render a DataFrame as a GitHub markdown table without extra dependencies."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    rows = [[_fmt(v) for v in r] for r in df.itertuples(index=False, name=None)]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)
