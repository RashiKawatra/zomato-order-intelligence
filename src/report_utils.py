"""Tiny helpers so scripts can write their own Markdown reports (no tabulate needed)."""
import numpy as np


def md_table(df, floatfmt="{:.4f}", index=False):
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_section(path, name, text, title="# Part D - Support assistant"):
    """Replace (or append) one named section of a Markdown report so several scripts can share one report."""
    import os
    import re
    start, end = f"<!-- SECTION:{name} -->", f"<!-- /SECTION:{name} -->"
    block = f"{start}\n{text.strip()}\n{end}"
    content = open(path, encoding="utf-8").read() if os.path.exists(path) else title + "\n"
    if start in content:
        content = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda m: block, content, flags=re.S)
    else:
        content = content.rstrip() + "\n\n" + block + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
