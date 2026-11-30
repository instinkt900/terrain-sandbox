#!/usr/bin/env python3
"""Pass-2 survey of the tutorial: long prose lines, and changed files a chapter never mentions.

usage: review.py TUTORIAL_DIR
"""
import re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
tdir = Path(sys.argv[1])

def changed_files(a, b):
    out = subprocess.run(["git", "-C", REPO, "diff", "--name-only", a, b], capture_output=True, text=True).stdout
    return [f for f in out.split() if f.startswith("src/") or f == "Cargo.toml"]

for md in sorted(tdir.glob("[0-9][0-9]_*.md")):
    n = int(md.name[:2])
    if n == 0:
        continue
    text = md.read_text()
    # Prose lines only: outside code fences, tables and frontmatter.
    long_lines, in_code, in_front = [], False, False
    for no, line in enumerate(text.splitlines(), 1):
        if no == 1 and line == "---":
            in_front = True
            continue
        if in_front:
            in_front = line != "---"
            continue
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or line.startswith("|") or line.startswith("<!--") or line.startswith("![["):
            continue
        if len(line) > 110:
            long_lines.append(no)
    missing = []
    if n > 1:
        prev, cur = f"ch{n-1:02d}", f"ch{n:02d}"
        for f in changed_files(prev, cur):
            name = f[len("src/"):] if f.startswith("src/") else f
            if name == "Cargo.toml" and "cargo add" in text:
                continue  # crates added with `cargo add`
            if name not in text and Path(name).name not in text:
                missing.append(f)
    if long_lines or missing:
        print(f"{md.name}:")
        if long_lines:
            print(f"    {len(long_lines)} long prose lines: {long_lines[:8]}{' ...' if len(long_lines) > 8 else ''}")
        if missing:
            print(f"    changed but not mentioned: {', '.join(missing)}")
