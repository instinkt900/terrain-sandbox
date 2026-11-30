#!/usr/bin/env python3
"""Insert a "Smaller changes" section with diffs before a chapter's "Run it" section.

usage: add_smaller_changes.py CHAPTER.md PREV_TAG TAG FILE "note" [FILE "note" ...]
"""
import re, sys

path, prev, tag, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
text = open(path).read()
m = re.search(r"^## (\d+)\. Run it$", text, re.M)
if not m:
    raise SystemExit(f"{path}: no '## N. Run it' heading")
n = int(m.group(1))
entries = []
for file, note in zip(rest[0::2], rest[1::2]):
    entries.append(f"**`{file}`:** {note}\n\n<!-- diff: {prev} {tag} {file} -->\n```diff\n```\n")
section = (f"## {n}. Smaller changes\n\nThe rest of this chapter's changes, as diffs (`-` lines go, `+` lines come in).\n\n"
           + "\n".join(entries) + "\n")
text = text[: m.start()] + section + f"## {n + 1}. Run it" + text[m.end():]
open(path, "w").write(text)
print(f"{path}: smaller changes added as section {n}")
