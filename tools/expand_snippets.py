#!/usr/bin/env python3
"""Fill tutorial code blocks from the companion repo, in place.

A marker comment in a chapter is followed by a fenced block. The script replaces the block's
contents with code from a git tag. Run it again after the code changes to refresh the chapter.

Markers:
  <!-- code: ch03 src/camera.rs -->                          whole file
  <!-- code: ch03 src/camera.rs lines=10-40 -->              line range (1-based, inclusive)
  <!-- code: ch03 src/camera.rs item="impl Camera {" -->     from the line containing the text to the
                                                             closing brace at the same indent
  <!-- code: ch03 src/camera.rs from="fn update" to="    }" -->  from the line containing `from` to
                                                             the first later line equal to `to`
  <!-- diff: ch02 ch03 src/app.rs -->                        unified diff between two tags

Add `skip=N` to `item`/`from` to use the N+1th match.

usage: expand_snippets.py CHAPTER.md [...]
"""
import re, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LANG = {".rs": "rust", ".wgsl": "wgsl", ".toml": "toml", ".ron": "ron"}
MARKER = re.compile(r"^<!-- (code|diff): (.*) -->\s*$")


def show(tag, path):
    r = subprocess.run(["git", "-C", REPO, "show", f"{tag}:{path}"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"cannot read {tag}:{path}: {r.stderr.strip()}")
    return r.stdout.splitlines()


def nth_index(lines, text, start, skip):
    for i in range(start, len(lines)):
        if text in lines[i]:
            if skip == 0:
                return i
            skip -= 1
    raise SystemExit(f"text not found: {text!r}")


def code_block(args):
    words = shlex.split(args)
    tag, path, opts = words[0], words[1], dict(w.split("=", 1) for w in words[2:])
    lines = show(tag, path)
    skip = int(opts.get("skip", 0))
    if "lines" in opts:
        a, b = map(int, opts["lines"].split("-"))
        body = lines[a - 1 : b]
    elif "item" in opts:
        i = nth_index(lines, opts["item"], 0, skip)
        indent = len(lines[i]) - len(lines[i].lstrip())
        end = next(j for j in range(i + 1, len(lines))
                   if lines[j].strip() in ("}", "};", "});") and len(lines[j]) - len(lines[j].lstrip()) == indent)
        # Keep doc comments and attributes directly above the item.
        k = i
        while k > 0 and lines[k - 1].strip().startswith(("///", "#[")):
            k -= 1
        body = lines[k : end + 1]
    elif "from" in opts:
        i = nth_index(lines, opts["from"], 0, skip)
        if "to" in opts:
            end = next((j for j in range(i, len(lines)) if lines[j] == opts["to"]), None)
            if end is None:
                raise SystemExit(f"{path}: no line equal to {opts['to']!r} after {opts['from']!r}")
        else:
            end = len(lines) - 1
        body = lines[i : end + 1]
    else:
        body = lines
    # Remove the common indent, so a method reads well on its own.
    indents = [len(l) - len(l.lstrip()) for l in body if l.strip()]
    cut = min(indents) if indents else 0
    body = [l[cut:] for l in body]
    return LANG.get(Path(path).suffix, ""), body


def diff_block(args):
    a, b, path = shlex.split(args)
    r = subprocess.run(["git", "-C", REPO, "diff", "-U3", f"{a}", f"{b}", "--", path],
                       capture_output=True, text=True, check=True)
    out = [l for l in r.stdout.splitlines()
           if not l.startswith(("diff --git", "index ", "--- ", "+++ "))]
    return "diff", out


def expand(md_path):
    lines = Path(md_path).read_text().splitlines()
    out, i, count = [], 0, 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = MARKER.match(line)
        if not m:
            i += 1
            continue
        lang, body = (code_block if m.group(1) == "code" else diff_block)(m.group(2))
        # Drop an existing fenced block right after the marker.
        j = i + 1
        if j < len(lines) and lines[j].startswith("```"):
            j += 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            j += 1
        out.append(f"```{lang}")
        out.extend(body)
        out.append("```")
        count += 1
        i = j
    Path(md_path).write_text("\n".join(out) + "\n")
    print(f"{md_path}: {count} blocks")


for p in sys.argv[1:]:
    expand(p)
