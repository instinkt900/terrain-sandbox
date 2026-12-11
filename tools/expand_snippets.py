#!/usr/bin/env python3
"""Fill tutorial code blocks from the companion repo, in place.

A marker comment in a chapter is followed by a fenced block. The script replaces the block's
contents with code from a git tag. Run it again after the code changes to refresh the chapter.

Markers:
  %% code: ch03 src/camera.rs %%                          whole file
  %% code: ch03 src/camera.rs lines=10-40 %%              line range (1-based, inclusive)
  %% code: ch03 src/camera.rs item="impl Camera {" %%     from the line containing the text to the
                                                             closing brace at the same indent
  %% code: ch03 src/camera.rs from="fn update" to="    }" %%  from the line containing `from` to
                                                             the first later line equal to `to`
  %% diff: ch02 ch03 src/app.rs %%                        unified diff between two tags
  %% diff: ch02 ch03 src/app.rs tests %%                  only the hunks in the test module
  %% diff: ch02 ch03 src/app.rs code %%                   only the hunks before the test module
  %% diff: ch02 ch03 src/app.rs lines=10-40 %%            only hunks starting in these new lines
  %% diff: ch02 ch03 src/app.rs item="fn update(" %%       only the changes inside this item

Add `skip=N` to `item`/`from` to use the N+1th match.

usage: expand_snippets.py CHAPTER.md [...]
"""
import difflib, re, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LANG = {".rs": "rust", ".wgsl": "wgsl", ".toml": "toml", ".ron": "ron"}
MARKER = re.compile(r"^%% (code|diff): (.*) %%\s*$")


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
        while k > 0 and lines[k - 1].strip().startswith(("///", "#[", "@")):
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


def test_start(tag, path):
    """The line where the file's `#[cfg(test)]` module starts at `tag`."""
    for no, line in enumerate(show(tag, path), 1):
        if line.strip() == "#[cfg(test)]":
            return no
    return 10**9


def item_range(lines, text):
    """0-based [start, end) of the item that starts at the line containing `text`, or None."""
    i = next((k for k, l in enumerate(lines) if text in l), None)
    if i is None:
        return None
    indent = len(lines[i]) - len(lines[i].lstrip())
    end = next(j for j in range(i + 1, len(lines))
               if lines[j].strip() in ("}", "};", "});") and len(lines[j]) - len(lines[j].lstrip()) == indent)
    while i > 0 and lines[i - 1].strip().startswith(("///", "#[", "@")):
        i -= 1
    return i, end + 1


def region_diff(old_file, o0, o1, new_file, n0, n1):
    """Unified diff of old_file[o0:o1] against new_file[n0:n1], with file line numbers in the hunk
    headers. Each header names the nearest line above the hunk that starts with a letter, like git."""
    old, new = old_file[o0:o1], new_file[n0:n1]
    out = []
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for group in sm.get_grouped_opcodes(3):
        i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
        ctx = next((l for l in reversed(old_file[: o0 + i1]) if re.match(r"[A-Za-z_$]", l)), "")
        head = f"@@ -{o0 + i1 + 1},{i2 - i1} +{n0 + j1 + 1},{j2 - j1} @@"
        out.append(f"{head} {ctx}".rstrip())
        for tag, a1, a2, b1, b2 in group:
            if tag == "equal":
                out += [" " + l for l in old[a1:a2]]
                continue
            out += ["-" + l for l in old[a1:a2]]
            out += ["+" + l for l in new[b1:b2]]
    return out


def diff_block(args):
    a, b, path, *scope = shlex.split(args)
    if not scope or scope[0].startswith("lines="):
        r = subprocess.run(["git", "-C", REPO, "diff", "-U3", f"{a}", f"{b}", "--", path],
                           capture_output=True, text=True, check=True)
        lines = [l for l in r.stdout.splitlines()
                 if not l.startswith(("diff --git", "index ", "--- ", "+++ "))]
        if not scope:
            return "diff", lines
        lo, hi = map(int, scope[0][6:].split("-"))
        # Keep whole hunks whose new side starts in [lo, hi].
        out, keep = [], False
        for l in lines:
            if l.startswith("@@"):
                start = int(re.match(r"@@ -\S+ \+(\d+)", l).group(1))
                keep = lo <= start + 3 <= hi or lo <= start <= hi
            if keep:
                out.append(l)
    else:
        old, new = show(a, path), show(b, path)
        if scope[0] in ("tests", "code"):
            ot, nt = test_start(a, path) - 1, test_start(b, path) - 1
            if scope[0] == "tests":
                out = region_diff(old, ot, len(old), new, nt, len(new))
            else:
                out = region_diff(old, 0, ot, new, 0, nt)
        elif scope[0].startswith("item="):
            text = scope[0][5:]
            nr = item_range(new, text)
            if nr is None:
                raise SystemExit(f"diff {args}: item not found at {b}")
            orr = item_range(old, text) or (0, 0)
            out = region_diff(old, orr[0], orr[1], new, nr[0], nr[1])
        else:
            raise SystemExit(f"diff: unknown scope {scope[0]!r}")
    if not out:
        raise SystemExit(f"diff {args}: no changes in that scope")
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
