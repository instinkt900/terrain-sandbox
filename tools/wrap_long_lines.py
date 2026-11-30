#!/usr/bin/env python3
"""Rewrap paragraphs that contain a prose line longer than 110 characters, in place.

The paragraph (the long line and the lines that continue it) is joined and wrapped again, so
no line ends with a lonely word. List items keep their hanging indent, callouts keep "> ".
Code fences, tables, frontmatter, headings, marker comments and embeds are left alone.
A line with no safe break (inside `code` or a link) stays long.

usage: wrap_long_lines.py FILE.md [...]
"""
import re, sys

WIDTH = 110

def split_prefix(line):
    """(first-line prefix, continuation prefix, text)."""
    m = re.match(r"^(\s*>\s?)?(\s*)(([-*]|\d+\.)\s)?", line)
    quote, indent, marker = m.group(1) or "", m.group(2) or "", m.group(3) or ""
    first = quote + indent + marker
    cont = quote + indent + " " * len(marker)
    return first, cont, line[len(first):]

def is_special(line):
    s = line.lstrip("> ").strip()
    return (not s or line.startswith(("```", "|", "<!--", "![[", "#")) or s.startswith(("```", "|", "#"))
            or s.startswith("[!"))

def starts_item(line):
    return re.match(r"^(\s*>\s?)?\s*([-*]|\d+\.)\s", line) is not None

def safe_cut(text, limit):
    """The last space before `limit` that is outside inline code and links."""
    best = -1
    ticks = depth = 0
    for i, ch in enumerate(text[:limit + 1]):
        if ch == "`":
            ticks ^= 1
        elif ch == "[" and not ticks:
            depth += 1
        elif ch in ")]" and not ticks and depth > 0:
            if ch == ")" or (i + 1 < len(text) and text[i + 1] != "("):
                depth -= 1
        elif ch == " " and not ticks and depth == 0:
            best = i
    return best

def wrap_paragraph(first, cont, text):
    lines, prefix = [], first
    while len(prefix) + len(text) > WIDTH:
        cut = safe_cut(text, WIDTH - len(prefix))
        if cut <= 0:
            break
        lines.append(prefix + text[:cut].rstrip())
        text, prefix = text[cut + 1:].lstrip(), cont
    lines.append(prefix + text)
    return lines

for path in sys.argv[1:]:
    lines = open(path).read().split("\n")
    out, i, in_code, changed = [], 0, False, 0
    # Skip frontmatter.
    if lines and lines[0] == "---":
        end = lines.index("---", 1)
        out, i = lines[: end + 1], end + 1
    while i < len(lines):
        line = lines[i]
        if line.lstrip("> ").startswith("```"):
            in_code = not in_code
        if in_code or is_special(line) or line.lstrip("> ").startswith("```"):
            out.append(line)
            i += 1
            continue
        # A paragraph: this line and the following continuation lines.
        first, cont, text = split_prefix(line)
        j = i + 1
        parts = [text]
        while j < len(lines) and not is_special(lines[j]) and not starts_item(lines[j]):
            nxt = lines[j]
            if not nxt.startswith(cont) or (first.startswith(">") != nxt.lstrip().startswith(">")):
                break
            parts.append(nxt[len(cont):].strip())
            j += 1
        block = lines[i:j]
        if any(len(l) > WIDTH for l in block):
            out.extend(wrap_paragraph(first, cont, " ".join(p for p in parts if p)))
            changed += 1
        else:
            out.extend(block)
        i = j
    open(path, "w").write("\n".join(out))
    print(f"{path}: {changed} paragraphs rewrapped")
