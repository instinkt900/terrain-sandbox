#!/usr/bin/env python3
"""Check that tutorial code snippets match the companion code at each chapter tag.

For each chapter file NN_*.md, every line of each ```rust / ```wgsl block must appear
(whitespace-trimmed) in some file under src/ at git tag chNN. Lines that are only
"// ..." (elided code) or blank are skipped. Blocks preceded by <!-- nocheck --> are skipped.

usage: check_snippets.py TUTORIAL_DIR [chapter numbers...]
"""
import re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

def tag_lines(tag):
    files = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", tag],
                           capture_output=True, text=True, check=True).stdout.split()
    lines = set()
    for f in files:
        if f.startswith("src/") or f in ("Cargo.toml",):
            text = subprocess.run(["git", "-C", REPO, "show", f"{tag}:{f}"],
                                  capture_output=True, text=True).stdout
            lines.update(l.strip() for l in text.splitlines())
    return lines

def blocks(md):
    out, cur, lang, skip_next = [], None, None, False
    for no, line in enumerate(md.splitlines(), 1):
        if cur is None:
            if line.strip() == "<!-- nocheck -->":
                skip_next = True
                continue
            m = re.match(r"\s*```(rust|wgsl)\s*$", line)
            if m:
                cur, lang = [], m.group(1)
                start, skip = no, skip_next
            elif line.strip():
                skip_next = False
        else:
            if line.strip().startswith("```"):
                if not skip:
                    out.append((start, lang, cur))
                cur, skip_next = None, False
            else:
                cur.append(line)
    return out

def main():
    tdir = Path(sys.argv[1])
    wanted = set(int(a) for a in sys.argv[2:])
    bad = 0
    for md in sorted(tdir.glob("[0-9][0-9]_*.md")):
        n = int(md.name[:2])
        if n == 0 or (wanted and n not in wanted):
            continue
        tag = f"ch{n:02d}"
        try:
            known = tag_lines(tag)
        except subprocess.CalledProcessError:
            print(f"{md.name}: no tag {tag}, skipped")
            continue
        misses = []
        for start, lang, body in blocks(md.read_text()):
            if not any(l.strip() for l in body):
                misses.append((start, "(empty code block)"))
            for i, line in enumerate(body):
                s = line.strip()
                if not s or s == "// ..." or re.fullmatch(r"//\s*\.\.\..*", s):
                    continue
                if s not in known:
                    misses.append((start + 1 + i, s))
        status = "ok" if not misses else f"{len(misses)} lines not in {tag}"
        print(f"{md.name}: {status}")
        for no, s in misses:
            print(f"    line {no}: {s}")
        bad += len(misses)
    sys.exit(1 if bad else 0)

main()
