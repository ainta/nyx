#!/usr/bin/env python3
"""Apply or reverse the UNVALIDATED engine protocol v2 patches (wire mode 4: streaming + cancel).

Strict applier: every hunk must match at its recorded line with zero fuzz, otherwise nothing is
written. Idempotent: a tree that already has the patch is reported and left alone.

    python3 src/patches/stream_v2/apply.py            # apply to <repo>/src/{server,client}
    python3 src/patches/stream_v2/apply.py --check    # report state, write nothing (exit 0 clean/applied, 1 mismatch)
    python3 src/patches/stream_v2/apply.py --reverse  # restore the released sources
    python3 src/patches/stream_v2/apply.py --root DIR # a different tree with the same relative paths
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCHES = ["server_stream_v2.patch", "client_stream_v2.patch"]
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse(patch_text: str):
    """Returns (relative path, [(old_start, old_lines, new_lines)])."""
    lines = patch_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    assert lines[0].startswith("--- ") and lines[1].startswith("+++ "), "not a unified diff"
    path = lines[1][4:].split("\t")[0].split("/", 1)[1]          # strip the b/ prefix (-p1)
    hunks, i = [], 2
    while i < len(lines):
        m = HUNK.match(lines[i])
        assert m, f"bad hunk header: {lines[i]!r}"
        old_start = int(m.group(1))
        old_n = int(m.group(2) or 1)
        new_n = int(m.group(4) or 1)
        i += 1
        old, new = [], []
        while len(old) < old_n or len(new) < new_n:
            tag, body = lines[i][:1], lines[i][1:]
            if tag == " ":
                old.append(body)
                new.append(body)
            elif tag == "-":
                old.append(body)
            elif tag == "+":
                new.append(body)
            elif tag == "\\":
                pass
            else:
                raise AssertionError(f"bad hunk line: {lines[i]!r}")
            i += 1
        hunks.append((old_start, old, new))
    return path, hunks


def transform(src: str, hunks, reverse: bool):
    """Returns the transformed text, or None if any hunk does not match exactly."""
    lines = src.split("\n")
    out, pos, shift = [], 0, 0                                   # pos: index into lines
    for old_start, old, new in hunks:
        want, put = (new, old) if reverse else (old, new)
        at = old_start - 1 + (shift if reverse else 0)
        if at < pos or lines[at:at + len(want)] != want:
            return None
        out += lines[pos:at] + put
        pos = at + len(want)
        shift += len(new) - len(old)
    return "\n".join(out + lines[pos:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=HERE.parents[2], help="tree containing src/server and src/client")
    ap.add_argument("--check", action="store_true", help="report only")
    ap.add_argument("--reverse", action="store_true", help="remove the patch")
    args = ap.parse_args()

    plan, bad = [], False
    for name in PATCHES:
        path, hunks = parse((HERE / name).read_text())
        target = args.root / path
        if not target.is_file():
            print(f"MISSING   {target}")
            bad = True
            continue
        src = target.read_text()
        forward, backward = transform(src, hunks, False), transform(src, hunks, True)
        if forward is not None and backward is None:
            state = "clean"
        elif backward is not None and forward is None:
            state = "applied"
        else:
            state = "mismatch"
            bad = True
        print(f"{state.upper():9} {target}  ({name}, {len(hunks)} hunks)")
        plan.append((target, state, forward, backward))
    if bad:
        print("refusing: a target is missing or matches neither the released source nor the patched source", file=sys.stderr)
        return 1
    if args.check:
        return 0
    for target, state, forward, backward in plan:
        if args.reverse and state == "applied":
            target.write_text(backward)
            print(f"reversed  {target}")
        elif not args.reverse and state == "clean":
            target.write_text(forward)
            print(f"applied   {target}")
        else:
            print(f"unchanged {target} (already {state})")
    if not args.reverse:
        print("NOTE: engine protocol v2 is UNVALIDATED (never run on a GPU). See src/patches/stream_v2/README.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
