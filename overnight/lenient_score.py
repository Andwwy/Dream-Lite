"""Rescore saved quiz outputs, also accepting a final answer that was stated without a box.

An output with no box counts as answered by the last math it states (after its last "="), if it ended by itself.
The same rule is applied to every model. Prints strict -> lenient accuracy for the 3-try quiz and for greedy.
"""
import json
import re
import statistics as st
from pathlib import Path

from dreamlite.answers import equiv, normalize

O = Path(__file__).resolve().parent.parent / "results/overnight_pod/outputs"


def last_value(t):
    """The last math expression of a finished text without a box, or None."""
    t = t.strip()
    if len(t) > 2200 or not re.search(r"(\$|\\\]|\.|\d)$", t):
        return None
    m = re.findall(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\$([^$]+)\$", t, flags=re.S)
    if not m:
        return None
    x = next(p for p in m[-1] if p)
    return normalize(re.split(r"=|\\approx", x)[-1].strip().rstrip(".,").strip())


def score(tag, name):
    """Strict and lenient accuracy, per cent."""
    s = l = n = 0
    for r in map(json.loads, (O / f"{tag}.{name}.jsonl").read_text().splitlines()):
        for t, a, c in zip(r["texts"], r["answers"], r["correct"]):
            n += 1
            s += c
            l += c or (a is None and equiv(last_value(t), r["gold"]))
    return 100 * s / n, 100 * l / n


if __name__ == "__main__":
    for P, arm in (("pairs", "base"), ("pairs", "win"), ("pairs", "pair"), ("pairs", "rand"), ("steady", "win"), ("steady", "pair")):
        tags = ["pairs_base"] if arm == "base" else [f"{P}_{arm}_s{s}_b" for s in range(3)]
        tags = [t for t in tags if (O / f"{t}.quiz.jsonl").exists()]
        row = f"{P:6} {arm:5}"
        for name in ("quiz", "quiz_greedy"):
            v = [score(t, name) for t in tags]
            row += f" | {name}: {st.mean(x[0] for x in v):.1f} -> {st.mean(x[1] for x in v):.1f} {[round(x[1], 1) for x in v]}"
        print(row)
