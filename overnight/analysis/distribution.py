"""Task C: topic mix and length of kept vs all dreamed problems vs MATH train (keyword heuristics).

  python overnight/analysis/distribution.py [math_train.jsonl]
"""
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

N = Path(__file__).resolve().parents[2] / "results/dream/nights"
A = [json.loads(l) for l in (N / "dream_s0_n1.all.jsonl").read_text().splitlines() if l.strip()]

TOPICS = [  # first match wins
    ("geometry", r"triangle|circle|angle|polygon|hexagon|square|rectangle|area|perimeter|radius|volume|sphere|cube|\[asy\]|parallel|diagonal|rhombus|trapezoid|cone|cylinder"),
    ("counting_prob", r"probability|how many ways|arrange|choose|committee|random|dice|die |coin|permutation|combination|distinct (?:ways|arrangements)"),
    ("number_theory", r"remainder|divisible|prime|gcd|greatest common|least common|lcm|modulo|\\pmod|digit|base \w+|factor of|integer.*divid|multiple of"),
    ("precalculus", r"\\sin|\\cos|\\tan|matrix|pmatrix|vector|complex|\\theta|polar|\\det|\bi\b"),
    ("intermediate_algebra", r"polynomial|roots?\b|\\log|log_|ellipse|parabola|hyperbola|inequality|maximum|minimum|sequence|\\sum|\\infty|function f"),
    ("algebra", r"solve|equation|\$x\$|f\(x\)|slope|line|=|\\frac|sqrt"),
]


def topic(p):
    pl = p.lower()
    for name, pat in TOPICS:
        if re.search(pat, pl):
            return name
    return "word_problem/other"


def describe(name, probs):
    lens = sorted(len(p) for p in probs)
    tc = Counter(topic(p) for p in probs)
    n = len(probs)
    wordy = sum("$" not in p for p in probs)
    print(f"{name}: n={n} chars median {int(st.median(lens))} p90 {lens[int(.9 * (n - 1))]} | no-LaTeX (word problem) "
          f"{100 * wordy / n:.0f}% | multiple-choice {100 * sum(bool(re.search(r'\(A\)|textbf\{\(A', p)) for p in probs) / n:.0f}%"
          f" | [asy] {100 * sum('[asy]' in p for p in probs) / n:.1f}%")
    print("   topics: " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(tc.items())))


describe("all 4000 dreamed", [r["problem"] for r in A])
describe("kept 594 (agree 5-7)", [r["problem"] for r in A if r["kept"]])
describe("unanimous 119 (agree 8)", [r["problem"] for r in A if r["agree"] == 8])
describe("no majority (agree<=4)", [r["problem"] for r in A if r["agree"] <= 4])
print("kept rate by topic:", {t: f"{100 * sum(r['kept'] for r in A if topic(r['problem']) == t) / max(1, sum(topic(r['problem']) == t for r in A)):.0f}%"
                              for t in [x for x, _ in TOPICS] + ["word_problem/other"]})
print("kept rate by problem-length tercile:")
srt = sorted(A, key=lambda r: len(r["problem"]))
for i in range(3):
    part = srt[i * len(A) // 3:(i + 1) * len(A) // 3]
    print(f"   chars {len(part[0]['problem'])}-{len(part[-1]['problem'])}: kept {100 * sum(r['kept'] for r in part) / len(part):.0f}%,"
          f" mean agree {st.mean(r['agree'] for r in part):.2f}")
if len(sys.argv) > 1:
    M = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    describe("MATH train 7500", [r["problem"] for r in M])
    print("   true MATH subject mix: " + ", ".join(f"{k} {100 * v / len(M):.0f}%" for k, v in sorted(Counter(r["type"] for r in M).items())))
    print("   heuristic accuracy vs true subject (MATH train):",
          f"{100 * sum(topic(r['problem']).split('_')[0] in r['type'].lower().replace(' ', '_').replace('&', '') for r in M) / len(M):.0f}%")
    for lv in sorted({r["level"] for r in M}):
        L = [len(r["problem"]) for r in M if r["level"] == lv]
        print(f"   MATH {lv}: n={len(L)} median chars {int(st.median(L))}")
    key = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    mk = {key(r["problem"]) for r in M}
    print("   kept problems that are verbatim MATH train (normalised):", sum(key(r["problem"]) in mk for r in A if r["kept"]))
