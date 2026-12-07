"""Task A: artifacts in the night-1 training targets.

  python overnight/analysis/targets.py results/dream/nights/dream_s0_n1.kept.jsonl
"""
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dreamlite.curate import box_span, trim  # noqa: E402


def tail_kind(t):
    t = t.strip()
    if re.match(r"(The answer is|The final answer is|Answer:|Final Answer)", t, re.I):
        return "answer restatement ('The answer is: X' etc.)"
    if "helpful assistant" in t:
        return "chat system-prompt leak ('You are a helpful assistant...')"
    if re.search(r"Problem|Question", t):
        return "starts a new problem/question"
    if re.match(r"(Note|Alternatively|Remark|Check|We can check|To check|This)", t):
        return "extra commentary/checking"
    if len(t) <= 4:
        return "short fragment (<=4 chars)"
    return "other"


def main(path):
    K = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    n = len(K)
    sols = [p["solution"] for p in K]
    lens = sorted(len(s) for s in sols)
    q = lambda f: lens[int(f * (n - 1))]
    print(f"pairs {n}, problems {len({p['problem'] for p in K})}")
    print(f"solution chars: min {lens[0]} p10 {q(.1)} median {q(.5)} p90 {q(.9)} max {lens[-1]} mean {st.mean(lens):.0f}")
    print("length buckets:", Counter(min(l // 250 * 250, 2000) for l in lens).most_common())
    nbox = Counter(s.count("\\boxed") for s in sols)
    print("boxed count per solution:", sorted(nbox.items()))
    nobox = [s for s in sols if box_span(s) is None]
    print("no complete box:", len(nobox))
    tails, kinds, ex = [], Counter(), {}
    for s in sols:
        t = trim(s)
        if t is None:
            continue
        rest = s.rstrip()[len(t):]
        if rest.strip():
            tails.append(rest)
            k = tail_kind(rest)
            kinds[k] += 1
            ex.setdefault(k, []).append(rest[:120])
    print(f"trailing text after box sentence: {len(tails)} of {n} ({100 * len(tails) / n:.1f}%)")
    print("  tail chars: median", st.median(len(t) for t in tails) if tails else 0, "max", max(map(len, tails), default=0))
    for k, v in kinds.most_common():
        print(f"  {v:4d}  {k}")
        for e in ex[k][:3]:
            print("        ", repr(e))
    ans_is = sum(bool(re.search(r"The answer is:? ", s)) for s in sols)
    print("contains 'The answer is' anywhere:", ans_is)
    print("ends without terminal punctuation/closing math (raw):",
          sum(not re.search(r"[.!?$}\]]\s*$", s) for s in sols))
    words = Counter(re.findall(r"[A-Za-z]+$", s.rstrip())[0] for s in sols if re.search(r"[A-Za-z]+$", s.rstrip()))
    print("raw last word (top):", words.most_common(8))
    dup_sol = Counter(sols)
    print("identical solution strings appearing >1:", sum(v > 1 for v in dup_sol.values()),
          "| pairs where both solutions to a problem are identical:",
          sum(1 for i in range(0, n - 1, 2) if K[i]["problem"] == K[i + 1]["problem"] and sols[i] == sols[i + 1]))
    print("identical after trimming (same problem):",
          sum(1 for i in range(0, n - 1, 2) if K[i]["problem"] == K[i + 1]["problem"] and trim(sols[i]) == trim(sols[i + 1])))
    print("asy in solution:", sum("[asy]" in s for s in sols), "| code fences:", sum("```" in s for s in sols),
          "| 'Solution:' inside:", sum("Solution:" in s for s in sols), "| chinese chars:",
          sum(bool(re.search(r"[一-鿿]", s)) for s in sols))
    print("solutions <=80 chars:", sum(l <= 80 for l in lens), "| <=150:", sum(l <= 150 for l in lens))


if __name__ == "__main__":
    main(sys.argv[1])
