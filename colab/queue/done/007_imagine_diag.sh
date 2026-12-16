# Why do 39% of imagined problems hit the 300-token cap? 540 prompts, every completion saved; prints
# pattern counts and a few cut-off texts (start and end) as RESULT lines.
source "$(dirname "$0")/../lib.sh"
$PY -m dreamlite.imagine --tag imdiag --seed 7 --n 300 --out $R --save_raw
result imdiag
$PY - $R/nights/imdiag.raw.jsonl <<'PYEOF'
import json, re, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
cut = [r for r in rows if r["finish"] == "length"]
pats = {"two_newlines": r"\n\n", "answer": r"(?i)\banswer", "solution_lc": r"(?i)solution", "problem_lc": r"(?i)problem",
        "boxed": r"\\boxed", "choices": r"\(A\)|\\textbf\{\(A", "asy": r"\[asy\]", "numbered": r"\n\s*\d+\.\s"}
cnt = {k: sum(bool(re.search(p, r["text"])) for r in cut) for k, p in pats.items()}
print("RESULT " + json.dumps(dict(tag="imdiag_patterns", n=len(rows), cut=len(cut), cut_pattern_counts=cnt)))
for r in cut[:12]:
    t = r["text"]
    print("RESULT " + json.dumps(dict(tag="imdiag_cut", head=t[:160], tail=t[-200:])))
PYEOF
