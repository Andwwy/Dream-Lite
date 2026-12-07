"""Curate: clean self-labelled (problem, solution) pairs before training. CPU only, no dependencies.

  python -m dreamlite.curate results/dream/nights/dream_s0_n1.kept.jsonl \
      results/dream/nights/dream_s0_n1.kept.clean.jsonl --per_problem 2

Each solution is cut right after the sentence that holds its last \\boxed{...}, which removes
text the model wrote past its answer (e.g. 'The answer is: 7', 'You are a helpful assistant...',
a new problem). With --first_match the cut is after the first box equal to the last one. Pairs with no complete box are dropped, then exact duplicates (same problem and
same trimmed solution), then solutions longer than --max_chars, and finally at most
--per_problem solutions are kept per problem. A one-line JSON summary goes to stdout.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

END_ENV = re.compile(r"\\end\{[a-zA-Z*]+\}")


def box_span(text):
    """(start, end) of the last \\boxed{...} with balanced braces, or None if there is none."""
    i = text.rfind("\\boxed")
    while i >= 0:
        j = i + len("\\boxed")
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            for k in range(j, len(text)):
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                if depth == 0:
                    return i, k + 1
        i = text.rfind("\\boxed", 0, i)       # unclosed or malformed: try the one before
    return None


def sentence_end(text, k):
    """Index just past the end of the sentence that continues from position k.

    Stops at a period followed by space, newline, '$' or the end (a closing '$' is kept); at a
    newline (dropped); or after a closing display-math or environment marker.
    """
    n = len(text)
    while k < n:
        c = text[k]
        if c == "\n":
            nxt = text[k:].lstrip()
            if not (nxt.startswith("\\]") or nxt.startswith("$$") or nxt.startswith("\\end{")):
                return k
            k = n - len(nxt)                  # the box sits in display math closed on a later line
            continue
        if text.startswith("\\]", k) or text.startswith("$$", k):
            k += 2
            return k + 1 if k < n and text[k] == "." else k
        m = END_ENV.match(text, k)
        if m:
            k = m.end()
            return k + 1 if k < n and text[k] == "." else k
        if c == "." and (k + 1 == n or text[k + 1] in " \n$" or text[k + 1].isupper()):
            if k + 1 < n and text[k + 1] == "$" and not text.startswith("$$", k + 1):
                return k + 2
            return k + 1
        k += 1
    return n


def display_close(text, i):
    """The marker that closes the display math open at position i ('\\]', '$$', '\\end{env}'), or None."""
    pre = text[:i]
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", pre):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif stack:
            stack.pop()
    if stack:
        return f"\\end{{{stack[-1]}}}"
    if pre.count("\\[") > pre.count("\\]"):
        return "\\]"
    if pre.count("$$") % 2:
        return "$$"
    return None


def trim(solution, first_match=False):
    """The solution cut after the sentence holding its last box, or None if it has no box.

    first_match: cut instead after the first box whose content equals the last box's, which also
    drops a digression (or a repeated answer) between the first and last statement of the answer.
    """
    span = box_span(solution)
    if span is None:
        return None
    if first_match:
        last = solution[span[0]:span[1]]
        span = (solution.find(last), solution.find(last) + len(last))
    close = display_close(solution, span[0])
    j = solution.find(close, span[1]) if close else -1
    if j >= 0:                                # inside display math: end where it closes
        k = j + len(close)
        k += solution.startswith(".", k)
    else:
        k = sentence_end(solution, span[1])
    return solution[:k].rstrip()


def curate(pairs, per_problem=2, max_chars=None, do_trim=True, first_match=False):
    """Returns (cleaned pairs, summary dict). Input order is kept."""
    stats = Counter(pairs_in=len(pairs))
    seen, out, per = set(), [], defaultdict(int)
    for p in pairs:
        s = p["solution"]
        t = trim(s, first_match)
        if t is None:
            stats["dropped_no_box"] += 1
            continue
        if do_trim:
            if t != s.rstrip():
                stats["trimmed"] += 1
                stats["chars_removed"] += len(s.rstrip()) - len(t)
            s = t
        if (p["problem"], s) in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add((p["problem"], s))
        if max_chars and len(s) > max_chars:
            stats["dropped_too_long"] += 1
            continue
        if per[p["problem"]] >= per_problem:
            stats["dropped_per_problem"] += 1
            continue
        per[p["problem"]] += 1
        out.append({**p, "solution": s})
    stats.update(pairs_out=len(out), problems_out=len(per))
    keys = ["pairs_in", "pairs_out", "problems_out", "trimmed", "chars_removed", "dropped_no_box",
            "dropped_duplicate", "dropped_too_long", "dropped_per_problem"]
    return out, {k: stats[k] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", help="kept-pairs jsonl of {problem, solution}")
    ap.add_argument("out", help="cleaned jsonl")
    ap.add_argument("--per_problem", type=int, default=2, choices=[1, 2], help="solutions kept per problem")
    ap.add_argument("--max_chars", type=int, help="drop solutions longer than this after trimming")
    ap.add_argument("--first_match", action="store_true",
                    help="cut after the first box equal to the last one (drops digressions between them)")
    ap.add_argument("--no_trim", action="store_true", help="keep solutions as written (still drop no-box)")
    a = ap.parse_args()
    pairs = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]
    out, summary = curate(pairs, a.per_problem, a.max_chars, not a.no_trim, a.first_match)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(json.dumps(dict(inp=a.inp, out=a.out, **summary)), flush=True)


if __name__ == "__main__":
    main()
