"""Curate: clean self-labelled (problem, solution) pairs before training. CPU only.

  python -m dreamlite.curate results/dream/nights/dream_s0_n1.kept.jsonl \
      results/dream/nights/dream_s0_n1.kept.clean.jsonl --per_problem 2

Each solution ends at the sentence that holds its answer (its first \\boxed{...}), which removes text
the model wrote past it (e.g. 'The answer is: 7', 'You are a helpful assistant...', a new problem).
A solution with no complete box, or whose boxes give different answers, is dropped: it is ambiguous
whatever part of it is kept, so it is not cut into shape. Then exact duplicates (same problem and
same cut solution) are dropped, then solutions longer than --max_chars, and finally at most
--per_problem solutions are kept per problem. A one-line JSON summary goes to stdout.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

END_ENV = re.compile(r"\\end\{[a-zA-Z*]+\}")


def box_spans(text):
    """(start, end) of every \\boxed{...} with balanced braces, in order; unclosed ones are skipped."""
    spans, i = [], text.find("\\boxed")
    while i >= 0:
        j = i + len("\\boxed")
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            for k in range(j, len(text)):
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                if depth == 0:
                    spans.append((i, k + 1))
                    break
        i = text.find("\\boxed", i + 1)
    return spans


def box_span(text):
    """(start, end) of the last \\boxed{...} with balanced braces, or None if there is none."""
    spans = box_spans(text)
    return spans[-1] if spans else None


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


def cut(solution, span):
    """The solution up to the end of the sentence (or display math) that holds the box at span."""
    close = display_close(solution, span[0])
    j = solution.find(close, span[1]) if close else -1
    if j >= 0:                                # inside display math: end where it closes
        k = j + len(close)
        k += solution.startswith(".", k)
    else:
        k = sentence_end(solution, span[1])
    return solution[:k].rstrip()


def answer_text(solution):
    """The solution ending at the sentence that holds its answer, or None when it has no box or its
    boxes give different answers (then any cut would choose an answer for the model)."""
    from .answers import equiv, normalize
    spans = box_spans(solution)
    if not spans:
        return None
    first = normalize(solution[spans[0][0]:spans[0][1]])
    if not all(equiv(first, normalize(solution[a:b])) for a, b in spans):
        return None
    return cut(solution, spans[0])


def curate(pairs, per_problem=2, max_chars=None):
    """Returns (cleaned pairs, summary dict). Input order is kept."""
    stats = Counter(pairs_in=len(pairs))
    seen, out, per = set(), [], defaultdict(int)
    for p in pairs:
        s = p["solution"]
        t = answer_text(s)
        if t is None:
            stats["dropped_no_box" if box_span(s) is None else "dropped_boxes_disagree"] += 1
            continue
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
            "dropped_boxes_disagree", "dropped_duplicate", "dropped_too_long", "dropped_per_problem"]
    return out, {k: stats[k] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", help="kept-pairs jsonl of {problem, solution}")
    ap.add_argument("out", help="cleaned jsonl")
    ap.add_argument("--per_problem", type=int, default=2, help="solutions kept per problem")
    ap.add_argument("--max_chars", type=int, help="drop solutions longer than this after trimming")
    a = ap.parse_args()
    pairs = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]
    out, summary = curate(pairs, a.per_problem, a.max_chars)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(json.dumps(dict(inp=a.inp, out=a.out, **summary)), flush=True)


if __name__ == "__main__":
    main()
