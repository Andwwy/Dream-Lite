"""Re-vote saved dreams with the current rules, without a GPU.

  python -m dreamlite.revote results/overnight_pod/nights/big results/overnight_pod/nights/big2

Reads IN.samples.jsonl and IN.greedy.jsonl and writes OUT.samples.jsonl and OUT.greedy.jsonl in the same format,
plus finish reasons, as if the night had run with today's imagine, data.MATH_STOP and rehearse:
  - problems imagine now rejects are dropped: imagine.broken, and problems sharing 13 words in a row with MATH test (GSM8K test and the quiz
    were already checked when the problems were made);
  - each text is cut at the first stop string, where the model would have stopped;
  - a text that was not cut is unfinished if it is at least max_tokens - 2 tokens long by the Qwen tokenizer. The
    saved texts were stripped and are re-tokenized, so a text that ran into the limit can count a token or two
    under the tokens generated. On big: about 4,000 texts count 1,022-1,026 tokens, against 2-6 per length below;
  - answers are re-extracted and re-voted (rehearse.tally); greedy solutions get rehearse.answer.
A problem the new vote makes worth a greedy solution (greedy.wanted, with the smallest agreement in SRC.greedy.jsonl)
that had none saved is counted and left out.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from . import data, imagine
from .answers import equiv
from .greedy import wanted
from .infer import BASE
from .rehearse import answer, tally


def replay(text, tok, max_tokens):
    """(the text as the model would have returned it under data.MATH_STOP, its finish reason)."""
    cuts = [i for i in (text.find(s) for s in data.MATH_STOP) if i >= 0]
    if cuts:
        return text[:min(cuts)], "stop"
    return text, "length" if len(tok(text)["input_ids"]) >= max_tokens - 2 else "stop"


def same(a, b):
    return a == b or equiv(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="prefix of SRC.samples.jsonl and SRC.greedy.jsonl")
    ap.add_argument("out", help="prefix of the files written")
    ap.add_argument("--max_tokens", type=int, default=1024, help="the token limit the texts were made with")
    ap.add_argument("--tokenizer", default=BASE)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    for suffix in ("samples", "greedy"):
        assert not Path(f"{a.out}.{suffix}.jsonl").exists(), f"{a.out}.{suffix}.jsonl exists"
    rows = [json.loads(l) for l in Path(f"{a.src}.samples.jsonl").read_text().splitlines() if l]
    greedy = {r["problem"]: r for r in map(json.loads, Path(f"{a.src}.greedy.jsonl").read_text().splitlines())}
    min_agree = min(r["agree"] for r in greedy.values())    # the --min_agree the greedy file was solved with
    grams = set().union(*(imagine.ngrams(r["problem"]) for r in data.math_test()))

    n, samples, out_greedy = Counter(problems=len(rows)), [], []
    for r in rows:
        why = imagine.broken(r["problem"]) or ("test_overlap" if imagine.ngrams(r["problem"]) & grams else None)
        if why:
            n[f"dropped_{why}"] += 1
            continue
        texts, finish = zip(*(replay(t, tok, a.max_tokens) for t in r["texts"]))
        s = tally(r["problem"], texts, finish)
        for old, new, t, cut, f in zip(r["answers"], s["answers"], r["texts"], texts, finish):
            n["texts"] += 1
            n["texts_cut_at_stop"] += cut != t
            n["texts_unfinished"] += f == "length"
            if not same(old, new):
                n["answers_changed_" + ("unfinished" if f == "length" else "cut" if cut != t else "scorer")] += 1
        n["votes_changed"] += s["agree"] != r["agree"] or not same(s["majority"], r["majority"])
        n["majority_changed"] += not same(s["majority"], r["majority"])
        n["in_5_7_before"] += 5 <= r["agree"] <= 7
        n["in_5_7_after"] += 5 <= s["agree"] <= 7
        n["left_5_7"] += 5 <= r["agree"] <= 7 and not 5 <= s["agree"] <= 7
        n["entered_5_7"] += 5 <= s["agree"] <= 7 and not 5 <= r["agree"] <= 7
        samples.append(s)
        if not wanted(s, min_agree):
            continue
        g = greedy.get(r["problem"])
        if g is None:
            n["wanted_no_greedy_saved"] += 1
            continue
        t, f = replay(g["greedy"], tok, a.max_tokens)
        out_greedy.append(dict(s, greedy=t.strip(), greedy_finish=f, greedy_answer=answer(t, f)))
        n["greedy_cut_at_stop"] += t != g["greedy"]
        n["greedy_unfinished"] += f == "length"
        n["greedy_answer_changed"] += not same(out_greedy[-1]["greedy_answer"], g["greedy_answer"])
    n["kept_problems"], n["greedy_rows"] = len(samples), len(out_greedy)
    n["in_5_7_with_greedy"] = sum(5 <= g["agree"] <= 7 for g in out_greedy)
    Path(f"{a.out}.samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in samples))
    Path(f"{a.out}.greedy.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out_greedy))
    print(json.dumps(dict(sorted(n.items())), indent=1), flush=True)


if __name__ == "__main__":
    main()
