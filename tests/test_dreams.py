"""CPU checks of the dream pipeline: stop strings, unfinished attempts, broken problems, the copy check, revote.

  HF_HUB_OFFLINE=1 python tests/test_dreams.py
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dreamlite import data, imagine

BOX = "So the answer is $\\boxed{6}$."


def test_stop():
    # the model re-solves the prompt examples after "\nSolution:"; vLLM allows 4 stop strings, evaluate adds one
    assert "\nSolution:" in data.MATH_STOP and len(data.MATH_STOP) <= 3, data.MATH_STOP
    assert len(imagine.STOP) + 1 <= 4, imagine.STOP           # --stop_par adds "\n\n"


def test_unfinished_no_vote():
    from dreamlite.rehearse import tally
    texts = [BOX] * 4 + ["$\\boxed{7}$"] * 4
    s = tally("p", texts, ["stop"] * 4 + ["length"] * 4)
    assert s["answers"][4:] == [None] * 4 and s["majority"] == "6" and s["agree"] == 4, s
    assert s["finish"] == ["stop"] * 4 + ["length"] * 4


def test_broken():
    bad = ["What is $2+4$?\n\nHere are the solutions to each problem:",
           "What is $2+4$?\n\nAnswer:\n$6$",
           "What is $2+4$? Thus $2+4=\\boxed{6}$.",
           "What is $2+4$? The answer is 6",
           "What is $2+4$? Problem:\nWhat is $3+3$?",
           "What is $2+4$?\n\nProblems below:",
           "What is $2+4$?\n\n**Solution:** $6$",
           "What is $2+4$?\n\nThese are problems from the 1982 Tokyo Math Olympiad."]
    good = ["How many integer solutions $(x, y)$ are there to the equation $3x+7y=2002?$",
            "Jason needs to solve $200$ problems. He has solved $60$. How many problems are left?",
            "Solve for $x:$ \\[x^2 - 5x + 6 = 0\\] Enter all solutions, separated by commas.",
            "Consider the operation $a \\boxplus b = a^2 + b$. Find $1 \\boxplus 2$.",
            "Joe got 8 problems right out of 10. What percent of the problems did he get right?"]
    assert all(imagine.broken(p) for p in bad), [p for p in bad if not imagine.broken(p)]
    assert not any(imagine.broken(p) for p in good), [p for p in good if imagine.broken(p)]


def test_copy_check_covers_math_test():
    real = data.math_test, data.gsm8k
    four500 = "Twelve students in a class each bring three apples and two pears to school on Monday morning. How many fruits"
    data.math_test = lambda: [dict(problem=four500)]
    data.gsm8k = lambda split: [dict(question="unused " * 20)]
    try:
        grams = imagine.test_grams(dev=[])
    finally:
        data.math_test, data.gsm8k = real
    assert imagine.ngrams(four500) <= grams


def test_revote():
    from dreamlite import revote
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    assert revote.replay("x = $\\boxed{6}$.\nSolution:\nThe box is $\\boxed{263}$.", tok, 1024) == ("x = $\\boxed{6}$.", "stop")
    assert len(tok(" 7" * 505)["input_ids"]) == 1010            # " 7" is 2 tokens
    assert revote.replay(" 7" * 520, tok, 1024)[1] == "length"
    assert revote.replay(" 7" * 505, tok, 1024)[1] == "stop"
    # a night: one problem keeps its 8 texts, but 3 re-solve an example; one is broken
    ex = BOX + "\nSolution:\nThe answer is $\\boxed{263}$."
    good = dict(problem="What is $2+4$?", majority="263", agree=3, majority_idx=[5, 6, 7],
                answers=["6"] * 3 + [None] * 2 + ["263"] * 3, texts=[BOX] * 3 + ["no box"] * 2 + [ex] * 3)
    bad = dict(good, problem="What is $2+4$?\n\nHere are the solutions to the problems:")
    d = Path(tempfile.mkdtemp())
    (d / "n.samples.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    (d / "n.greedy.jsonl").write_text(json.dumps(dict(good, greedy=ex, greedy_answer="263")) + "\n")
    real, data.math_test = data.math_test, lambda: [dict(problem="Unrelated.")]
    sys.argv = ["revote", str(d / "n"), str(d / "m")]
    try:
        revote.main()
    finally:
        data.math_test = real
    s = [json.loads(l) for l in (d / "m.samples.jsonl").read_text().splitlines()]
    g = [json.loads(l) for l in (d / "m.greedy.jsonl").read_text().splitlines()]
    assert len(s) == 1 and s[0]["majority"] == "6" and s[0]["agree"] == 6 and s[0]["finish"] == ["stop"] * 8, s
    assert len(g) == 1 and g[0]["greedy_answer"] == "6" and g[0]["greedy_finish"] == "stop", g


if __name__ == "__main__":
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok", name)
            except Exception as e:
                failed.append(name)
                print("FAIL", name, type(e).__name__, str(e)[:200])
    sys.exit(bool(failed))
