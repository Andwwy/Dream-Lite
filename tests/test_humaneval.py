"""The HumanEval scoring on hand-written right and wrong answers (no model, no download).  python tests/test_humaneval.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dreamlite import humaneval as h

P = dict(task_id="T/0", entry_point="add",
         prompt='from typing import List\n\n\ndef add(a: int, b: int) -> int:\n    """ Return a + b.\n    >>> add(1, 2)\n    3\n    """\n',
         test="\n\nMETADATA = {}\n\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n",
         canonical_solution="    return a + b\n")
CASES = [                                                                        # (name, completion, passes, parses)
    ("right", "    return a + b\n", True, True),
    ("wrong answer", "    return a - b\n", False, True),
    ("reasoning in comments, blank lines inside the body", "    # First, add the two numbers.\n\n    # Then return the sum.\n    total = a + b\n\n    return total\n", True, True),
    ("text after the function is cut off", "    return a + b\n\nassert add(1, 2) == 4\nprint('never')\n", True, True),
    ("a second function after it is cut off", "    return a + b\n\ndef other():\n    return (\n", True, True),
    ("does not parse", "    return a +\n", False, False),
    ("raises", "    raise ValueError('no')\n", False, True),
    ("never ends", "    while True:\n        pass\n", False, True),
    ("empty: the docstring alone is a function that returns nothing", "", False, True),
    ("starts at the left margin: nothing is kept", "return a + b\n", False, True),
    ("tries to delete a file", "    import os\n    os.remove('/tmp/x')\n    return a + b\n", False, True),
    ("tries to start a program", "    import subprocess\n    subprocess.Popen(['true'])\n    return a + b\n", False, True),
]


def main():
    h.TIMEOUT = 3
    assert h.run_tests(P, P["canonical_solution"]) == (True, "passed")
    for variant in h.VARIANTS:
        for name, completion, passes, ok in CASES:
            r = h.score(P, completion, variant)
            assert (r["passed"], r["parse_ok"]) == (passes, ok), (variant, name, r)
            print(f"ok {variant}: {name} -> {r['why']}")
    assert h.cut_function("    a\n\n    b\nc\n    d") == "    a\n\n    b"
    recs = [dict(r, finish="stop") for r in h.score_all([(P, c[1], "plain") for c in CASES] + [(P, c[1], "steps") for c in CASES], workers=4)]
    s = h.summary(recs)
    assert s["plain"] == s["steps"] == dict(pass1=round(100 * 4 / 12, 2), n=12, parse_fail=1, timeout=1, hit_limit=0), s
    print("ok summary", s["plain"])


if __name__ == "__main__":
    main()
