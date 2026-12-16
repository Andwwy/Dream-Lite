"""Checks of dreamlite/answers.py (answer extraction and equivalence). No model, no GPU.

  python tests/test_answers.py
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from dreamlite.answers import equiv, extract_math, normalize, vote

eq = lambda a, b: equiv(normalize(a), normalize(b))

# 1. the last box is the answer, also when the "final answer is" line holds or precedes it
assert extract_math("so $x=6$. The final answer is $\\boxed{6}$.") == "6"
assert extract_math("The final answer is:\n\\[\n\\boxed{5}\n\\]") == "5"
assert extract_math("Thus, the final answer is \\(\\boxed{\\text{odd}}\\).") == "\\text{odd}"
# without a box (Minerva prompt) the line is the answer; an empty line is no answer, never ":"
assert extract_math("Final Answer: The final answer is $3$. I hope it is correct.") == "$3$"
assert extract_math("The final answer is:\n5") == "5"
assert extract_math("The final answer is:") is None
assert extract_math("no answer here") is None
print("ok 1: extraction")

# 2. lists with different numbers of items are different answers (parse_latex used to stop at the first comma)
for a, b in [("2,-3,3", "2"), ("1", "1,2,10"), ("14{,}904", "14{,}916"), ("A,C,E", "A,D"), ("-8,1,1", "-8,1"),
             ("3+", "3"), ("\\frac{3}{5}", "\\frac{3}{5},\\frac{117}{125}")]:
    assert not eq(a, b), (a, b)
assert eq("1,-2", "-2,1") and eq("(1,2)", "(1, 2)")
print("ok 2: list lengths")

# 3. same answer, different notation
for a, b in [("a\\cdot b", "ab"), ("14{,}904", "14904"), ("\\(\\boxed{2}\\)", "2"), ("\\frac{\\cos x}{\\sin x}", "\\cot x"),
             ("506_{7}", "506_7"), ("76_{10}", "76"), ("12^{\\mathrm{th}}", "12"),
             ("\\frac{3}{4} \\frac{\\text{dollars}}{\\text{soda}}", "\\frac34"), ("\\pi r^2", "r^2\\pi")]:
    assert eq(a, b), (a, b)
print("ok 3: notation")

# 4. an empty list item is no answer, not an IndexError
assert not eq("1,", "1") and not eq("1,", "2,1") and not equiv("", "")
assert vote(["1,", "1", "1"]) == ("1", [1, 2])
print("ok 4: empty items")
