"""Answer extraction and equivalence for MATH and GSM8K."""
import re
import signal
from functools import lru_cache


def last_boxed(text):
    """Contents of the last \\boxed{...} in text, or None."""
    i = text.rfind("\\boxed")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0 or text[i + 6:j].strip():
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def extract_math(text):
    """Final answer of a solution: the last box; the 'final answer is' line only when there is no box
    (Minerva-style answers). A box inside that line ("is $\\boxed{6}$") is the box, not the line."""
    box = last_boxed(text)
    if box is not None:
        return box
    m = re.findall(r"[Tt]he final answer is:?\s*(.*?)(?:\. I hope|\n|$)", text, flags=re.S)
    if not m:
        return None
    return m[-1].strip().rstrip(".").strip() or None


def normalize(a):
    if a is None:
        return None
    a = a.strip().replace("\n", "")
    for s in ("\\(", "\\)", "\\[", "\\]"):        # inline/display math wrappers
        a = a.replace(s, "")
    a = a.strip()
    if a.startswith("\\boxed"):
        a = last_boxed(a) or a
    a = re.sub(r"(?<!\\)\\ ", "", a)               # "\ " is a space; in "\\ " it ends a matrix row
    for s in ("\\!", "\\,", "\\;", "\\left", "\\right", "^\\circ", "^{\\circ}", "\\$", "$",
              "\\%", "%", "\\displaystyle"):
        a = a.replace(s, "")
    a = a.replace("{,}", ",").replace("dfrac", "frac").replace("tfrac", "frac").replace("\\dots", "\\ldots")
    # units and labels in \text{...}: drop them when there is other content, else keep the words
    a = re.sub(r"[, ]*\\(?:text|mbox|textbf|mathrm)\s*\{\s*,?\s*(?:and|or)\s*\}", ",", a)   # "19 \text{ and } 43" is a list
    no_text = re.sub(r"\\(text|mbox|textbf|mathrm)\s*\{[^}]*\}(\^\{?\d\}?)?", "", a)      # with the power: "\text{ cm}^2"
    a = no_text if no_text.strip(" .,") else re.sub(r"\\(text|mbox|textbf|mathrm)\s*\{([^}]*)\}", r"\2", a)
    a = re.sub(r"[\^_]\{\}|\\frac\{\}\{\}", "", a)     # left by "12^{\text{th}}", "\frac{\text{m}}{\text{s}}"
    # drop spaces, except between letters: "a\cdot b" must not become the command "\cdotb"
    a = re.sub(r"(?<![a-zA-Z]) +| +(?![a-zA-Z])", "", a).rstrip(".")
    if len(a.split("=")[0]) <= 2 and "=" in a:      # "x=5" -> "5"
        a = a.split("=", 1)[1]
    a = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", a)
    a = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", a)
    a = re.sub(r"\\frac\{([^{}]+)\}(\d)", r"\\frac{\1}{\2}", a)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", a):   # 1,000 -> 1000
        a = a.replace(",", "")
    m = re.fullmatch(r"(-?[0-9A-Z.]+)_\{?\d+\}?", a)       # base subscript: "506_{7}" -> "506"; the problem fixes the base
    if m:
        a = m.group(1)
    if re.fullmatch(r"-?\d+/\d+", a):                    # 1/2 -> \frac{1}{2}
        n, d = a.lstrip("-").split("/")
        a = ("-" if a.startswith("-") else "") + f"\\frac{{{n}}}{{{d}}}"
    m = re.fullmatch(r"(-?)(\d+)\\frac\{(\d+)\}\{(\d+)\}", a)
    if m and int(m[3]) < int(m[4]):                      # mixed number: 6\frac{1}{2} -> \frac{13}{2}, not 6 * 1/2
        a = f"{m[1]}\\frac{{{int(m[2]) * int(m[4]) + int(m[3])}}}{{{m[4]}}}"
    a = a.replace("\\pi(", "\\pi\\cdot(")              # sympy reads \pi(...) as a function call
    if a.startswith("."):
        a = "0" + a
    return a or None


def _top_level_split(a):
    parts, depth, cur = [], 0, ""
    for ch in a:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + [cur]


def _matrix(a):
    """Rows of entries of a LaTeX matrix, or None."""
    m = re.fullmatch(r"\\begin\{([pbvBV]?matrix)\}(.*)\\end\{\1\}", a)
    return m and [row.split("&") for row in re.sub(r"\\\\$", "", m[2]).split("\\\\")]


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


@lru_cache(maxsize=None)
def _parse(a):
    from sympy.parsing.latex import parse_latex
    try:
        return parse_latex(a, strict=True)   # strict: fail unless the whole string parses; else "2,-3,3" is 2
    except _Timeout:
        raise
    except Exception:
        return None


def _sympy_equal(a, b):
    import sympy
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, 2.0)
    try:
        x, y = _parse(a), _parse(b)
        if x is None or y is None or x.has(sympy.oo, sympy.zoo, sympy.nan) or y.has(sympy.oo, sympy.zoo, sympy.nan):
            return False          # simplify is not defined on infinities: its verdict changes with the hash seed
        return bool(sympy.simplify(x - y) == 0)
    except (_Timeout, Exception):
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@lru_cache(maxsize=None)
def equiv(a, b):
    """Are two normalised answers the same? String match, then tuples/lists element-wise,
    then a symbolic check with a 2 s limit."""
    if not a or not b:       # None, or an empty item of a list such as "1,"
        return False
    if a == b:
        return True
    ma, mb = _matrix(a), _matrix(b)
    if ma and mb:
        return [len(r) for r in ma] == [len(r) for r in mb] and all(
            equiv(normalize(x), normalize(y)) for r, s in zip(ma, mb) for x, y in zip(r, s))
    brackets = lambda s: (s[0], s[-1]) if s[0] in "([" and s[-1] in ")]" else None
    if brackets(a) and brackets(a) == brackets(b):
        pa, pb = _top_level_split(a[1:-1]), _top_level_split(b[1:-1])
        if len(pa) == len(pb) and len(pa) > 1:
            return all(equiv(x, y) for x, y in zip(pa, pb))
    pa, pb = _top_level_split(a), _top_level_split(b)
    if len(pa) > 1 and len(pa) == len(pb) and not brackets(a):   # unordered list "1,-2"
        rest = list(pb)
        for x in pa:
            hit = next((y for y in rest if equiv(x, y)), None)
            if hit is None:
                return False
            rest.remove(hit)
        return True
    return _sympy_equal(a, b)


def vote(answers):
    """Group answers by equivalence. Returns (majority answer, indices that gave it)."""
    groups = []
    for i, a in enumerate(answers):
        if a is None:
            continue
        for g in groups:
            if equiv(g[0], a):
                g[1].append(i)
                break
        else:
            groups.append((a, [i]))
    if not groups:
        return None, []
    return max(groups, key=lambda g: len(g[1]))


def gsm_number(text):
    """Final number of a GSM8K solution as a float, or None."""
    m = re.findall(r"answer is[^\d\-]*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", text)
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None
