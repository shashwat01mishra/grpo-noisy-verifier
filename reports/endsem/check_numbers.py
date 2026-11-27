#!/usr/bin/env python
"""Number and wording checker for the end-sem report draft (reports/endsem/main.tex).

    experiments/l1/.venv/bin/python reports/endsem/check_numbers.py      (from the repo root)

Every result number in main.tex is written as \\V{shown}{path:line}{match}; LaTeX prints only `shown`.
For each one this script reads that line of that file (or `git:HASH`, or `pdf:path` via pdftotext) and
fails if `match` is not on it, or if `shown` is not `match` rounded to the shown precision. The rules are
the deck's (slides/build_deck.py). It also fails on banned wording, and lists every digit outside \\V
(labels, equation constants, years) for a manual read. Writes reports/endsem/NUMBERS.md.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEX = os.path.join(HERE, "main.tex")

BANNED = [(r"pre-?registered", "blanket 'pre-registered'"), (r"match(es|ed|ing)?\s+(the\s+)?oracle", "'matches Oracle'"),
          (r"\bfirst\b", "'first'"), (r"no one has", "'no one has'"), (r"1\.8\s*(\\times|×|x)", "'1.8×'"),
          (r"\bdelve", "'delve'"), (r"---|—", "em-dash")]
_pdf = {}


def norm(t):
    return t.replace("−", "-").replace("\u2009", " ").replace("\u202f", " ").replace("\u00a0", " ")


def clean_shown(s):
    s = s.replace("\\%", "%").replace("\\,", "").replace("$", "").replace("{", "").replace("}", "")
    return s.replace("--", "–").strip()


def num(t):
    t = norm(t).strip().lstrip("+").rstrip("%").replace(",", "")
    if t.startswith(".") or t.startswith("-."):
        t = t.replace(".", "0.", 1)
    return float(t)


def source_text(src):
    if src.startswith("git:"):
        h = src[4:]
        out = subprocess.run(["git", "-C", ROOT, "show", "-s", "--format=%h %ci", h], capture_output=True,
                             text=True, check=True).stdout
        return out.strip(), f"`git show -s {h}`"
    if src.startswith("pdf:"):
        p = src[4:]
        if p not in _pdf:
            _pdf[p] = subprocess.run(["pdftotext", "-layout", os.path.join(ROOT, p), "-"], capture_output=True,
                                     text=True, check=True).stdout
        return " ".join(_pdf[p].split()), f"`{p}` (pdftotext)"
    path, rng = src.rsplit(":", 1)
    a, b = rng.split("-") if "-" in rng else (rng, rng)
    lines = open(os.path.join(ROOT, path), encoding="utf-8").read().split("\n")
    return " ".join(lines[int(a) - 1:int(b)]), f"`{path}:{rng}`"


def body_text():
    t = open(TEX, encoding="utf-8").read()
    t = re.sub(r"(?<!\\)%.*", "", t)                       # comments
    return t[t.index("\\begin{document}"):]


def main():
    tex = body_text()
    regs = [dict(shown=m.group(1), src=m.group(2), match=m.group(3), line=tex[:m.start()].count("\n"))
            for m in re.finditer(r"\\V\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*)\}\{([^{}]*)\}", tex)]
    regs += [dict(shown=m.group(1), src=m.group(2), match=m.group(3), below=float(m.group(4)))
             for m in re.finditer(r"\\VB\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*)\}\{([^{}]*)\}\{([^{}]*)\}", tex)]
    bad, rows = [], []
    for r in regs:
        text, label = source_text(r["src"])
        hay, m = norm(text), norm(r["match"])
        shown = clean_shown(r["shown"])
        i = hay.find(m)
        sci = re.fullmatch(r"([0-9.]+)\\times\s*10\^(-?[0-9]+)", shown)
        if i < 0:
            bad.append(f"'{r['match']}' not found in {label}")
            check = "NOT FOUND"
        elif "below" in r:
            ok = float(m) < r["below"]
            check = f"{m} < {r['below']:g}" if ok else "BOUND FAILS"
            if not ok:
                bad.append(f"{m} is not below {r['below']:g} ({label})")
        elif sci:
            d = len(sci.group(1).split(".")[1]) if "." in sci.group(1) else 0
            ok = abs(round(float(m) / 10 ** int(sci.group(2)), d) - float(sci.group(1))) < 1e-9
            check = f"scientific, rounded to {d} dp" if ok else "ROUNDING MISMATCH"
            if not ok:
                bad.append(f"shown {shown} is not {r['match']} rounded ({label})")
        elif norm(shown) == m:
            check = "exact"
        else:
            try:
                sh, mv = num(shown), num(r["match"])
                if sh == mv:
                    check = "same value"
                else:
                    d = len(norm(shown).rstrip("%").split(".")[1]) if "." in shown else 0
                    ok = abs(round(abs(mv), d) - abs(sh)) < 1e-9 and (sh < 0) == (mv < 0)
                    check = f"rounded to {d} dp" if ok else "ROUNDING MISMATCH"
                    if not ok:
                        bad.append(f"shown {shown} is not {r['match']} rounded ({label})")
            except (ValueError, IndexError):
                check = "text on line"
        ex = hay[max(0, i - 40): i + len(m) + 40].strip().replace("|", "¦") if i >= 0 else ""
        rows.append(f"| {shown} | {label} | {ex} | {check} |")

    plain = re.sub(r"\\VB\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{[^{}]*\}\{[^{}]*\}\{[^{}]*\}", " ", tex)
    plain = re.sub(r"\\V\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{[^{}]*\}\{[^{}]*\}", " ", plain)
    plain = re.sub(r"\\(label|ref|eqref|cite|citep|citet|includegraphics|bibliography|bibliographystyle)(\[[^\]]*\])?\{[^}]*\}", " ", plain)
    hits = []
    prose = re.sub(r"\\[a-zA-Z]+", " ", plain)
    for pat, name in BANNED:
        for mm in re.finditer(pat, prose, flags=re.I):
            hits.append(f"{name}: ...{prose[max(0, mm.start() - 40):mm.end() + 40].strip()}...")
    for mm in re.finditer(r"\bnovel", prose, flags=re.I):
        sent = prose[max(0, prose.rfind(".", 0, mm.start())):prose.find(".", mm.end())]
        if "we did not find" not in sent.lower():
            hits.append(f"'novel' without 'we did not find': ...{sent.strip()[:120]}...")
    digits = sorted(set(re.findall(r"[0-9][0-9.,]*", plain)), key=lambda x: (len(x), x))

    with open(os.path.join(HERE, "NUMBERS.md"), "w") as f:
        f.write("# NUMBERS: every result number in the report draft and its source\n\n"
                "Generated by `reports/endsem/check_numbers.py` from the `\\V{shown}{source}{match}` macros in "
                "`main.tex`. Each row was checked: the cited line contains `match`, and `shown` equals it or is it "
                "rounded to the shown precision.\n\n| Shown | Source | Source text around the match | Check |\n"
                "|---|---|---|---|\n" + "\n".join(rows) + "\n")
    print(f"numbers: {len(regs)} registered, {len(regs) - len(bad)} verified")
    for b in bad:
        print("  BAD:", b)
    print(f"banned wording: {len(hits)}")
    for h in hits:
        print("  HIT:", h)
    print("digits outside \\V (review by hand):", " ".join(digits))
    sys.exit(1 if bad or hits else 0)


if __name__ == "__main__":
    main()
