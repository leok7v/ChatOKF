#!/usr/bin/env python3
"""A formula goes to a model as a picture and comes back as TeX.

    roundtrip.py DIR render                  the pictures of the corpus
    roundtrip.py DIR read NAME MODEL.ggxf    the model writes the TeX
    roundtrip.py DIR render                  pictures and levels
    roundtrip.py DIR judge NAME MODEL.ggxf   what is different?
    roundtrip.py DIR score                   the tables

Run from the repo root, one model at a time. `render` runs the tests
of MD/MDTests/KaTeXRoundTripTests.swift with KATEX_RT_DIR set. An
answer that does not lay out has no picture, so `judge` skips it.
"""
import collections
import glob
import os
import re
import subprocess
import sys

TOOL = "tmp/pack-build/Build/Products/Release/chatokf"
READ = ("Write this formula as LaTeX. Reply with only the LaTeX code, "
        "with no dollar signs and no explanation.")
LAST = ("Name each difference. Then write one last line with one word: "
        "SAME if nothing is different, or DIFFERENT.")
FRESH = ("The first picture is a formula. The second picture is another "
         "formula. What is different between them? " + LAST)
SAME = ("This picture is a rendering of your LaTeX. What is different "
        "between it and the first picture? " + LAST)
LEVELS = ("exact", "glyphs", "differs")
PAIRS = ["frac:sqrt", "sum:prod", "sup:sub", "plain:quadratic",
         "matrix:pmatrix", "overline:underline", "int:lim",
         "greek:operators"]
FENCES = (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$"))


def ask(model, lines, out, cap):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as o, open(out + ".err", "w") as e:
        subprocess.run([TOOL, model, "--greedy", "-n", str(cap)],
                       input="\n".join(lines) + "\n", text=True,
                       stdout=o, stderr=e, timeout=600)


def names(d):
    return [l.split("\t")[0] for l in open(d + "/corpus.tsv")]


def answer(path):
    text = open(path, errors="replace").read()
    at = text.rfind("ASSISTANT: ")
    text = text[at + 11:] if at >= 0 else ""
    return re.split(r"\[ctx \d+ \|", text)[0].strip()


def tex(path):
    x = re.sub(r"```[a-zA-Z]*", "", answer(path)).strip()
    for a, b in FENCES:
        if x.startswith(a) and x.endswith(b) and len(x) >= len(a + b):
            x = x[len(a):len(x) - len(b)].strip()
    return " ".join(x.split())


def read(d, name, model):
    for n in names(d):
        ask(model, [f"img:{d}/{n}.png {READ}"],
            f"{d}/out-{name}/{n}.txt", 200)


def render(d):
    rows = []
    for path in sorted(glob.glob(d + "/out-*/*.txt")):
        model = os.path.basename(os.path.dirname(path))[4:]
        rows.append("\t".join([model, os.path.basename(path)[:-4],
                               tex(path)]))
    os.makedirs(d, exist_ok=True)
    open(d + "/answers.tsv", "w").write("\n".join(rows) + "\n")
    env = dict(os.environ, TEST_RUNNER_KATEX_RT_DIR=os.path.abspath(d))
    subprocess.run(["xcodebuild", "-project", "ChatOKF.xcodeproj",
                    "-scheme", "ChatOKF", "-destination", "platform=macOS",
                    "-only-testing:MDTests/KaTeXRoundTripTests", "test"],
                   env=env, check=True, stdout=subprocess.DEVNULL)


def judge(d, name, model):
    for n in names(d):
        made = f"{d}/rec-{name}/{n}.png"
        if os.path.exists(made):
            ask(model, [f"img:{d}/{n}.png,{made} {FRESH}"],
                f"{d}/fresh-{name}/{n}.txt", 300)
            ask(model, [f"img:{d}/{n}.png {READ}", f"img:{made} {SAME}"],
                f"{d}/same-{name}/{n}.txt", 400)
    for pair in PAIRS:
        a, b = pair.split(":")
        ask(model, [f"img:{d}/{a}.png,{d}/{b}.png {FRESH}"],
            f"{d}/ctl-{name}/{a}-{b}.txt", 300)


def verdict(text):
    said = re.findall(r"\b(SAME|DIFFERENT)\b", text)
    return said[-1] if said else "none"


def score(d):
    level = {}
    for line in open(d + "/results.tsv"):
        p = line.rstrip("\n").split("\t")
        level[(p[0], p[1])] = p[2]
    models = sorted({k[0] for k in level})
    count = collections.defaultdict(collections.Counter)
    for (model, _), v in level.items():
        count[model][v] += 1
    print("read       exact glyphs differs refused")
    for m in models:
        c = count[m]
        print(f"{m:10}{c['exact']:6}{c['glyphs']:7}{c['differs']:8}"
              f"{c['refused']:8}")
    print("\njudge: per level of the answer, how many the model calls "
          "SAME / DIFFERENT / gives no last word")
    print(f"{'':17}" + "".join(f"{v:>14}" for v in LEVELS))
    for m in models:
        for mode in ("fresh", "same"):
            k = collections.Counter()
            for path in glob.glob(f"{d}/{mode}-{m}/*.txt"):
                was = level.get((m, os.path.basename(path)[:-4]))
                k[(was, verdict(answer(path)))] += 1
            if k:
                cells = "".join(
                    f"{k[(v, 'SAME')]:>6}/{k[(v, 'DIFFERENT')]}"
                    f"/{k[(v, 'none')]:<4}" for v in LEVELS)
                print(f"{m:10} {mode:6}{cells}")
    print("\ncontrols: SAME / DIFFERENT / no last word")
    for m in models:
        k = collections.Counter(
            verdict(answer(p)) for p in glob.glob(f"{d}/ctl-{m}/*.txt"))
        if k:
            print(f"{m:10} {k['SAME']} / {k['DIFFERENT']} / {k['none']}")


if __name__ == "__main__":
    folder, step, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    {"read": read, "render": render, "judge": judge,
     "score": score}[step](folder, *rest)
