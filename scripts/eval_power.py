"""How much of the eval's movement is the eval, and how big a gain could it detect?

The question behind this is phase 5's: is fine-tuning worth starting? That cannot be
answered by a number on one run. It needs the noise floor — how many questions change
verdict when NOTHING changes — because anything smaller than that is invisible no matter
how good the training is.

Reads the stored per-question answer files, pairs them up, and reports the discordance a
McNemar comparison would see.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

GOOD = {"cites_gold", "cites_answering"}


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["question"]: r for r in rows}


def good(outcome):
    return outcome in GOOD


def main(paths):
    runs = {}
    for p in paths:
        rows = load(p)
        if len(rows) < 200:
            continue
        runs[Path(p).name] = rows
    names = sorted(runs)
    print(f"{len(names)} full runs\n")
    for n in names:
        c = Counter(r["outcome"] for r in runs[n].values())
        head = sum(v for k, v in c.items() if k in GOOD)
        print(f"  {n}  headline {head}/{len(runs[n])}  " +
              "  ".join(f"{k}={v}" for k, v in sorted(c.items())))

    # Questions every run agrees on, and the ones that move.
    common = set.intersection(*(set(r) for r in runs.values()))
    print(f"\n{len(common)} questions appear in every run")
    verdicts = {q: [good(runs[n][q]["outcome"]) for n in names] for q in common}
    always_good = [q for q, v in verdicts.items() if all(v)]
    always_bad = [q for q, v in verdicts.items() if not any(v)]
    unstable = [q for q, v in verdicts.items() if any(v) and not all(v)]
    print(f"  always right : {len(always_good)}")
    print(f"  always wrong : {len(always_bad)}")
    print(f"  UNSTABLE     : {len(unstable)}  <- the eval's own noise")

    print("\nthe unstable questions (how many runs they pass, of "
          f"{len(names)})")
    for q in sorted(unstable, key=lambda q: sum(verdicts[q])):
        n_good = sum(verdicts[q])
        outs = Counter(runs[n][q]["outcome"] for n in names)
        print(f"  {n_good}/{len(names)}  {q[:72]:72s} {dict(outs)}")

    # Pairwise discordance: what a McNemar test between two runs of the SAME system sees.
    print("\npairwise discordance between runs of the same system")
    disc = []
    for a, b in combinations(names, 2):
        both = [q for q in common]
        b_only = sum(1 for q in both if not good(runs[a][q]["outcome"])
                     and good(runs[b][q]["outcome"]))
        a_only = sum(1 for q in both if good(runs[a][q]["outcome"])
                     and not good(runs[b][q]["outcome"]))
        disc.append(a_only + b_only)
        print(f"  {a[-19:-6]} vs {b[-19:-6]}: {a_only} lost, {b_only} gained, "
              f"{a_only + b_only} discordant")
    mean_disc = sum(disc) / len(disc)
    print(f"\n  mean discordant pairs between identical systems: {mean_disc:.1f}")

    # What could be detected. McNemar with n_d discordant pairs needs the split to be
    # far enough from 50/50. Normal approximation: significant at 0.05 when
    # |b - c| >= 1.96 * sqrt(b + c).
    print("\nwhat an eval of this size could detect")
    print("  a change is visible only if (gained - lost) clears 1.96*sqrt(discordant)")
    n_q = len(common)
    headline = sum(1 for q in common if good(runs[names[-1]][q]["outcome"]))
    errors = n_q - headline
    print(f"  current: {headline}/{n_q} good, {errors} wrong, noise {mean_disc:.1f} "
          f"discordant pairs per comparison")
    for extra_disc in (0, 4, 8):
        nd = mean_disc + extra_disc
        need = 1.96 * math.sqrt(nd)
        print(f"    if an intervention produces {nd:.0f} discordant pairs, the net gain "
              f"must be >= {need:.1f} questions ({100 * need / n_q:.1f} points)")
    print(f"\n  there are only {errors} wrong answers to win, so the largest possible")
    print(f"  net gain is {errors} questions = {100 * errors / n_q:.1f} points.")

    # How many questions would be needed for a given true improvement to be detectable?
    print("\nseeds needed to detect a true improvement, at this error rate")
    rate = errors / n_q
    print(f"  current error rate {rate:.3%}")
    for rel in (0.50, 0.30, 0.20):
        # fixing `rel` of the errors; assume the same symmetric churn per question
        churn = mean_disc / n_q          # discordant pairs per question, from noise alone
        # net gain per question = rate*rel ; discordant per question ~ churn + rate*rel
        # need: n*rate*rel >= 1.96*sqrt(n*(churn + rate*rel))
        g, d = rate * rel, churn + rate * rel
        n_need = (1.96 ** 2) * d / (g ** 2)
        print(f"  fixing {rel:.0%} of remaining errors ({errors * rel:.1f} questions here)"
              f" needs ~{n_need:,.0f} seeds")


if __name__ == "__main__":
    main(sys.argv[1:])
