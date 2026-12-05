"""Standard errors of the test-set results (run after run_all.py).

Win rate: binomial SE sqrt(p(1-p)/n) over the n = 2000 test words.
Mean wrong / total guesses: SD / sqrt(n) over the test words.
(The Zipf table uses SD / sqrt(20) over 20 rankings; see results/prior.csv.)
"""
import csv
import numpy as np
from run_all import (HERE, RESULTS, LIVES, SPLIT_SEED, Vocabulary, load_words,
                     LengthFrequency, PosteriorPolicy, evaluate)

vocab = Vocabulary(load_words(HERE / "words.txt"))
order = np.random.default_rng(SPLIT_SEED).permutation(len(vocab.words))
half = len(vocab.words) // 2
test = np.sort(order[half:])
n = len(test)

tuning = list(csv.DictReader(open(RESULTS / "tuning.csv")))
def chosen(mode, L):
    rows = [r for r in tuning if r["variant"] == mode and int(r["lives"]) == L]
    best = max(int(r["tune_wins"]) for r in rows)
    return min(float(r["lambda"]) for r in rows if int(r["tune_wins"]) == best)

out = []
for L in LIVES:
    pol = {"length frequency": LengthFrequency(vocab),
           "greedy": PosteriorPolicy(vocab, "greedy"),
           "information gain": PosteriorPolicy(vocab, "info"),
           "lives-aware": PosteriorPolicy(vocab, "lives", chosen("lives", L)),
           "constant bonus": PosteriorPolicy(vocab, "hybrid", chosen("hybrid", L)),
           "entropy tie-break": PosteriorPolicy(vocab, "tiebreak")}
    for name, p in pol.items():
        won, wrong, total = evaluate(vocab, p, L)
        w = won[test].astype(float)
        rate = w.mean()
        out.append((L, name, round(rate, 4), round(np.sqrt(rate*(1-rate)/n), 4),
                    round(wrong[test].mean(), 3),
                    round(wrong[test].std(ddof=1)/np.sqrt(n), 3),
                    round(total[test].mean(), 2),
                    round(total[test].std(ddof=1)/np.sqrt(n), 3)))
with open(RESULTS / "standard_errors.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["lives", "policy", "win_rate", "win_se", "wrong", "wrong_se",
                 "guesses", "guesses_se"])
    wr.writerows(out)
for r in out: print(*r)
