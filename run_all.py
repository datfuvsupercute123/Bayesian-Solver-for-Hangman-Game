"""Reproduce every number, table and figure in the report.

    python run_all.py

Inputs : words.txt, development_targets.txt, hangman_env.py (as provided)
Outputs: results/*.csv, results/summary.txt, ../figures/*.pdf
All random choices are seeded.
"""
import csv
import math
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import (ALPHABET, EnvAgent, LengthFrequency, PosteriorPolicy,
                  Vocabulary, evaluate, hit_probability, play)
from hangman_env import HangmanEnv, load_words

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE.parent / "figures"

LIVES = [2, 3, 4, 6, 8]
LAMBDAS = [0.05, 0.1, 0.25, 0.5, 1.0]
SPLIT_SEED = 314
BOOTSTRAP = 10000
PRIOR_REPS = 20
PRIOR_LIVES = [4, 6]
MAX_STEPS = 17                       # horizon of the entropy curves
MAIN = ["length frequency", "greedy", "information gain", "lives-aware"]
STRONG = "lives-aware, lambda=1"
LOG = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


def write_csv(name, header, rows):
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, metadata={"CreationDate": None})
    plt.close(fig)


def paired(a, b):
    """Paired comparison of two win vectors on the same words.

    Returns words won only by a, only by b, the difference in win rate and a
    95% paired bootstrap interval (resampling words with replacement).
    """
    n = len(a)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    # Resampling words is a multinomial draw of the three paired outcomes.
    share = np.array([only_a, only_b, n - only_a - only_b]) / n
    draws = np.random.default_rng(2024).multinomial(n, share, BOOTSTRAP)
    low, high = np.percentile((draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5])
    return only_a, only_b, (only_a - only_b) / n, low, high


def mean_interval(d):
    """Mean of per-word differences with a 95% bootstrap interval."""
    rng = np.random.default_rng(2024)
    means = np.concatenate([
        d[rng.integers(0, len(d), (1000, len(d)))].mean(axis=1)
        for _ in range(BOOTSTRAP // 1000)])
    return (d.mean(), *np.percentile(means, [2.5, 97.5]))


class Trace:
    """Observer: posterior entropy and departures from the greedy choice."""

    def __init__(self):
        self.entropy = np.zeros(MAX_STEPS)  # sum over games of log2|C_t|
        self.decisions = Counter()          # lives -> games x decisions
        self.deviations = Counter()         # lives -> of which p(c) < max
        self.sacrifice = 0.0                # summed max p - p(c)

    def __call__(self, node, c):
        g, k = node.group, len(node.idx)
        t = bin(node.guessed).count("1")
        self.entropy[t] += k * math.log2(k)
        p, _ = hit_probability(g.M, node.idx, np.ones(len(g.words)))
        best = p[node.unguessed()].max()
        self.decisions[node.lives] += k
        if p[c] < best - 1e-12:
            self.deviations[node.lives] += k
            self.sacrifice += k * (best - p[c])
        # Games ending with this guess keep their final entropy afterwards.
        values = g.M[c, node.idx]
        guessed = node.guessed | (1 << c)
        for y in np.unique(values):
            child = node.idx[values == y]
            solved = (g.letters[child] & ~guessed) == 0
            lost = node.lives - int(y == 0) == 0
            if lost:
                self.entropy[t + 1:] += len(child) * math.log2(len(child))


# ----------------------------------------------------------------- sections
def data_overview(vocab, dev):
    words = vocab.words
    say("=== 1. Data overview ===")
    say("words:", len(words), "| unique:", len(set(words)),
        "| sorted:", words == sorted(words),
        "| all a-z:", all(w.isalpha() and w.islower() for w in words))
    say("development targets:", len(dev), "| all in vocabulary:",
        set(dev) <= set(words))
    lengths, dev_len = Counter(map(len, words)), Counter(map(len, dev))
    write_csv("data_lengths.csv", ["length", "vocabulary", "development"],
              [(n, lengths[n], dev_len[n]) for n in sorted(lengths)])
    for n in sorted(lengths):
        say(f"  length {n}: vocabulary {lengths[n]}, development {dev_len[n]}")
    say("mean length: %.2f (development %.2f)" %
        (np.mean([len(w) for w in words]), np.mean([len(w) for w in dev])))
    say("words with a repeated letter: %.1f%%" %
        (100 * np.mean([len(set(w)) < len(w) for w in words])))
    say("entropy of a uniform secret: %.2f bits" % math.log2(len(words)))
    freq = Counter(c for w in words for c in set(w))
    write_csv("data_letters.csv", ["letter", "share_of_words"],
              [(c, k / len(words)) for c, k in freq.most_common()])
    say("most common letters:", ", ".join(
        f"{c} {100 * k / len(words):.1f}%" for c, k in freq.most_common(5)))

    templates = {}
    for w in words:
        for i in range(len(w)):
            templates.setdefault(w[:i] + "_" + w[i + 1:], []).append(w)
    neighbours = {w: set() for w in words}
    for family in templates.values():
        for w in family:
            neighbours[w].update(v for v in family if v != w)
    count = np.array([len(neighbours[w]) for w in words])
    say("words with a one-letter neighbour: %d (%.1f%%)" %
        ((count > 0).sum(), 100 * (count > 0).mean()))
    largest = sorted(templates.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for template, family in largest[:3]:
        say(f"  {template}: {len(family)} words: {' '.join(sorted(family))}")
    odd = ["africa", "roosevelt", "vous", "cher", "http", "gutenberg"]
    say("questionable entries present:",
        " ".join(w for w in odd if w in vocab.index))

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    xs = np.array(sorted(lengths))
    ax[0].bar(xs - 0.2, [100 * lengths[n] / len(words) for n in xs], 0.4,
              label="vocabulary (4000)")
    ax[0].bar(xs + 0.2, [100 * dev_len[n] / len(dev) for n in xs], 0.4,
              label="development (100)")
    ax[0].set(xlabel="word length", ylabel="% of words", ylim=(0, 27))
    ax[0].legend(frameon=False, fontsize=7)
    letters = [c for c, _ in freq.most_common()]
    ax[1].bar(letters, [100 * freq[c] / len(words) for c in letters])
    ax[1].set(xlabel="letter", ylabel="% of words containing it")
    ax[1].tick_params(axis="x", labelsize=7)
    save(fig, "fig_data.pdf")
    return count


def tune(vocab, tune_ids, test_ids):
    say("\n=== 2. Tuning lambda on the tuning half ===")
    runs, rows, chosen = {}, [], {}
    for L in LIVES:  # greedy is the lambda = 0 reference
        won = evaluate(vocab, PosteriorPolicy(vocab, "greedy"), L)[0]
        rows.append(("greedy", L, 0, int(won[tune_ids].sum()),
                     int(won[test_ids].sum())))
        say(f"greedy L={L}: tuning wins {rows[-1][3]}, test wins {rows[-1][4]}")
    for mode in ("lives", "hybrid"):
        for L in LIVES:
            for lam in LAMBDAS:
                out = evaluate(vocab, PosteriorPolicy(vocab, mode, lam), L)
                runs[mode, L, lam] = out
                rows.append((mode, L, lam, int(out[0][tune_ids].sum()),
                             int(out[0][test_ids].sum())))
            wins = [int(runs[mode, L, x][0][tune_ids].sum()) for x in LAMBDAS]
            # index() takes the first maximum, the smallest lambda among ties
            chosen[mode, L] = LAMBDAS[wins.index(max(wins))]
            say(f"{mode:6s} L={L}: tuning wins {wins} -> lambda "
                f"{chosen[mode, L]}")
    write_csv("tuning.csv",
              ["variant", "lives", "lambda", "tune_wins", "test_wins"], rows)
    return runs, chosen


def compare(vocab, runs, chosen, test_ids, dev_ids, neighbour_count):
    say("\n=== 3. Comparison ===")
    policies = {"length frequency": LengthFrequency(vocab),
                "greedy": PosteriorPolicy(vocab, "greedy"),
                "information gain": PosteriorPolicy(vocab, "info"),
                "entropy tie-break": PosteriorPolicy(vocab, "tiebreak")}
    results = {}
    for L in LIVES:
        for name, policy in policies.items():
            results[name, L] = evaluate(vocab, policy, L)
        results["lives-aware", L] = runs["lives", L, chosen["lives", L]]
        results["constant bonus", L] = runs["hybrid", L, chosen["hybrid", L]]

    rows, pairs, wrong_rows = [], [], []
    for L in LIVES:
        for name in MAIN + ["constant bonus", "entropy tie-break"]:
            won, wrong, total = results[name, L]
            rows.append((L, name, int(won[test_ids].sum()),
                         round(won[test_ids].mean(), 5),
                         round(wrong[test_ids].mean(), 3),
                         round(total[test_ids].mean(), 3),
                         int(won[dev_ids].sum()),
                         round(wrong[dev_ids].mean(), 3)))
            say(*rows[-1])
    write_csv("comparison.csv", ["lives", "policy", "test_wins", "test_rate",
                                 "test_wrong", "test_guesses", "dev_wins",
                                 "dev_wrong"], rows)

    say("\nPaired comparisons (only A, only B, difference, 95% bootstrap CI)")
    versus = [("information gain", "greedy"), ("lives-aware", "greedy"),
              ("constant bonus", "greedy"), ("entropy tie-break", "greedy"),
              ("lives-aware", "entropy tie-break"),
              ("lives-aware", "constant bonus")]
    for subset, ids in (("test", test_ids), ("dev", dev_ids)):
        for L in LIVES:
            for a, b in versus:
                x, y, d, lo, hi = paired(results[a, L][0][ids],
                                         results[b, L][0][ids])
                pairs.append((subset, L, a, b, x, y, d, lo, hi))
                say(f"  {subset:4s} L={L} {a} vs {b}: +{x} -{y} "
                    f"diff {100 * d:+.2f} pp [{100 * lo:+.2f}, "
                    f"{100 * hi:+.2f}]")
                m, mlo, mhi = mean_interval(
                    (results[a, L][1][ids] - results[b, L][1][ids]
                     ).astype(float))
                wrong_rows.append((subset, L, a, b, m, mlo, mhi))
                say(f"       wrong guesses per game {m:+.4f} "
                    f"[{mlo:+.4f}, {mhi:+.4f}]")
    write_csv("paired.csv", ["subset", "lives", "policy_a", "policy_b",
                             "only_a", "only_b", "difference", "ci_low",
                             "ci_high"], pairs)

    write_csv("paired_wrong.csv", ["subset", "lives", "policy_a", "policy_b",
                                   "difference", "ci_low", "ci_high"],
              wrong_rows)

    say("\n=== 4. Word length and difficulty (test half) ===")
    in_test = np.zeros(len(vocab.words), bool)
    in_test[test_ids] = True
    by_len = []
    for L in (2, 4, 6):
        for n, g in vocab.groups.items():
            ids = g.ids[in_test[g.ids]]
            v = [int(results[k, L][0][ids].sum()) for k in MAIN]
            w = [round(float(results[k, L][1][ids].mean()), 3) for k in MAIN]
            by_len.append((L, n, len(ids), *v, *w))
            say(f"  L={L} length {n:2d} ({len(ids)} words): wins {v} "
                f"wrong {w}")
    write_csv("by_length.csv", ["lives", "length", "words",
                                *[f"wins {k}" for k in MAIN],
                                *[f"wrong {k}" for k in MAIN]], by_len)
    rows = []
    for label, lo, hi in [("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4),
                          ("5+", 5, 99)]:
        ids = test_ids[(neighbour_count[test_ids] >= lo)
                       & (neighbour_count[test_ids] <= hi)]
        for L in (4, 6):
            v = [round(float(results[k, L][0][ids].mean()), 4) for k in MAIN]
            rows.append((label, L, len(ids), *v))
            say(f"  neighbours {label:3s} ({len(ids)} words) L={L}: {v}")
    write_csv("neighbours.csv", ["neighbours", "lives", "words", *MAIN], rows)
    return policies, results


def interpretation(vocab, policies, chosen, results, test_ids):
    say("\n=== 5. Interpretation (all 4000 words) ===")
    size = len(vocab.words)
    traces = {}
    for L in (4, 6):
        agents = dict(policies)
        agents["lives-aware"] = PosteriorPolicy(vocab, "lives",
                                                chosen["lives", L])
        # The largest grid value shows what a lives-dependent bonus can do.
        agents[STRONG] = PosteriorPolicy(vocab, "lives", LAMBDAS[-1])
        for name, policy in agents.items():
            traces[name, L] = Trace()
            evaluate(vocab, policy, L, observer=traces[name, L])

    say("Mean posterior entropy (bits) after t guesses, L=6")
    rows = []
    for name in MAIN:
        curve = traces[name, 6].entropy / size
        rows.append((name, *np.round(curve, 4)))
        say(f"  {name:17s}", " ".join(f"{v:.2f}" for v in curve[:11]))
    write_csv("entropy.csv", ["policy", *range(MAX_STEPS)], rows)

    say("\nDecisions with a lower hit probability than the greedy choice")
    rows = []
    for L in (4, 6):
        for name in ("information gain", "lives-aware", STRONG):
            tr = traces[name, L]
            total = sum(tr.decisions.values())
            dev = sum(tr.deviations.values())
            say(f"  L={L} {name}: {dev} of {total} decisions "
                f"({100 * dev / total:.2f}%), mean hit probability given up "
                f"{tr.sacrifice / max(dev, 1):.3f}")
            for lives in sorted(tr.decisions):
                share = tr.deviations[lives] / tr.decisions[lives]
                rows.append((L, name, lives, share))
                say(f"      lives left {lives}: {100 * share:.1f}%")
    write_csv("deviation.csv", ["budget", "policy", "lives_left", "share"],
              rows)

    say("\nOpening letters at L=6 (letter, hit probability)")
    rows = []
    for n, g in vocab.groups.items():
        line = [n]
        for name in ("greedy", "information gain", "lives-aware"):
            policy = (PosteriorPolicy(vocab, "lives", chosen["lives", 6])
                      if name == "lives-aware" else policies[name])
            obs = {"pattern": "_" * n, "guessed_letters": (),
                   "remaining_lives": 6}
            letter = EnvAgent(vocab, policy).act(obs)
            share = (g.M[ALPHABET.index(letter)] > 0).mean()
            line += [letter, round(float(share), 3)]
        rows.append(line)
        say("  ", *line)
    write_csv("openings.csv", ["length", "greedy", "p", "information", "p",
                               "lives_aware", "p"], rows)

    # Examples: shortest games on test words where the two policies disagree.
    L = 4
    lam = chosen["lives", L]
    new, base = results["lives-aware", L], results["greedy", L]
    for title, mask in (("lives-aware wins, greedy loses",
                         new[0] & ~base[0]),
                        ("greedy wins, lives-aware loses",
                         base[0] & ~new[0])):
        ids = [i for i in test_ids if mask[i]]
        if not ids:
            continue
        i = min(ids, key=lambda j: (new[2][j] + base[2][j], vocab.words[j]))
        word = vocab.words[i]
        say(f"\nExample ({title}), L={L}, secret '{word}'")
        group = vocab.groups[len(word)]
        for name, policy in (("greedy", policies["greedy"]),
                             ("lives-aware",
                              PosteriorPolicy(vocab, "lives", lam))):
            agent = EnvAgent(vocab, policy)
            env = HangmanEnv(words=vocab.words, max_mistakes=L)
            obs = env.reset(word=word)
            say(f"  {name}")
            while not obs["done"]:
                cand = [w for w in group.words if all(
                    a == b if b != "_" else a not in obs["guessed_letters"]
                    for a, b in zip(w, obs["pattern"]))]
                c = agent.act(obs)
                p = np.mean([c in w for w in cand])
                cells = Counter(tuple(x == c for x in w) for w in cand)
                h = sum(k / len(cand) * math.log2(len(cand) / k)
                        for k in cells.values())
                obs, _, _, _ = env.step(c)
                listing = (" [" + " ".join(cand) + "]"
                           if len(cand) <= 12 else "")
                say(f"    |C|={len(cand):4d} guess {c} p={p:.3f} H={h:.3f} -> "
                    f"{obs['pattern']} lives {obs['remaining_lives']}"
                    f"{listing}")
            say("    result:", "win" if obs["won"] else "loss")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for name, style in zip(MAIN, [":", "-", "--", "-."]):
        ax[0].plot(range(MAX_STEPS), traces[name, 6].entropy / size, style,
                   label=name)
    ax[0].set(xlabel="guesses made", ylabel="mean entropy of $W$ (bits)",
              xlim=(2, 10), ylim=(0, 4.2),
              title="(a) posterior concentration, $L=6$")
    ax[0].legend(frameon=False, fontsize=7)
    for offset, name, color in ((-0.2, "information gain", "C2"),
                                (0.2, STRONG, "C3")):
        tr = traces[name, 6]
        xs = sorted(tr.decisions)
        ax[1].bar([x + offset for x in xs],
                  [100 * tr.deviations[x] / tr.decisions[x] for x in xs], 0.4,
                  label=name.replace("lambda", r"$\lambda$"), color=color)
    ax[1].set(xlabel="lives remaining", ylabel="% of decisions",
              title="(b) departures from greedy, $L=6$")
    ax[1].set_ylim(0, 24)
    ax[1].legend(frameon=False, fontsize=7)
    save(fig, "fig_behaviour.pdf")


def figure_results(results, test_ids):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for name, style in zip(MAIN, [":o", "-s", "--^", "-.D"]):
        ax[0].plot(LIVES, [results[name, L][0][test_ids].mean()
                           for L in LIVES], style, ms=3, label=name)
    ax[0].set(xlabel="lives $L$", ylabel="win rate",
              title="(a) win rate, test words")
    ax[0].legend(frameon=False, fontsize=7)
    for offset, name, color in [(-0.12, "information gain", "C2"),
                                (-0.04, "lives-aware", "C3"),
                                (0.04, "constant bonus", "C4"),
                                (0.12, "entropy tie-break", "C5")]:
        stats = [paired(results[name, L][0][test_ids],
                        results["greedy", L][0][test_ids]) for L in LIVES]
        y = np.array([100 * s[2] for s in stats])
        err = [y - [100 * s[3] for s in stats],
               [100 * s[4] for s in stats] - y]
        ax[1].errorbar(np.array(LIVES) + offset, y, yerr=err, fmt="o", ms=3,
                       capsize=2, label=name, color=color)
    ax[1].axhline(0, color="grey", lw=0.7)
    ax[1].set(xlabel="lives $L$", ylabel="percentage points",
              title="(b) difference from greedy, 95% CI", ylim=(-1.9, 3.3))
    ax[1].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    save(fig, "fig_results.pdf")


def prior_sensitivity(vocab, chosen, results, test_ids):
    say("\n=== 6. Sensitivity: Zipf word prior ===")
    size = len(vocab.words)
    names = ["greedy", "information gain", "lives-aware"]
    values = {}
    for rep in range(PRIOR_REPS):
        ranks = np.random.default_rng(1000 + rep).permutation(size) + 1
        truth = 1.0 / ranks
        share = truth[test_ids] / truth[test_ids].sum()
        for L in PRIOR_LIVES:
            for name in names:
                mode = {"greedy": "greedy", "information gain": "info",
                        "lives-aware": "lives"}[name]
                matched = PosteriorPolicy(vocab, mode,
                                          chosen["lives", L], truth)
                for prior, won in (
                        ("uniform", results[name, L][0]),
                        ("matched", evaluate(vocab, matched, L)[0])):
                    values.setdefault((L, name, prior), []).append(
                        float(share[won[test_ids]].sum()))
    rows = []
    for (L, name, prior), v in values.items():
        rows.append((L, name, prior, np.mean(v), np.std(v, ddof=1)))
        say(f"  L={L} {name:17s} {prior:8s} prior: {np.mean(v):.4f} "
            f"(sd {np.std(v, ddof=1):.4f})")
    for L in PRIOR_LIVES:
        for prior in ("uniform", "matched"):
            for name in names[1:]:
                d = 100 * (np.array(values[L, name, prior])
                           - values[L, "greedy", prior])
                say(f"  L={L} {prior} prior, {name} minus greedy: mean "
                    f"{d.mean():+.2f} pp, positive in {(d > 0).sum()} of "
                    f"{len(d)}")
        for name in names:
            d = 100 * (np.array(values[L, name, "matched"])
                       - values[L, name, "uniform"])
            say(f"  L={L} {name}: matched minus uniform, min {d.min():+.2f} "
                f"max {d.max():+.2f} pp")
    write_csv("prior.csv", ["lives", "policy", "prior", "mean", "sd"], rows)


def running_time(vocab, chosen):
    say("\n=== 7. Running time: all 4000 games at L=6 ===")
    for name, policy in (
            ("greedy", PosteriorPolicy(vocab, "greedy")),
            ("information gain", PosteriorPolicy(vocab, "info")),
            ("lives-aware", PosteriorPolicy(vocab, "lives",
                                            chosen["lives", 6]))):
        start = time.time()
        evaluate(vocab, policy, 6)
        say(f"  {name}: {time.time() - start:.1f} s")


def verify(vocab, chosen, results, test_ids):
    """Replay through the provided environment, using observations only."""
    say("\n=== 8. Verification through HangmanEnv (test words, L=4) ===")
    L = 4
    env = HangmanEnv(words=vocab.words, max_mistakes=L)
    for name, mode in (("greedy", "greedy"), ("information gain", "info"),
                       ("lives-aware", "lives")):
        agent = EnvAgent(vocab, PosteriorPolicy(vocab, mode,
                                                chosen["lives", L]))
        out = [play(env, agent, vocab.words[i]) for i in test_ids]
        same = all(
            tuple(int(results[name, L][k][i]) for k in range(3))
            == tuple(map(int, o)) for i, o in zip(test_ids, out))
        say(f"  {name}: {sum(o[0] for o in out)} wins; identical to tree "
            f"evaluation: {same}")
        assert same


def main():
    start = time.time()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    vocab = Vocabulary(load_words(HERE / "words.txt"))
    dev = (HERE / "development_targets.txt").read_text().split()
    dev_ids = np.array([vocab.index[w] for w in dev])
    order = np.random.default_rng(SPLIT_SEED).permutation(len(vocab.words))
    half = len(vocab.words) // 2
    tune_ids, test_ids = np.sort(order[:half]), np.sort(order[half:])

    neighbour_count = data_overview(vocab, dev)
    say("development targets in the tuning half:",
        int(np.isin(dev_ids, tune_ids).sum()))
    runs, chosen = tune(vocab, tune_ids, test_ids)
    policies, results = compare(vocab, runs, chosen, test_ids, dev_ids,
                                neighbour_count)
    figure_results(results, test_ids)
    interpretation(vocab, policies, chosen, results, test_ids)
    prior_sensitivity(vocab, chosen, results, test_ids)
    running_time(vocab, chosen)
    verify(vocab, chosen, results, test_ids)
    say(f"\nTotal run time: {(time.time() - start) / 60:.1f} minutes")
    (RESULTS / "summary.txt").write_text("\n".join(LOG) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
