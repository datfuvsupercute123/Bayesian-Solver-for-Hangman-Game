"""Checks of the probability code and the evaluation.

    python -m unittest discover -p 'test_*.py' -v
"""
import math
import random
import unittest
from collections import Counter

import numpy as np

from core import (EnvAgent, PosteriorPolicy, Vocabulary, evaluate,
                  hit_probability, play, reveal_entropy)
from hangman_env import HangmanEnv, load_words

VOCAB = Vocabulary(load_words())


class TestPosterior(unittest.TestCase):
    def test_hit_probability_and_entropy_by_enumeration(self):
        rng = random.Random(0)
        for n, g in VOCAB.groups.items():
            idx = np.array(sorted(rng.sample(range(len(g.words)), 40)))
            w = np.array([rng.randint(1, 9) for _ in g.words], float)
            p, _ = hit_probability(g.M, idx, w)
            h = reveal_entropy(g.M, idx, w)
            total = w[idx].sum()
            for c, letter in enumerate("abcdefghijklmnopqrstuvwxyz"):
                cells = Counter()
                for j in idx:
                    pattern = tuple(ch == letter for ch in g.words[j])
                    cells[pattern] += w[j] / total
                miss = cells[(False,) * n]
                self.assertAlmostEqual(p[c], 1 - miss, places=12)
                self.assertAlmostEqual(
                    h[c], -sum(q * math.log2(q) for q in cells.values()),
                    places=10)

    def test_lives_aware_is_greedy_on_the_last_life(self):
        greedy = evaluate(VOCAB, PosteriorPolicy(VOCAB, "greedy"), 1)
        aware = evaluate(VOCAB, PosteriorPolicy(VOCAB, "lives", 0.5), 1)
        for a, b in zip(greedy, aware):
            np.testing.assert_array_equal(a, b)


class TestEvaluation(unittest.TestCase):
    def test_tree_walk_equals_environment(self):
        policy = PosteriorPolicy(VOCAB, "lives", 0.25)
        won, wrong, total = evaluate(VOCAB, policy, 4)
        agent = EnvAgent(VOCAB, policy)
        env = HangmanEnv(words=VOCAB.words, max_mistakes=4)
        for i in random.Random(1).sample(range(len(VOCAB.words)), 200):
            self.assertEqual(play(env, agent, VOCAB.words[i]),
                             (bool(won[i]), wrong[i], total[i]))


if __name__ == "__main__":
    unittest.main()
