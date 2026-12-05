"""Dictionary representation, Bayesian policies and exact evaluation.

A policy is an object with `choose(node) -> letter index (0..25)`. A Node holds
only information that is available to a player: the word length, the guessed
letters, the pattern, the remaining lives and the set of dictionary words that
are consistent with that history.

Two ways of running a policy are provided and give identical results:
  * `evaluate`  walks the game tree once and scores every target word (fast);
  * `EnvAgent`  plays through the provided HangmanEnv using observations only.
"""
import string

import numpy as np

ALPHABET = string.ascii_lowercase
BINS = 1 << 10  # position sets of a word with at most 10 letters
_OFFSET = (np.arange(26) * BINS)[:, None]


class LengthGroup:
    """All vocabulary words of one length, in alphabetical order."""

    def __init__(self, words, ids):
        self.words = words
        self.ids = np.asarray(ids)  # indices into the full vocabulary
        self.n = len(words[0])
        # M[c, j] = bit set of the positions of letter c in word j  (Y_c(w))
        self.M = np.zeros((26, len(words)), dtype=np.int64)
        for j, w in enumerate(words):
            for i, ch in enumerate(w):
                self.M[ord(ch) - 97, j] |= 1 << i
        self.letters = np.array(
            [sum(1 << c for c in {ord(ch) - 97 for ch in w}) for w in words],
            dtype=np.int64)


class Vocabulary:
    def __init__(self, words):
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.groups = {}
        for n in sorted({len(w) for w in self.words}):
            ids = [i for i, w in enumerate(self.words) if len(w) == n]
            self.groups[n] = LengthGroup([self.words[i] for i in ids], ids)


class Node:
    __slots__ = ("group", "idx", "guessed", "lives", "pattern")

    def __init__(self, group, idx, guessed, lives, pattern):
        self.group = group      # LengthGroup
        self.idx = idx          # consistent words (positions inside the group)
        self.guessed = guessed  # bit set of guessed letters
        self.lives = lives
        self.pattern = pattern  # tuple: letter index, or -1 if hidden

    def unguessed(self):
        return np.array([not (self.guessed >> c) & 1 for c in range(26)])


def best_letter(allowed, *keys):
    """Lexicographic argmax of `keys` over allowed letters.

    Remaining ties go to the alphabetically first letter.
    Floats are rounded so that mathematically equal scores compare as equal.
    """
    keys = [np.round(np.asarray(k, dtype=float), 12) for k in keys]
    best, best_key = None, None
    for c in range(26):
        if allowed[c]:
            key = tuple(k[c] for k in keys)
            if best is None or key > best_key:
                best, best_key = c, key
    return best


# --------------------------------------------------------------------------
# Posterior predictive quantities
# --------------------------------------------------------------------------
def hit_probability(M, idx, w):
    """p(c) = P(c in W | h) under posterior weights proportional to w[idx]."""
    sub = M[:, idx]
    mass = w[idx]
    total = mass.sum()
    p = (sub > 0) @ mass / total
    certain = (sub > 0).all(axis=1)
    return p, certain


def reveal_entropy(M, idx, w):
    """H(c) = entropy (bits) of the reveal pattern Y_c for all 26 letters."""
    codes = (M[:, idx] + _OFFSET).ravel()
    q = np.bincount(codes, weights=np.tile(w[idx], 26), minlength=26 * BINS)
    q = q.reshape(26, BINS) / w[idx].sum()
    return -(q * np.log2(np.where(q > 0, q, 1.0))).sum(axis=1)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
class LengthFrequency:
    """Non-adaptive: fixed letter order that depends only on the length."""

    def __init__(self, vocab):
        self.counts = {n: (g.M > 0).sum(axis=1) for n, g in vocab.groups.items()}

    def choose(self, node):
        return best_letter(node.unguessed(), self.counts[node.group.n])


class PosteriorPolicy:
    """One-step decision rules on the exact posterior.

    mode = "greedy": maximise the hit probability p(c)
    mode = "tiebreak": as greedy, equal p(c) broken by the larger H(c)
    mode = "info":   maximise the expected information gain H(c)
    mode = "hybrid": maximise p(c) + lam * H(c)
    mode = "lives":  maximise p(c) + lam * (lives - 1) / 5 * H(c)
    A letter that is certain to hit is always played first.
    `weights` is the prior over the vocabulary (default uniform).
    """

    def __init__(self, vocab, mode="greedy", lam=0.0, weights=None):
        assert mode in ("greedy", "tiebreak", "info", "hybrid", "lives")
        self.mode, self.lam = mode, lam
        if weights is None:
            weights = np.ones(len(vocab.words))
        self.w = {n: np.asarray(weights, float)[g.ids]
                  for n, g in vocab.groups.items()}

    def scores(self, node):
        """Score of every letter, with p(c) and the certainty flags."""
        M, w = node.group.M, self.w[node.group.n]
        p, certain = hit_probability(M, node.idx, w)
        if self.mode in ("greedy", "tiebreak"):
            return p, p, certain
        h = reveal_entropy(M, node.idx, w)
        if self.mode == "info":
            return h, p, certain
        lam = self.lam
        if self.mode == "lives":
            lam *= (node.lives - 1) / 5
        return p + lam * h, p, certain

    def choose(self, node):
        score, p, certain = self.scores(node)
        second = p
        if self.mode == "tiebreak":
            second = reveal_entropy(node.group.M, node.idx,
                                    self.w[node.group.n])
        return best_letter(node.unguessed(), certain, score, second)


# --------------------------------------------------------------------------
# Exact evaluation by walking the game tree
# --------------------------------------------------------------------------
def evaluate(vocab, policy, lives, lengths=None, observer=None):
    """Play every vocabulary word as the secret, sharing common histories.

    Returns arrays over the vocabulary: won (bool), wrong guesses, guesses.
    `observer(node, letter)` is called once for every decision node; the number
    of games passing through that node is len(node.idx).
    The policy must be deterministic.
    """
    size = len(vocab.words)
    won = np.zeros(size, dtype=bool)
    wrong = np.zeros(size, dtype=np.int16)
    total = np.zeros(size, dtype=np.int16)
    for n in (lengths or vocab.groups):
        g = vocab.groups[n]
        stack = [Node(g, np.arange(len(g.words)), 0, lives, (-1,) * n)]
        while stack:
            node = stack.pop()
            c = int(policy.choose(node))
            assert not (node.guessed >> c) & 1, "letter guessed twice"
            if observer is not None:
                observer(node, c)
            guessed = node.guessed | (1 << c)
            values = g.M[c, node.idx]
            total[g.ids[node.idx]] += 1
            wrong[g.ids[node.idx]] += values == 0
            for y in np.unique(values):
                child = node.idx[values == y]
                left = node.lives - int(y == 0)
                # A word is solved once all of its letters have been guessed.
                solved = (g.letters[child] & ~guessed) == 0
                won[g.ids[child[solved]]] = True
                child = child[~solved]
                if len(child) and left > 0:
                    pattern = tuple(c if (int(y) >> i) & 1 else node.pattern[i]
                                    for i in range(n))
                    stack.append(Node(g, child, guessed, left, pattern))
    return won, wrong, total


# --------------------------------------------------------------------------
# Playing through the provided environment (observations only)
# --------------------------------------------------------------------------
class EnvAgent:
    def __init__(self, vocab, policy):
        self.vocab, self.policy = vocab, policy

    def act(self, obs):
        pattern, guessed = obs["pattern"], obs["guessed_letters"]
        g = self.vocab.groups[len(pattern)]
        idx = np.array([
            j for j, w in enumerate(g.words)
            if all(a == b if b != "_" else a not in guessed
                   for a, b in zip(w, pattern))], dtype=np.int64)
        node = Node(g, idx, sum(1 << (ord(c) - 97) for c in guessed),
                    obs["remaining_lives"],
                    tuple(-1 if ch == "_" else ord(ch) - 97 for ch in pattern))
        return ALPHABET[self.policy.choose(node)]


def play(env, agent, word):
    obs = env.reset(word=word)
    while not obs["done"]:
        obs, _, _, info = env.step(agent.act(obs))
    return obs["won"], info["incorrect_guesses"], len(obs["guessed_letters"])
