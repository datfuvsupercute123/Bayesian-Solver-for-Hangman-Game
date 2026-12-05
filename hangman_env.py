"""A simple Hangman evaluation environment. Standard library only.

The agent must only use the observation returned by reset() or step().
The candidate dictionary is public; the secret chosen for a game is not.
"""
from __future__ import annotations
import random
from pathlib import Path

DEFAULT_WORDS = Path(__file__).with_name("words.txt")


def load_words(path=DEFAULT_WORDS):
    words = [w.strip() for w in Path(path).read_text(encoding="utf-8").splitlines() if w.strip()]
    if not words or len(set(words)) != len(words):
        raise ValueError("Word list must be nonempty and contain no duplicates")
    if any(not (w.isascii() and w.isalpha() and w.islower()) for w in words):
        raise ValueError("Word list must contain only lowercase a-z words")
    return words


class HangmanEnv:
    def __init__(self, words=None, *, max_mistakes=6, seed=42):
        self.words = tuple(words) if words is not None else tuple(load_words())
        if not self.words:
            raise ValueError("At least one candidate word is required")
        if max_mistakes < 1:
            raise ValueError("max_mistakes must be positive")
        self.max_mistakes = int(max_mistakes)
        self._rng = random.Random(seed)
        self._secret = None
        self._guessed = set()
        self._mistakes = 0
        self._done = True
        self._won = False

    def reset(self, *, word=None):
        """Start a game. `word` is optional and useful for deterministic tests."""
        if word is not None and word not in self.words:
            raise ValueError("Secret word must be in the candidate vocabulary")
        self._secret = word if word is not None else self._rng.choice(self.words)
        self._guessed = set()
        self._mistakes = 0
        self._done = False
        self._won = False
        return self._observation()

    def _observation(self):
        pattern = "".join(ch if ch in self._guessed else "_" for ch in self._secret)
        return {
            "pattern": pattern,
            "guessed_letters": tuple(sorted(self._guessed)),
            "remaining_lives": self.max_mistakes - self._mistakes,
            "done": self._done,
            "won": self._won if self._done else None,
        }

    def step(self, letter):
        """Return (observation, reward, done, info). reward=1 win, -1 lose, else 0."""
        if self._done:
            raise RuntimeError("Game is over; call reset()")
        if not isinstance(letter, str) or len(letter) != 1 or letter not in "abcdefghijklmnopqrstuvwxyz":
            raise ValueError("Action must be a single lowercase English letter")
        if letter in self._guessed:
            raise ValueError("Letter was already guessed")
        self._guessed.add(letter)
        hit = letter in self._secret
        if not hit:
            self._mistakes += 1
        if all(c in self._guessed for c in self._secret):
            self._done = True
            self._won = True
        elif self._mistakes >= self.max_mistakes:
            self._done = True
        reward = 1.0 if self._won else (-1.0 if self._done else 0.0)
        info = {"hit": hit, "incorrect_guesses": self._mistakes}
        # The secret may be revealed only after a game has ended.
        if self._done:
            info["secret_word"] = self._secret
        return self._observation(), reward, self._done, info
