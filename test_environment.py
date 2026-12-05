"""Run with: python -m unittest discover -p 'test_*.py' -v"""
import unittest
from hangman_env import HangmanEnv, load_words


class TestHangman(unittest.TestCase):
    def test_dictionary(self):
        words = load_words()
        self.assertEqual(len(words), 4000)
        self.assertEqual(len(set(words)), len(words))

    def test_repeated_letters_reveal_all_occurrences(self):
        env = HangmanEnv(words=["banana"], seed=7)
        obs = env.reset()
        self.assertEqual(obs["pattern"], "______")
        obs, reward, done, info = env.step("a")
        self.assertEqual(obs["pattern"], "_a_a_a")
        self.assertEqual(obs["remaining_lives"], 6)
        self.assertNotIn("secret_word", info)
        obs, *_ = env.step("n")
        obs, reward, done, info = env.step("b")
        self.assertTrue(done)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["secret_word"], "banana")

    def test_loss_and_invalid_guess(self):
        env = HangmanEnv(words=["pear"], max_mistakes=2)
        env.reset()
        with self.assertRaises(ValueError):
            env.step("AB")
        env.step("z")
        with self.assertRaises(ValueError):
            env.step("z")
        obs, reward, done, info = env.step("x")
        self.assertTrue(done)
        self.assertFalse(obs["won"])
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["secret_word"], "pear")

    def test_seed(self):
        a = HangmanEnv(words=["pear", "apple"], seed=5)
        b = HangmanEnv(words=["pear", "apple"], seed=5)
        for _ in range(5):
            a.reset()
            b.reset()
            self.assertEqual(a._secret, b._secret)  # unit-test access only


if __name__ == "__main__":
    unittest.main()
