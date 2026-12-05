"""Demonstrate the environment without implementing a Bayesian or greedy solver."""
import random
from pathlib import Path
from hangman_env import HangmanEnv, load_words


def play_random_game(env, seed=0):
    rng = random.Random(seed)
    obs = env.reset()
    while not obs["done"]:
        available = [letter for letter in "abcdefghijklmnopqrstuvwxyz"
                     if letter not in obs["guessed_letters"]]
        guess = rng.choice(available)
        obs, reward, done, info = env.step(guess)
        print(f"guess={guess}  pattern={obs['pattern']}  lives={obs['remaining_lives']}")
    print("Outcome:", "win" if obs["won"] else "loss", "secret:", info["secret_word"])


if __name__ == "__main__":
    print("Candidate words:", len(load_words()))
    print("Example: a random policy, NOT a suggested baseline")
    play_random_game(HangmanEnv(seed=0))
