"""Local web app that simulates and visualises the Hangman agents.

    python app.py                 then open http://127.0.0.1:8000
    python app.py --port 9000

Uses the standard library for the server and the project code for the agents.
The server listens on this computer only. Games are played through the provided
HangmanEnv, and agents see observations only.
"""
import argparse
import json
import math
import random
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

import numpy as np

from core import (ALPHABET, LengthFrequency, Node, PosteriorPolicy, Vocabulary,
                  hit_probability, reveal_entropy)
from hangman_env import HangmanEnv, load_words

AGENTS = {
    "greedy": "Greedy",
    "lives": "Lives-aware",
    "info": "Information gain",
    "hybrid": "Constant bonus",
    "tiebreak": "Entropy tie-break",
    "frequency": "Length frequency",
}
DEFAULT_LAMBDA = 0.05   # the value tuned for the lives-aware rule in the report
MAX_BATCH = 2000
MAX_GAMES = 50

VOCAB = Vocabulary(load_words(CODE / "words.txt"))
DEV = (CODE / "development_targets.txt").read_text(encoding="utf-8").split()
FREQUENCY = LengthFrequency(VOCAB)
GAMES = OrderedDict()   # game id -> list of boards
LOCK = threading.Lock()  # GAMES is shared between request threads


class UserError(Exception):
    """A request that cannot be carried out; the message is shown in the page."""


def node_from_obs(obs):
    """Everything an agent knows, built from an environment observation."""
    pattern, guessed = obs["pattern"], obs["guessed_letters"]
    group = VOCAB.groups[len(pattern)]
    idx = np.array([
        j for j, w in enumerate(group.words)
        if all(a == b if b != "_" else a not in guessed
               for a, b in zip(w, pattern))], dtype=np.int64)
    return Node(group, idx, sum(1 << (ord(c) - 97) for c in guessed),
                obs["remaining_lives"],
                tuple(-1 if ch == "_" else ord(ch) - 97 for ch in pattern))


def make_policy(name, lam):
    """Return choose(node) -> letter index for an agent."""
    if name == "frequency":
        return FREQUENCY.choose
    if name in AGENTS:
        return PosteriorPolicy(VOCAB, name, lam).choose
    raise UserError(f"unknown agent: {name}")


class Board:
    """One player (an agent or the human) working on the secret word."""

    def __init__(self, agent, secret, lives, lam):
        self.agent, self.lam = agent, lam
        self.env = HangmanEnv(words=VOCAB.words, max_mistakes=lives)
        self.obs = self.env.reset(word=secret)
        self.history = []
        self.secret = None  # filled in by the environment when the game ends
        self.analyse()

    def analyse(self):
        """Posterior quantities for the current position."""
        node = node_from_obs(self.obs)
        k = len(node.idx)
        done = self.obs["done"]
        info = {
            "candidates": k,
            "entropy": math.log2(k),
            "words": [node.group.words[j] for j in node.idx[:60]],
            "p": None, "h": None, "score": None, "next": None,
            "scoreName": None,
        }
        if not done:
            unit = np.ones(len(node.group.words))
            p, _ = hit_probability(node.group.M, node.idx, unit)
            h = reveal_entropy(node.group.M, node.idx, unit)
            info["p"], info["h"] = p.tolist(), h.tolist()
            # The human player gets the greedy suggestion as a hint.
            name = "greedy" if self.agent == "human" else self.agent
            info["next"] = ALPHABET[make_policy(name, self.lam)(node)]
            if name in ("hybrid", "lives"):
                weight = self.lam
                if name == "lives":
                    weight *= (node.lives - 1) / 5
                info["score"] = (p + weight * h).tolist()
                info["scoreName"] = f"p + {weight:.3g}·H"
            elif name == "frequency":
                counts = FREQUENCY.counts[node.group.n]
                info["score"] = (counts / len(node.group.words)).tolist()
                info["scoreName"] = "share of all words of this length"
        self.analysis = info

    def step(self, letter=None):
        if self.obs["done"]:
            return
        if self.agent == "human":
            if letter is None:
                raise UserError("choose a letter")
        else:
            letter = self.analysis["next"]
        if (not isinstance(letter, str) or len(letter) != 1
                or letter not in ALPHABET):
            raise UserError("a guess must be one letter a-z")
        if letter in self.obs["guessed_letters"]:
            raise UserError("that letter was already guessed")
        before = self.analysis
        c = ALPHABET.index(letter)
        self.obs, _, done, info = self.env.step(letter)
        self.history.append({
            "letter": letter, "hit": info["hit"], "p": before["p"][c],
            "candidates": before["candidates"], "entropy": before["entropy"],
            "pattern": self.obs["pattern"],
            "lives": self.obs["remaining_lives"],
        })
        if done:
            self.secret = info["secret_word"]
        self.analyse()

    def state(self):
        return {
            "agent": self.agent,
            "label": "You" if self.agent == "human" else AGENTS[self.agent],
            "pattern": self.obs["pattern"],
            "guessed": list(self.obs["guessed_letters"]),
            "lives": self.obs["remaining_lives"],
            "maxLives": self.env.max_mistakes,
            "done": self.obs["done"], "won": self.obs["won"],
            "secret": self.secret, "history": self.history,
            "analysis": self.analysis,
        }


# --------------------------------------------------------------------- input
def read_int(data, key, low, high, default):
    try:
        value = int(data.get(key, default))
    except (TypeError, ValueError):
        raise UserError(f"{key} must be a whole number")
    if not low <= value <= high:
        raise UserError(f"{key} must be between {low} and {high}")
    return value


def read_lambda(data):
    try:
        lam = float(data.get("lambda", DEFAULT_LAMBDA))
    except (TypeError, ValueError):
        raise UserError("lambda must be a number")
    if not 0 <= lam <= 10:
        raise UserError("lambda must be between 0 and 10")
    return lam


def read_agents(data, allow_human):
    agents = data.get("agents")
    if not isinstance(agents, list) or not agents or len(agents) > len(AGENTS):
        raise UserError("select at least one agent")
    for a in agents:
        if a not in AGENTS and not (allow_human and a == "human"):
            raise UserError(f"unknown agent: {a}")
    return agents


# ----------------------------------------------------------------------- API
def new_game(data):
    lives = read_int(data, "lives", 1, 10, 6)
    agents = read_agents(data, allow_human=True)[:2]
    lam = read_lambda(data)
    source = data.get("source", "random")
    rng = random.SystemRandom()
    if source == "typed":
        secret = str(data.get("word", "")).strip().lower()
        if secret not in VOCAB.index:
            raise UserError(f"'{secret}' is not in the 4000-word vocabulary")
    elif source == "dev":
        secret = rng.choice(DEV)
    else:
        length = read_int(data, "length", 0, 10, 0)
        if length and length not in VOCAB.groups:
            raise UserError("word length must be 4 to 10")
        pool = VOCAB.groups[length].words if length else VOCAB.words
        secret = rng.choice(pool)
    boards = [Board(a, secret, lives, lam) for a in agents]
    game_id = uuid.uuid4().hex
    GAMES[game_id] = boards
    while len(GAMES) > MAX_GAMES:
        GAMES.popitem(last=False)
    return {"game": game_id, "boards": [b.state() for b in boards]}


def step_game(data):
    boards = GAMES.get(str(data.get("game")))
    if boards is None:
        raise UserError("this game has expired; start a new one")
    letter = data.get("letter")
    if any(b.agent == "human" for b in boards):
        # An opponent moves only when the human moves.
        human = next(b for b in boards if b.agent == "human")
        if not human.obs["done"]:
            human.step(letter)
        for b in boards:
            if b.agent != "human":
                b.step()
                # Once the human is finished, opponents play to the end.
                while human.obs["done"] and not b.obs["done"]:
                    b.step()
    else:
        for b in boards:
            b.step()
    return {"game": data["game"], "boards": [b.state() for b in boards]}


def run_batch(data):
    """Play the same random secrets with several agents."""
    lives = read_int(data, "lives", 1, 10, 6)
    n = read_int(data, "games", 10, MAX_BATCH, 200)
    seed = read_int(data, "seed", 0, 10 ** 9, 1)
    agents = read_agents(data, allow_human=False)
    lam = read_lambda(data)
    secrets = random.Random(seed).choices(VOCAB.words, k=n)
    env = HangmanEnv(words=VOCAB.words, max_mistakes=lives)
    results, outcomes = [], {}
    for name in agents:
        policy = make_policy(name, lam)
        memo = {}  # history -> letter, shared between games
        wins, mistakes = [], [0] * (lives + 1)
        by_length = {}
        start = time.time()
        for secret in secrets:
            obs = env.reset(word=secret)
            while not obs["done"]:
                key = (obs["pattern"], obs["guessed_letters"],
                       obs["remaining_lives"])
                c = memo.get(key)
                if c is None:
                    c = memo[key] = policy(node_from_obs(obs))
                obs, _, _, info = env.step(ALPHABET[c])
            wins.append(bool(obs["won"]))
            mistakes[info["incorrect_guesses"]] += 1
            tally = by_length.setdefault(len(secret), [0, 0])
            tally[0] += bool(obs["won"])
            tally[1] += 1
        outcomes[name] = wins
        results.append({
            "agent": name, "label": AGENTS[name], "wins": sum(wins),
            "games": n, "mistakes": mistakes,
            "meanMistakes": sum(i * v for i, v in enumerate(mistakes)) / n,
            "byLength": {k: v for k, v in sorted(by_length.items())},
            "seconds": round(time.time() - start, 1),
        })
    paired = []
    base = agents[0]
    for other in agents[1:]:
        pairs = list(zip(outcomes[other], outcomes[base]))
        paired.append({
            "agent": AGENTS[other], "base": AGENTS[base],
            "onlyAgent": sum(a and not b for a, b in pairs),
            "onlyBase": sum(b and not a for a, b in pairs),
        })
    lost = [w for i, w in enumerate(secrets) if not outcomes[base][i]]
    return {"results": results, "paired": paired,
            "lost": list(dict.fromkeys(lost))[:40],
            "lostAgent": AGENTS[base]}


ROUTES = {"/api/new": new_game, "/api/step": step_game, "/api/batch": run_batch}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local_host(self):
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.local_host():
            return self.send(403, {"error": "local access only"})
        if self.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(),
                             "text/html")
        if self.path == "/api/info":
            return self.send(200, {
                "agents": AGENTS, "words": VOCAB.words,
                "lambda": DEFAULT_LAMBDA})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        # Requiring JSON stops other web pages from posting here silently.
        kind = self.headers.get("Content-Type", "")
        if not self.local_host() or not kind.startswith("application/json"):
            return self.send(403, {"error": "local access only"})
        route = ROUTES.get(self.path)
        if route is None:
            return self.send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 10_000:
                raise UserError("request too large")
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise UserError("invalid request")
            with LOCK:
                result = route(data)
            self.send(200, result)
        except (UserError, json.JSONDecodeError) as error:
            self.send(400, {"error": str(error)})
        except Exception as error:  # report it instead of dropping the request
            self.log_error("%r", error)
            self.send(500, {"error": f"server error: {error!r}"})

    def log_message(self, *args):
        pass  # keep the terminal quiet


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
