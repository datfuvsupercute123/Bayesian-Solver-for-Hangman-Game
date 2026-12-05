# Bayesian Hangman: code

Compares letter-selection policies that use a posterior over the 4000-word list.

## Run

    pip install -r requirements.txt
    python -m unittest discover -p 'test_*.py' -v   # about 10 seconds
    python run_all.py                               # about 10 minutes, one core

Everything is read from the files in this folder; no edits are needed.
Python 3.9+.

## Web app

    python webapp/app.py          # then open http://127.0.0.1:8000
    python webapp/app.py --port 9000

Watch two agents play the same word, play against one, or compare agents on
many random words. It listens on this computer only and works offline.

## Files

| file | contents |
|---|---|
| `core.py` | posterior, hit probability, reveal entropy, policies, evaluation |
| `run_all.py` | all numbers, tables and figures in the report |
| `test_policies.py` | probability code checked by enumeration; evaluation checked against the environment |
| `webapp/` | local web page to watch and play games |
| `hangman_env.py`, `words.txt`, `development_targets.txt` | provided files, unchanged |
| `test_environment.py`, `example_usage.py` | provided files, unchanged |

## Policies

| name in output | code | rule |
|---|---|---|
| length frequency | `LengthFrequency` | letter in most words of this length; ignores reveals |
| greedy | `PosteriorPolicy(v, "greedy")` | highest hit probability p(c) |
| information gain | `PosteriorPolicy(v, "info")` | highest reveal entropy H(c) |
| lives-aware | `PosteriorPolicy(v, "lives", lam)` | p(c) + lam (l-1)/5 H(c), l = lives left |
| constant bonus | `PosteriorPolicy(v, "hybrid", lam)` | p(c) + lam H(c) |
| entropy tie-break | `PosteriorPolicy(v, "tiebreak")` | highest p(c), ties by H(c) |

A letter that is certainly in the word is always played first. Remaining ties
are alphabetical.

## Where results appear

`python run_all.py` writes `results/summary.txt` (everything printed),
`results/*.csv`, and `../figures/*.pdf`.

| report part | output |
|---|---|
| data overview | `data_lengths.csv`, `data_letters.csv`, `fig_data.pdf` |
| choice of lambda | `tuning.csv` |
| win rate, wrong guesses, paired intervals | `comparison.csv`, `paired.csv`, `paired_wrong.csv`, `fig_results.pdf` |
| word length and difficulty | `by_length.csv`, `neighbours.csv` |
| standard errors| `standard_errors.csv` |
| behaviour and examples | `entropy.csv`, `deviation.csv`, `openings.csv`, `summary.txt`, `fig_behaviour.pdf` |
| word prior sensitivity | `prior.csv` |

## Reproducibility

Seeds: tuning/test split 314; Zipf rank permutations 1000-1019; bootstrap 2024.
Running times vary between machines; all other output is deterministic.
