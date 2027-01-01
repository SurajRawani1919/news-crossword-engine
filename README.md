# News crossword engine that learns

Two agents. The **creator** turns one day's news into a 9×9 crossword with exactly 8 connected words. The **player** solves it as three fixed personas. After each round the creator changes itself, using only how the players did, so that each persona ends up solving 5 or 6 of the 8 words.

- The final puzzles: [data/final](data/final)
- What each round changed: [logs/improvement_log.json](logs/improvement_log.json)
- Scores, including a comparison with an untrained creator: [docs/results.md](docs/results.md)
- Choices, rejected ideas and limits, on one page: [docs/technical_decisions.md](docs/technical_decisions.md)

## Run it

You need Python 3.11 or later and access to Claude, either way:

- **Claude Code CLI, signed in** (default, no API key). This is what produced the saved results.
- **Anthropic API key.** Copy `.env.example` to `.env`, set `LLM_PROVIDER=anthropic_api` and `LLM_API_KEY`. This path is written against the official SDK but has not been run against the live API.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux, macOS
pip install -r requirements.txt

python main.py train --rounds 5   # all five rounds, no input needed
python main.py evaluate --puzzles 3   # three unseen days, ending yesterday
python main.py control            # trained against untrained creator, same days
python main.py validate           # check_puzzle.py on every puzzle
python main.py report             # rewrites docs/results.md
pytest -v
```

This repository already contains a finished run, so `train` and `evaluate` report the saved results. To run from scratch use `python main.py train --rounds 5 --fresh`, which moves the old run to `data/archive`. `--submission-date YYYY-MM-DD` fixes the dates: the final puzzles use the three days before it. Training uses five earlier days, with a five-day gap in between (19–23 December for a 1 January submission), because those gap days were used while designing the system. A stopped run continues where it left off.

`python main.py rollback 3` restores the strategy saved after round 3.

In the saved run, collecting news and training took 34 minutes and $9.77 of Claude usage at list prices. The three final puzzles took 6 minutes and $5.59, and the comparison cost $5.87.

## How it works

```mermaid
flowchart TD
    A[Publishers' daily archives] --> B[Edition: about 45 dated, de-duplicated articles]
    B --> C[LLM proposes 42 answers<br/>Python checks each is printed in its article]
    C --> D[LLM writes easy, medium and hard clues<br/>second LLM pass checks them against the article]
    D --> T[Test solver tries every clue<br/>from headlines alone]
    T --> E[Backtracking and local search<br/>choose grid and clue levels]
    M[Learned player model<br/>and clue lessons] --> D
    M --> E
    E --> F[Validated puzzle]
    F -->|shape and clues only| G[Sports fan]
    F -->|shape and clues only| H[Entertainment fan]
    F -->|shape and clues only| I[Current affairs fan]
    G & H & I --> J[Record of every guess]
    J --> K[Refit model, revise lessons]
    K --> M
```

| Folder | Job |
|---|---|
| `app/news` | Read daily archives, verify dates, remove duplicates, sort by category |
| `app/creator` | Choose answers, write and check clues, build and rank grids |
| `app/player` | Personas, what each has read, the guessing loop, the answer checker |
| `app/learning` | Analyse plays, fit the player model, update and save the strategy |
| `app/validation` | Independent grid checks, export format, bridge to `check_puzzle.py` |
| `app/orchestration` | Training, final run, control experiment, report |
| `app/llm`, `prompts` | Model providers, JSON validation, prompt text |
| `config` | Fixed settings and personas, plus `creator_strategy.json`, which only the program writes |

### News

Articles come from the public archive sitemaps of [Hindustan Times](https://www.hindustantimes.com) and [The New Indian Express](https://www.newindianexpress.com). They list what was published on each day, so past days can be fetched again. The fetcher obeys `robots.txt`, sends one request at a time to each site with a pause in between, backs off when asked to, and accepts an article only if its own timestamp falls on the requested day in India. If a day has too little news the run stops; it never uses another day.

Full article text belongs to the publishers, so it is kept out of Git. `data/news_index` lists every article used, with its link.

### Words and clues

The LLM suggests answers and must quote the sentence each one comes from. Python then rejects anything that is not 3 to 9 letters, not printed in the article, not backed by a real quote, or a repeat of another answer. Each surviving answer gets three clues of different difficulty. A separate pass scores them for grounding, clarity, ambiguity and relevance, and weak ones are dropped.

A test solver then tries each remaining clue five times, seeing only the day's headlines, the clue and the answer's length. How often it succeeds tells the creator how open the clue is to someone who did not read the story. The test solver belongs to the creator and never sees the players' results.

### Grid

Filling the grid is a [constraint satisfaction problem](https://en.wikipedia.org/wiki/Constraint_satisfaction_problem). [Backtracking](https://en.wikipedia.org/wiki/Backtracking) with random restarts places eight words so that letters agree and no two words touch except where they cross. A local search then swaps one to three words at a time, over 3,000 steps, keeping whatever brings the predicted scores closer to target. A second validator, written separately, checks the result.

### Players

| Persona | Reads in full | Stops after |
|---|---|---|
| Sports fan | Sports | 3 misses in a row |
| Entertainment fan | Films, music, celebrities | 4 misses in a row |
| Current affairs fan | Politics, business, tech | 6 misses in a row |

Everyone sees every headline. A player picks the clue it is surest of, makes one guess, and is told right or wrong. Correct letters appear in the crossing words. The player object is given only the grid shape, the clues and a yes/no function, so it has no route to the answers. Every request is stateless, and a hash of the player's prompts, model and settings is logged each round and checked before the final run.

### Learning

The creator keeps a small [logistic regression](https://en.wikipedia.org/wiki/Logistic_regression) that estimates the chance that a given persona solves a given word. It has four weights: a base rate, whether the topic is the persona's own, how often the test solver got the clue (for other personas' topics), and how hard the clue is. It starts out knowing nothing: every word is assumed to be solved 5.5 times in 8.

In training each persona plays each puzzle three times, with no memory between games, so that luck counts for less.

After each round:

1. The model is refitted on every play so far.
2. The share of headline words requested moves by 0.1 if puzzles are running hard or easy, within limits.
3. An LLM reads the wrong guesses and revises a list of at most five clue-writing lessons. If a round goes much worse than an earlier one, the earlier lessons come back.
4. The new strategy is saved with a version number, and the next puzzle uses it.

The measure is the mean of (words solved − 5.5)² over the personas. The best possible value is 0.25.

## Tests

`pytest` covers news dates and duplicates, answer rules, clue leaks, grid rules on 40 random layouts, numbering, miss limits, answer isolation, model fitting, rollback, resuming after a crash, and a full five-round run. **The tests use a simulated LLM and made-up news.** They show that the parts fit together, not that the creator learns. The evidence for learning is the real run in `docs/results.md`.

## Output format

Files follow `sample_puzzle.json` exactly. Two details:

- `politics`, `business` and `tech` are exported as `current_affairs`, because the checker accepts only four topics.
- A player's attempts end when it gives up, because the checker rejects any later attempt. Words never tried are listed in the improvement log.

## Known limits and next steps

- LLM replies vary, so a fresh run gives different puzzles. The grid search is seeded, and every intermediate file is saved.
- Five rounds cover only 40 grid words, so the model knows little about which words are hard. More days would help more than more games.
- The player and the test solver use the same model family, so the test solver is a better guide to this player than it would be to people.
- Both sources are Indian and in English. A third source would protect against a site change.
- The three clue levels are the LLM's own judgement. Real solve times would calibrate them better.

## Background reading

[Crosswords](https://en.wikipedia.org/wiki/Crossword) · [Multi-agent systems](https://en.wikipedia.org/wiki/Multi-agent_system) · [Breadth-first search](https://en.wikipedia.org/wiki/Breadth-first_search) and [depth-first search](https://en.wikipedia.org/wiki/Depth-first_search), used for the two connectivity checks · [Newton's method](https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization), used to fit the model · [Pydantic](https://docs.pydantic.dev/) · [HTTPX](https://www.python-httpx.org/) · [Anthropic API](https://platform.claude.com/docs/) · [pytest](https://docs.pytest.org/)
