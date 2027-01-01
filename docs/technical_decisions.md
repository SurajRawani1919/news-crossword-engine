# News crossword engine: decisions and results

**In short:** on three unseen days, the trained creator came closer to the 5–6 target than the same creator untrained. It learned to set the right average difficulty. It did not learn to make scores steadier.

## Key choices

- **The LLM writes; code decides.** Claude Opus 5.6 proposes answers and clues. Python checks that each answer is printed in a dated article, and a backtracking search builds the grid.
- **The creator predicts, then chooses.** A four-weight logistic regression estimates each persona's chance on each word, and a local search picks the grid and clue levels predicted to land nearest 5.5. After each round the creator refits it, adjusts the share of headline answers, and lets an LLM revise at most five clue-writing lessons.
- **A test solver tries each clue from headlines alone**, which measures how hard it is for someone who did not read the story.
- **The player is Claude Haiku 5.5**, cheap enough to replay. It receives only the grid shape, the clues and right/wrong replies.

## What I rejected

- **An LLM filling the grid:** it cannot guarantee crossings; a search can.
- **Training a neural network:** five rounds are far too little data.
- **Random word choice, or changing the players between rounds:** neither could show that the creator learned.
- **My own first version.** Its losses over five rounds were 0.92, 2.25, 2.92, 2.25 and 2.92: no improvement. Replays showed why. One persona could score anywhere from 2 to 8 on the same puzzle, and my nine-input model predicted unseen rounds worse than a constant. Using only those training days (24–28 December), I gave the player more thinking effort, cut the model to four inputs and played three games per round. I then restarted from zero on different days. The first version had also made puzzles for the final days; I replaced them, and their scores played no part in the redesign.

## Did it improve?

Loss is the mean of (words solved − 5.5)². Lower is better; 0.25 is the best possible.

| Round | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Loss | 2.69 | 0.69 | 2.03 | 1.14 | 1.58 |
| Mean words solved | 6.9 | 5.7 | 6.4 | 5.1 | 6.0 |

Rounds 2–5 all beat round 1, but there is no steady trend, and each day's news differs. The fairer test gives both creators the same three unseen days, with four puzzles per day and three games per persona:

| Creator | Loss | Scores of 5 or 6 | Mean solved |
|---|---|---|---|
| Untrained | 3.12 | 32 of 108 | 6.45 |
| Trained | 1.99 | 53 of 108 | 5.48 |

The trained creator was better on each day, but three days is a small sample. The gain came from fixing puzzles that were too easy; scores spread almost as widely as before.

**Submitted puzzles** (first play, sports / entertainment / current affairs): 7/6/4, 6/5/5 and 7/8/5. Five of nine scores hit the target.

**What the creator learned:** own-topic words are easier; clues the test solver cracks are easier for everyone; "hard" clues really are harder; vague clues lead to wrong guesses, not enjoyable difficulty.

## Where the player is unlike a person

- It knows far more than a casual fan, so off-topic clues are often too easy for it.
- It never tires, misremembers what it read, or enjoys a clue. Solve counts cannot show that a puzzle is fun.
- It varies between identical games and is sensitive to prompt wording, so a rerun will not repeat these numbers.
- Its test solver shares its model family, so the creator is tuned to this player. I have not tested it on people.
