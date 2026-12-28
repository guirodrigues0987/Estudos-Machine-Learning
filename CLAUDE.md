# Super Mario Bros Neuroevolution

NEAT agent that learns to play Super Mario Bros. Study project.

## Stack
Python 3.11, `gym-super-mario-bros`, `neat-python`, OpenCV. NumPy stays below 2.0 because `gym` and `nes-py` do not support it.

## Commands
```bash
pip install -r requirements.txt
python mario_evolutivo.py             # opens the emulator window and resumes from the last checkpoint
ruff check . && ruff format --check .
```
There are no automated tests. Training needs a display and takes a long time: do not start it without asking.

## Where things are
- `mario_evolutivo.py`: evaluation, fitness, checkpoints and main loop.
- `config-feedforward`: NEAT settings. Changing the network shape invalidates existing checkpoints.

## Constraints
- It must run on modest hardware.
- Checkpoints are pickle files: never load one from an unknown source and never commit them.

## Working rules
- Everything in the repository is in English: code, comments, docs, commits and PRs. Talk to the owner in informal Brazilian Portuguese.
- Do only what was asked. Suggest extras instead of adding them.
- Run the checks above before saying something is done, and report what you did not test.
- Work on a short branch and ask for approval before committing or pushing.
- Never commit secrets or personal data.
- At the end of a session, update `docs/STATUS.md`: what changed, what failed and the next step. Keep it short and remove what is no longer true.

@docs/STATUS.md
