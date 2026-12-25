# scikit-rom 2.1.0: the optional `ROM` class

This replaces the earlier draft. It records what was decided and built.

## Rules

- `ROM` is optional. It sits on top of scikit-rom, and nothing depends on it.
- The folder layout, the `Problem` class, the existing workflow, the existing examples and Studio do not change.
- Linear and nonlinear problems are used in the same way.
- The user chooses the problem type. It is never guessed.
- There is no `fit()`: each step is its own call.

## Added

- `src/skrom/easy.py`: `ROM` and `ValidationReport`.
- `examples/teaching/`: three heated bars (steady, time-dependent, nonlinear) and one notebook.
- One documentation page and a short README section.

## Fixed in the existing code

- ECM crashed when it ran out of candidate points or stalled. It now finishes, and warns if it stops early.
- Loading a second problem folder in one session could use the first folder's `domain.py`, `params.py`, ...
- Moving to another problem folder in the same session now gives a warning, because the first problem stays active.

## Not included

Several separate fields, greedy sampling, saving and loading a model, and any Studio change.
