# Repository Guidelines

## Project Structure & Module Organization
The Stackelberg forest game primitives live in `src/forest_game.py`, with helper enums, dataclasses, and transition logic shared across solvers. Algorithm implementations are grouped under `src/solvers/` (dynamic programming trees, mixed strategies, infinite horizon, EPF). Plotting utilities reside in `src/visualizer.py`. Place new solver variants alongside peers and keep exports in `src/__init__.py` tidy. Tests mirror this layout in `tests/`, e.g. `tests/test_dp_epf.py` or `tests/test_forest_game.py`. Use `tests/mixed_test.py` for reusable fixtures and `quick_start.ipynb` for exploratory analysis or screenshots; keep notebooks lightweight.

## Build, Test, and Development Commands
- `python3 -m venv .venv && source .venv/bin/activate` - create an isolated environment.
- `pip install -r requirements.txt` - install solver, plotting, and notebook dependencies.
- `python -m pytest tests` - run the full test suite; use `-k pattern` to scope runs.
- `python tests/test_runner.py` - reproduce the 2x2 mixed-strategy walkthrough and visualize the EPF.

## Coding Style & Naming Conventions
Follow PEP 8 with 4-space indents, `snake_case` functions, and `PascalCase` classes. Maintain type hints and dataclass usage for game state, and prefer pure functions for transitions and payoff calculations. When adding enums or actions, mirror existing naming (e.g., `Action.UP`). Document non-obvious math with concise docstrings.

## Testing Guidelines
Write PyTest cases next to related modules (`tests/test_<solver>.py`) and name tests after the behavior under scrutiny. Assert both leader and follower payoffs where applicable, and pin stochastic logic with deterministic seeds. Update `tests/test_runner.py` when payoff frontiers or optimal policies change to keep visual regressions in check.

## Commit & Pull Request Guidelines
Keep commit messages short, imperative, and scoped (`add infinite horizon solver`, `update epf frontier plot`). Each PR should summarize the scenario touched (grid size, solver module, visualization), link any issues, attach updated figures if visuals shift, and confirm that `python -m pytest tests` passes before review.

## Visualization & Experimentation
Use `src/visualizer.py` functions from notebooks or scripts to plot trajectories and Pareto frontiers. Keep figures reproducible by capturing the random seed and parameter set in the PR description. Store large datasets outside the repository and gate optional plotting dependencies behind feature checks when possible.
