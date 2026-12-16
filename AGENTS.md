# Repository guidelines

## Layout

This Rust 2024 workspace has three packages:

- `uuz` (root): the library and the research CLI. In `src/`, `yukari` builds cue points, plans and rule-based planners. `alice` holds the search methods, objectives and student model. `reimu` decodes, mixes, renders and measures. `sakuya` aligns beats and stretches tempo. `patchouli` handles caches, corpora and reports. `marisa` is the library entry point that `youmu` uses.
- `crates/uuz-saa/`: signal analysis. `satori` extracts features, `sakuya` finds tempo and beats, and `sanae` finds sections. Put shared signal processing here. `src/satori` and `src/sanae` only re-export it.
- `crates/youmu/`: the two-track mixing CLI.

Python tools are in `scripts/`. Student models are in `models/`: `uuz_nkd_student_v7.json` for v7 (default in `youmu`) and `uuz_nkd_student.json` for v6 (default in `paper-bench`). Both load by path relative to the working directory, so run programs from the workspace root.

Keep audio out of Git. `.gitignore` covers FLAC but not MP3 or WAV. Write mixes, caches and reports under the ignored `artifacts/` directory.

## Commands

The build needs a C++ compiler and libclang. The Python tools need NumPy.

```bash
cargo build --release --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets
python3 -m unittest discover -s scripts -p 'test_*.py'

cargo run --release -p youmu -- a.flac b.flac --inspect      # Cues and plans, no WAV
cargo run --release -p uuz -- analyze-track --audio a.flac   # Analysis as JSON
cargo run --release -p uuz -- stage0                         # Search-space census, about a minute
```

`uuz --help` lists the options. Running `uuz` with no command starts a full benchmark.

## Code style

- Four-space indentation, `snake_case` functions and modules, `UpperCamelCase` types, `SCREAMING_SNAKE_CASE` constants.
- Keep unrelated formatting changes out of a patch.
- Reject invalid plans with a reason. Do not repair them silently.

## Versions

Cached results and student models are only valid for the code that made them. When behavior changes, also change the matching constant:

| Change | Constant |
| --- | --- |
| Analysis output | `ANALYSIS_VERSION` in `src/reimu/renderer.rs` |
| Rendered audio | `RENDERER_VERSION` in `src/reimu/renderer.rs` |
| Render measurements | `METRICS_VERSION` in `src/reimu/renderer.rs` |
| Objective | The matching `FITNESS_*_VERSION` in `src/alice/fitness.rs` |

A new `ANALYSIS_VERSION` makes the v7 student fail to load until it is retrained. The v6 student is not checked, so retrain it as well.

## Tests

Use Rust's `#[test]`. Put unit tests in a `#[cfg(test)]` module in the same file, and tests across modules in `src/lib.rs`. Name them after behavior, for example `trailing_silence_becomes_its_own_section`.

- For search changes, check that the same seed and budget give the same result.
- For rendering changes, check timing and gain at more than one sample rate.

## Experiments

Follow [the evaluation protocol](docs/EVALUATION_PROTOCOL.md):

- Choose settings on tuning pairs only. Never use holdout scores, Eval v2 scores or listener answers to choose a candidate, weight or model.
- Keep each artist in one split. The tools check names in joint credits, but not aliases.
- Pass `--out` to `distill_nkd_surrogate.py`. Without it, the script overwrites the checked-in model.

## Documentation

State each fact in one place and link to it: results in [the research log](docs/RESEARCH_LOG.md), what they support in [the evidence ledger](docs/PAPER_EVIDENCE_LEDGER.md), and rules and metrics in [the protocol](docs/EVALUATION_PROTOCOL.md). Copy numbers from a report, not from another document. Code comments refer to sections 2.4, 2.5 and 3 of `docs/UUZ-Research-Direction.md`, so keep those numbers.

## Commits and pull requests

Use short imperative subjects, such as `Align phrase cues to measured beat grids`. In a pull request, explain the change in behavior, link issues and list the tests you ran. For benchmark claims, include the manifest hash, seeds, render budget, and results before and after.
