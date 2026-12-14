# Repository Guidelines

## Project Structure & Module Organization

This Rust 2024 workspace has three packages.

- `uuz` contains the library (`src/lib.rs`) and research CLI (`src/main.rs`). In `src/`, `marisa` coordinates the pipeline, `yukari` plans transitions, `alice` optimizes them, `reimu` renders audio, and `patchouli` manages caches and reports.
- `crates/uuz-saa/` implements feature extraction (`satori`), beat detection (`sakuya`), and structural analysis (`sanae`). Put shared signal processing here.
- `crates/youmu/` provides the two-track mixing CLI.

Offline Python tools live in `scripts/`. The default distilled model is `models/uuz_nkd_student.json`. Keep local audio out of Git and write generated mixes, caches, and reports under the ignored `artifacts/` directory.

## Build, Test, and Development Commands

Run these from the workspace root. Substitute local audio paths for the example filenames.

- `cargo build --release --workspace` builds both CLIs and the libraries.
- `cargo test --workspace` runs all packages’ tests.
- `cargo run --release -p uuz -- analyze-track --audio a.flac` prints track analysis as JSON.
- `cargo run --release -p youmu -- a.flac b.flac --inspect` lists cues and transition candidates without rendering a WAV.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules and functions, `UpperCamelCase` for types, and `SCREAMING_SNAKE_CASE` for constants. Check formatting with `cargo fmt --all --check` and lint with `cargo clippy --workspace --all-targets`. Keep unrelated formatting changes out of your patch.

## Testing Guidelines

Use Rust’s built-in `#[test]` harness. Place unit tests in a nearby `#[cfg(test)]` module and cross-module scenarios in `src/lib.rs`. Name tests after observable behavior. For example, run `cargo test -p uuz-saa trailing_silence_becomes_its_own_section` to check section boundaries.

No minimum coverage percentage is configured. For search changes, verify repeatability with a fixed seed and budget. For rendering changes, check timing and gain across sample rates.

Follow [the evaluation protocol](docs/EVALUATION_PROTOCOL.md). Tune only on the tuning split. Keep holdout results and blind judge scores out of candidate selection.

## Commit & Pull Request Guidelines

With no commit history yet, prefer short imperative subjects such as `Fix downbeat detection in quiet intros`. In pull requests, explain the behavior change, link relevant issues, and list tests run. For benchmark claims, include the manifest, seeds, render budget, and before-and-after results.
