# Evidence ledger

What each result supports, what it does not, and how to identify the files behind it. Use this when you write a claim. Full tables are in the [research log](RESEARCH_LOG.md), and terms are defined in the [evaluation protocol](EVALUATION_PROTOCOL.md).

**Every real-music result here is recorded, not reproducible from this repository.** The reports, manifests, datasets and audio stay on the machine that ran them, under the ignored `artifacts/` directory. To cite a number, keep its report and check the report's hash first.

## Status of each result

| Result | Status | Supports | Does not support |
| --- | --- | --- | --- |
| Size of the synthetic search space | **Reproduced** 16 December 2026 | 12 synthetic pairs have 1,349 to 39,493 distinct transitions each, and all spaces contain both baseline plans | Anything about quality or real music |
| Size of the real search space | Recorded, before the phrase-cue correction | 16 pairs, mean about 79,000 candidates, reduced to 2,188 | Other genres, or the current analyzer |
| Failures of objectives v1 and v2 | Recorded, synthetic audio | Optimizing a flawed score can make other measurements worse | A general theory of proxy failure |
| v3 to v6 benchmarks | Recorded, before the correction | On these 16 pairs, search with rendered feedback scored higher on Eval v1 or v2 than the single-plan methods | Listener preference, the current code, or an unseen holdout. The pairs were in use while objectives and judge were revised |
| `uuz_nkd_heo` is the best method | Recorded, same limits | It had the highest average Eval v2 score at *B* = 4, 8 and 16 | A clear lead over random search at *B* = 4, where random scored higher on the holdout half |
| v6 student | Recorded, after the correction | Leave-one-pair-out Spearman 0.499 and top-4 regret 0.0192 for predicting J6 | Predicting quality |
| v7 student | Recorded, after the correction | Spearman 0.549 and top-4 regret 0.0149 for predicting J7, in seven artist groups | Predicting quality, or other music. Four of its inputs are part of the target |
| Larger students | Recorded | Trees did not help on eight tuning pairs | That nonlinear models cannot help with more data |
| 0.75 weights with the beat-sync rule | Recorded, tuning pairs only | It met limits that were set in advance | Generalization. One changed pair decided the outcome |
| Structure-aware `CompactGA` | Recorded, tuning pairs only | Slightly lower mean J7 in two runs, by 0.0029 and 0.0023 | Statistical significance, unseen pairs, or audible improvement |
| Early listening checks | Informal, one listener | Questions for a later study | Any preference claim |
| [Blind home tests of v7](RESEARCH_LOG.md#11-listening-checks) | Reported by the author, files not checked | Choosing v7 for further work | A general listener preference, or the reason v7 won |
| [Holdout run of 17 December](RESEARCH_LOG.md#13-holdout-run-of-17-december-2026) | Recorded, eight pairs, reports not checked here | `uuz_nkd_heo` reaches a lower J7 than `compact_ga` at *B* = 16 | Better sound, since J7 is what the method minimizes. The eight secondary tests could not reach significance |
| [One-listener ballot](RESEARCH_LOG.md#one-listener-ballot-of-17-december) | Recorded, neither repeat consistent | Treating v7 against `CurrentPlanner` as open | A preference in either direction |
| MUSDB18-HQ and MTG-Jamendo | **Not run** | Nothing | Any claim about other datasets |
| Listener study | **Not run** | Nothing | Any preference claim |

## Files and hashes

### In this repository

| File | Size | SHA-256 |
| --- | ---: | --- |
| `models/uuz_nkd_student.json` (v6) | 1,940 bytes | `78fd11a0aa9dc4478f66195326c3e2bc51b4394623023fbe0948535eaabdd751` |
| `models/uuz_nkd_student_v7.json` | 2,849 bytes | `7ffc4e6ebd135b6f4ba736990212d954c4c5750e16d141fb2fe40e2b55b5391d` |

Older notes and run reports give the v7 model as 2,981 bytes with hash `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078`. That is the same content with Windows (CRLF) line endings. Hash the version stored in Git, with `git show HEAD:models/uuz_nkd_student_v7.json | sha256sum`, so that the result does not depend on the platform.

The holdout run of 17 December used a different v7 student, which is **not** in this repository. Its hash is `56bd6d6902f815a79a6159e974a21a1deb3e9d2c2ef1b96f10635c43407cf7e7`.

### Recorded runs

All runs used eight tuning pairs, *B* = 16 and seeds `20261214 + 7919 × i` for `i` from 0 to 10. The tuning manifest is `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17`.

**v7 student and weight selection**

| File | SHA-256 |
| --- | --- |
| Training data, 1,024 rows | `aeca066c637b725ad0b1fafc84e3c532e49566a5edbe14d2858392bc73ab5ec5` |
| Cross-validation report | `7aaa4a23237e139b6db8b0de307b49fd542fc70cbeef0010dca1b87388400ee3` |
| Program | `0c1288d0c31676cbf0df9023ad1b204869e08299340ce92e5b326e9400032775` |

The training data holds J7 scores computed with the older weights, `[0.60, 0.12, 0.10, 0.10, 0.08]`. The trainer recovers J6 from them and recomputes J7 with the current weights. A second file, `cv_final.json`, evaluates the older weights. Its better figures do not describe the current model. Two copies of the dataset have different hashes because of metadata, but the same rows.

**First ablation, *C* = 22.55088 ms**

| File | SHA-256 |
| --- | --- |
| Report | `d4c79d55fc7af426c476f3d54334d85d7bb376117a9279595a27efbc1593e2c5` |
| Run metadata | `b312a1b84b4c9cc85c94a53c3a8ec76efbffd51f51c6030efd48657d6c8cdbe4` |
| Program | `f3f7b7e7c74b5905fe76fbc5ff10451c669f79ba262741a0f438b965d6fa5655` |

**Second ablation, *C* = 2 ms**

| File | SHA-256 |
| --- | --- |
| Report | `99b63a1022aa510e7b0af63aa7e6fb12e4ddd27ce4732d463f0397efa4a7b8d4` |
| Run metadata | `acc7adf9bc47fca78a99bfbd912863b6b25bf08c715e5b44d34d41219a1c0765` |
| Program | `b3bb774d1e2e6300a80c2c9dc5d05424b5c6f0b91a04cc256b9aba7326018336` |

Both ablations ran with uncommitted changes, so a commit hash alone does not identify their code. Use the source hashes in `run_metadata.json`.

The second run reused the first run's exhaustive reference. The program checked the manifest hash, analysis, renderer and objective versions, student version and weights, pair IDs and candidate counts. It did **not** check the model file's hash. The first report predates the digest of the candidate list, so that check was skipped too.

## Checks made on the current code

Run on Linux with Rust 1.100.1 on 16 December 2026. The code is commit `6db31d6` plus that day's changes to `youmu`, `paper-bench` and `blind_listen.py`. The rows from `self-test` down were checked before those changes:

| Check | Result |
| --- | --- |
| `cargo test --workspace` | 70 passed |
| Python unit tests | 21 passed |
| `cargo fmt --all --check` | Passed |
| Default `paper-bench` clips before and after the changes | Identical (44 clips, synthetic) |
| `musdb_physical_audit.py self-test` | Passed |
| `uuz stage0` on the synthetic corpus | Matches the research log |
| README commands on synthetic tracks | Ran, some with smaller budgets. `ml_blind_judge.py` and the MUSDB18-HQ audits were not run |
| `uuz compact-ga-ablation` on eight synthetic pairs | Started, but stopped unfinished after more than 15 minutes |
| `cargo clippy` | Not run, not installed |
| Real-music benchmarks | Not run, no audio available |

## Rules for claims

- Say "predicts J7" or "ranks candidates for J7", never "predicts quality".
- With each number, give the corpus, split, pair count, seeds, *B*, code version, model hash and metric version.
- Do not combine results from before and after the phrase-cue correction.
- Do not call the original eight holdout pairs unseen.
- Count pairs or artist groups as the sample size, not pairs multiplied by seeds.
- Report the exhaustive reference separately from search cost. It took 32,487 renders.
- Compare resources only with figures from primary sources or matched measurements.
- Do not claim to be first, or better than a system that was not tested under the same protocol.

## Before a paper

1. Draw a larger holdout with checked artists, aliases and recording families. The eight pairs of 17 December have been used. Check their joint credits too, because the tool that built them did not.
2. Repeat the main benchmark on it with the current code, frozen settings and at least 10 seeds.
3. Run the MUSDB18-HQ audits and a check on a second genre-diverse dataset.
4. Add a beat-alignment measure that does not depend on UUZ's own analysis.
5. Run a listening study with several listeners and a plan written in advance.
6. Commit the code before each run, and archive the reports together with their hashes.
