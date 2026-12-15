# UUZ Paper Evidence Ledger

This ledger separates measured results from exploratory evidence and planned work. It is a drafting aid, not a substitute for the full run artifacts. The current local run records are under the ignored `artifacts/` directory. Do not publish local audio paths, unlicensed audio, or private blind-session keys.

## Scope and target definitions

The paper studies track-to-track transitions between two finished recordings. It does not study playlist ordering or multitrack stem mixing.

- `J6` is the rendered signal objective `uuz_v6_full`.
- `J7` is `uuz_v7_continuity`, which combines `J6` with intro-loss, outro-loss, phrase-cut, and energy-discontinuity costs.
- The frozen iteration4 coefficient vector is `[0.75, 0.08, 0.06, 0.07, 0.04]` in that order.
- The NKD student predicts `J7` for candidate ranking. It does not provide human-preference labels.
- `uuz_saa_v4_measured_bar_phrases` is the corrected analysis version used by the checked-in v7 student. Earlier datasets and caches from prior analysis versions are historical and must not be pooled with these results.

## Evidence status

| Topic | Status | What the evidence supports | What it does not support |
|---|---|---|---|
| Search-space census and baseline coverage | Measured locally | The recorded synthetic pilot and 16-pair local music corpus, with the exact baselines and budgets in `docs/RESEARCH_LOG.md` | Universal coverage, broad genre generalization, or superiority over unmeasured systems |
| v7 student | Tuning-only grouped diagnostics | 2,981-byte additive-ridge student, 24 scalar inputs, 1,024 safe candidates from eight tuning pairs, seven artist-connected folds, mean group-CV Spearman 0.549, and mean Top-4 regret 0.0149 against the frozen 0.75-weight `J7` | Listener preference, cross-corpus generalization, or benefit from a larger student |
| Student capacity | Current experiment favors the compact form | The trainer compared ridge, shallow trees, and blends. The selected tree weight is zero on the available tuning groups | A general conclusion that nonlinear students cannot help with more independent data |
| Iteration4 bounded beat-sync selector | Tuning gate passed on the specified local split | The frozen 0.75 profile met the recorded tuning guardrails under the documented render budget | Holdout success or preference quality |
| Structure-aware `CompactGA` operators | Two measured tuning-only ablations | At `C = 22.55088 ms`, structure-aware mean `J7` was 0.16020 versus 0.16311, but no paired search hit `C`. At `C = 2 ms`, means were 0.16244 versus 0.16478, with 35 structured wins, 40 ties, and 13 numeric wins. The latter is descriptive evidence under an active compute cap. | Listener preference, holdout generalization, or independent-sample inference. Full-reference construction is an uncapped offline exhaustive pass, not part of `B` or `C`, and required 32,487 additional renderer attempts on this tuning set. |
| Small listening pilot | Exploratory and inconclusive | A limited pilot can inform questions for a later study | Listener preference, reliable win rates, or a verified independent-holdout result |
| MUSDB18-HQ and MTG-Jamendo | Planned frozen zero-shot evaluation | Nothing until a manifest-backed evaluation is run | Any completed cross-corpus or multi-genre result |
| Confirmatory human preference study | Not yet run | Nothing beyond the exploratory pilot above | Population-level preference or a confidence interval generalizable to listeners and artists |

The listening pilot's source provenance is insufficient to certify an independent holdout. Its results are excluded from v7 training, tuning, and selection. Individual tracks, ballots, trial mappings, session keys, and free-text comments are excluded from this repository.

## Reproduction record for the current v7 pilot

The following values identify the local, frozen experiment. Track names and audio files remain local and should not be copied into a public paper artifact unless licensing permits it.

| Item | Value |
|---|---|
| Corrected analysis version | `uuz_saa_v4_measured_bar_phrases` |
| Fitness version | `uuz_v7_continuity` |
| Tuning manifest SHA-256 | `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17` |
| Candidate dataset SHA-256 | `aeca066c637b725ad0b1fafc84e3c532e49566a5edbe14d2858392bc73ab5ec5` |
| Current grouped-CV report SHA-256 | `7aaa4a23237e139b6db8b0de307b49fd542fc70cbeef0010dca1b87388400ee3` |
| Frozen v7 student SHA-256 | `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078` |
| Release binary SHA-256 | `0c1288d0c31676cbf0df9023ad1b204869e08299340ce92e5b326e9400032775` |
| Search budget and seeds | `B = 16`, eleven seeds `20261214 + 7919 * i` |

The comparison report identifies the frozen experiment. Raw listening responses and session metadata remain outside this repository.

The candidate dataset stores the original safe `J7` labels with source weights `[0.60, 0.12, 0.10, 0.10, 0.08]`. The iteration4 grouped-CV run reconstructs the rendered `J6` component from those tuning-only labels and continuity features, then evaluates the frozen `[0.75, 0.08, 0.06, 0.07, 0.04]` target. `cv_final.json` is a separate evaluation of the source 0.60 profile. Its higher Spearman and lower regret do not replace the metrics for the selected 0.75 model. Two serialized dataset snapshots have different SHA values because their metadata differs, while their 1,024 canonical candidate keys, feature vectors, and stored teacher scores match row-for-row. Cite the objective weights and CV report digest with any reported number.

## Reproduction record for the first structure-aware operator ablation

This tuning-only ablation compares numeric and structure-aware `CompactGA` proposals under the frozen v7 `J7` objective. The paired comparison uses eight tuning pairs, seven connected artist groups, eleven fixed seeds, `B = 16`, and `C = 22.55088 ms`. The cap was calibrated to 1.10 times the numeric operator-time P90 of 20.5008 ms. No paired run reached the cap, so this run measures the operator change under a binding render limit and a non-binding compute limit.

The mean paired `J7` delta was -0.00291, with 40 structure-aware wins, 32 ties, and 16 numeric wins across 88 repeated pair-seed searches. Mean regret to the fully rendered finite reference was 0.03022 for the structure-aware arm and 0.03313 for the numeric arm. These are descriptive tuning-set proxy results. The 88 pair-seed comparisons are not independent observations, and `J7` is not a human preference label.

Reference construction included all 32,480 compact candidates and seven additional distinct planner anchors. The loop is bounded by the candidate-pool size and fully traverses that pool. It required 32,487 renderer attempts plus nine cache hits. The `B` render limit and `C` compute cap apply to paired searches, while this reference pass is accounted as offline evaluation. Summed per-pair reference wall time was 3,394.37 seconds. One pair contributed 16,810 compact candidates and 2,186.49 seconds of reference wall time. The whole process peak working set was 1,669,132,288 bytes. Report this reference cost separately in resource comparisons.

| Reproduction input | Value |
|---|---|
| Tuning manifest SHA-256 | `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17` |
| Frozen v7 student SHA-256 | `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078` |
| Release binary SHA-256 | `f3f7b7e7c74b5905fe76fbc5ff10451c669f79ba262741a0f438b965d6fa5655` |
| Ablation report SHA-256 | `d4c79d55fc7af426c476f3d54334d85d7bb376117a9279595a27efbc1593e2c5` |
| Search budget and seeds | `B = 16`, eleven seeds `20261214 + 7919 * i` |

The report is stored locally at `artifacts/compact_ga_ablation_v1/compact_ga_ablation.json`. Its run metadata records the worktree as dirty, so the release binary digest and source digests in `run_metadata.json` are required when reproducing the result. The reference must be reused or separately charged in any follow-up ablation.

## Reproduction record for the 2 ms compute-cap follow-up

This follow-up used the same eight tuning pairs, eleven seeds, `B = 16`, frozen student, and `J7`. It set `C = 2 ms` and reused the verified full-reference report from the first ablation. The reuse checks covered the manifest, objective and software versions, model weights, pair IDs, compact-space sizes, and compact-space hashes. It therefore avoided 32,487 renderer attempts and 56.57 minutes of reference rendering.

The numeric arm's mean `J7` was 0.16478, compared with 0.16244 for the structure-aware arm. Paired delta was -0.00233, with 35 structured wins, 40 ties, and 13 numeric wins across 88 repeated pair-seed searches. The cap was reached in 40 numeric runs and 38 structured runs. The arms averaged 13.53 and 13.78 renderer calls per search, respectively. All 1,191 numeric and 1,213 structure-aware rendered candidates passed the recorded safety gates. Interpret this as small-sample tuning evidence against the frozen proxy. Listening preference and generalization remain untested.

| Reproduction input | Value |
|---|---|
| Tuning manifest SHA-256 | `7bbbb8a48faa60f43a4244de41bacdff04c9172baf29d0b36d0ccd343c666d17` |
| Reused full-reference report SHA-256 | `d4c79d55fc7af426c476f3d54334d85d7bb376117a9279595a27efbc1593e2c5` |
| Follow-up report SHA-256 | `99b63a1022aa510e7b0af63aa7e6fb12e4ddd27ce4732d463f0397efa4a7b8d4` |
| Run metadata SHA-256 | `acc7adf9bc47fca78a99bfbd912863b6b25bf08c715e5b44d34d41219a1c0765` |
| Search budget and seeds | `B = 16`, eleven seeds `20261214 + 7919 * i` |
| Compute cap | `C = 2 ms` |

The report is stored locally at `artifacts/compact_ga_ablation_c2ms_v1/compact_ga_ablation.json`. Use the original reference report with `--reference-report` for an exact reproduction on this tuning set. The run metadata records dirty-worktree source and binary digests.

## Manuscript claim controls

- Describe the reported student metrics as tuning-group prediction of `J7`.
- Report exact corpus, split, candidate count, artist grouping, seeds, render budget, software revision, model digest, and metric definitions with each result.
- Keep single-listener pilot comments and defect tags descriptive. Do not use them to update `J7`, v7, or search settings.
- Present the 2026 DJustify paper as a preprint and compare only task scope and source-reported deployment details.
- Make resource comparisons only from primary-source specifications or matched local measurements.
- Label cross-corpus audits, larger human studies, independent beat-alignment audits, and larger-student experiments as future work until completed.
- Do not claim firstness, general-purpose listening quality, or superiority over systems that have not been evaluated under a matched protocol.

## Remaining work before a full paper evaluation

1. Recover or reconstruct the missing legacy artist manifest, then decide whether the iteration5 set can be certified as independent. If it cannot, keep it pilot-only and draw a new set from a provenance-audited source.
2. Freeze a new artist-disjoint holdout after all tuning choices. Include recording-family and metadata-alias checks.
3. Run the already implemented waveform and MUSDB18-HQ audit commands on frozen manifests. Record run outputs and hashes. Independent beat alignment remains a separate implementation task.
4. Design a multi-listener study with predeclared sample size, effect target, power analysis, exclusions, repeat-reliability rule, tie handling, and crossed-effects analysis.
5. Only after increasing the number of independent tuning artist groups, compare additive ridge with low-capacity nonlinear students. Promote a model only if grouped tuning metrics, worst-pair regret, safety, and resource costs justify it, followed by evaluation on a new untouched holdout.
6. Complete a broader primary-source literature review before selecting the final venue and making novelty claims.
