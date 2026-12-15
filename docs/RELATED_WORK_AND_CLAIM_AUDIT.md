# Related Work and Claim Audit

Checked on 2026-12-15 against the cited papers and their public full text. This is a focused audit for the current UUZ paper plan, not an exhaustive literature review. Numerical results below are reported by the cited authors. They have not been independently reproduced in this workspace.

## Keep the task definitions separate

The literature uses automatic mixing for at least three different tasks. Track-to-track DJ transitions choose cue positions and blend two finished recordings. Transition-effect generation predicts fader or equalizer behavior after a track pair and cues are fixed. Multitrack production mixing combines instrument stems into a master. Results and model sizes across these tasks are not directly interchangeable.

UUZ currently targets track-to-track transitions for a supplied track pair. Its deployed student screens structured transition candidates against a rendered-DSP objective under a small CPU/render budget. It is not a playlist-ordering system or a multitrack stem mixer.

## Cue selection

Zehren, Alunno, and Bientinesi derive switch-point rules from interviews with DJs and evaluate them on 134 electronic dance music tracks with annotations from five musicians. The paper reports 86% objective precision and 49% recall under its strict hit window. Its expert review judged 95.8% of generated candidates usable as switch points. That last figure is candidate suitability, not the success rate of complete transitions or a listener preference score. The work is explicitly scoped to EDM and to cue points. [Paper](https://arxiv.org/abs/2007.08411)

Argüello, Lanzendörfer, and Wattenhofer introduce EDM-CUE with 4,710 EDM tracks and 21,461 cue-point annotations from four private DJ collections. Their object-detection model estimates cue locations. The dataset filters for constant-tempo 4/4 tracks and the authors identify its collection style as a generalization limit. This is a substantial cue-label resource, but its labels do not rank complete transitions between arbitrary pairs. [Paper](https://arxiv.org/abs/2407.06823)

## Transition-effect generation

Chen et al. present DJtransGAN, which learns equalizer and fader parameters for already paired tracks. Their real-mix source contains 7,064 sections from 284 DJ mixes. The generated paired-track corpus has 8,318 training pairs and 830 test pairs from electronic-tagged MTG-Jamendo tracks. The listening study retained 136 of 188 respondents after screening and used eight paired-track groups. The authors report that the GAN is competitive with linear and rule-based controls, with no statistically significant difference among those three systems. Their setup addresses transition rendering with a fixed pair and cue protocol. It does not establish that a larger planner or student can choose better pairs or cues. [ICASSP 2022 paper](https://arxiv.org/abs/2110.06525) · [DOI](https://doi.org/10.1109/ICASSP43922.2022.9746663)

## Joint DJ planning

Vande Veire and De Bie describe an end-to-end automated DJ system for Drum and Bass, covering beat and downbeat estimation, cue and crossfade selection, and playlist sequencing. Their peer-reviewed 2018 journal article evaluates on a 160-track development collection and a separate holdout, with signal analyses and subjective mix assessment. This is an important earlier complete-system precedent. Its explicit Drum-and-Bass assumptions and playlist-level scope differ from UUZ's current fixed-pair transition search. It prevents broad first-system claims, but it is not a matched baseline for the current UUZ experiment. [Publisher article](https://doi.org/10.1186/s13636-018-0134-8)

Sowula and Knees present Mosaikbox, a peer-reviewed ISMIR 2024 system for automatic song selection and transitions, focused on Drum and Bass. It combines BeatNet-based beat-grid estimation, structural and musical compatibility, and rule-based stem modification. The authors report a listening study with 30 participants, 16 evaluated tracks sampled from a 250-track DnB collection, and generated short sets. Mean transition ratings were 3.457 for MBstem, 3.076 for MBbase, 3.033 for MBfull, and 2.490 for AutoMashUpper. The authors report MBstem above MBbase with statistical significance and no significant difference between MBstem and MBfull. This is author-reported evidence, not a reproduction here. Song choice and transitions are evaluated together, and the genre, seed-song, and short-set design limit comparisons with UUZ's fixed-pair candidate-ranking task. The paper is a close end-to-end related system, not a directly comparable student or fixed-pair baseline. [Official ISMIR proceedings](https://ismir2024program.ismir.net/papers.html) · [Author paper PDF](https://drive.google.com/file/d/1c_OY_5sI5pR0HLwObXqRUuE8RYipUOpU/view)

Hsu et al. introduce DJustify, which jointly proposes the incoming track, cue-out, cue-in, overlap, and transition technique. It samples plans, renders them, and uses deterministic acoustic gates to request up to four rounds of repair. Its preprocessing uses beat and structure estimates, a singing-voice detector, and music-affect features. The planner is a 4-bit Qwen3.6-35B-A3B model running locally on one 48 GB RTX 6000 Ada GPU.

The paper reports two listening studies over a self-collected 400-track pop pool. Test 1 uses twelve fixed track pairs and 103 respondents, including 28 who report DJ experience. Test 2 has 99 respondents. In Test 1, the paper reports mean ratings of 5.6 for its system, 4.7 for a beat-matched crossfade, 4.8 for its system seeded with another cue detector's cues, and 6.7 for a professional DJ. The cue comparison attributes a substantial part of its result to cue placement. Its repair ablation raises renderability from 91% to 99%, while the paper reports no significant overall listening-score difference between those reasoning and repair variants. The paper identifies itself as an arXiv preprint submitted to ICASSP 2027. Treat the results as author-reported preprint evidence until peer review or an independent reproduction is available. [Preprint](https://arxiv.org/abs/2610.33434)

DJustify is close prior art for an end-to-end pop DJ planner, so the paper must avoid claims that UUZ is the first automatic DJ transition planner or the first rendered-audio verification loop. Its deployment point is materially different from UUZ's stated CPU-only, zero-neural-runtime goal. A resource comparison must report its actual GPU, precision, and complete preprocessing and inference path rather than infer a small model-file size from a quantized parameter count. The authors publish MIT-licensed code and a demo. Their repository states that the audio files are not distributed, so reproducing the exact listening stimuli would require separate access to those tracks. [Code](https://github.com/ddman1101/DJustify) · [Demo](https://jamie930625.github.io/djustify/)

## Real-world transition evidence

Kim et al. analyze 1,557 real-world mixes, 13,728 unique tracks, and 20,765 transitions using mix-to-track subsequence alignment. The corpus is mostly House and Trance and supports analysis of cue points and transition lengths. It is an observational source of transition metadata, not a direct human-preference label set. The source paper reports that the metadata came through communication with 1001Tracklists and that linked audio was obtained separately. Redistribution rights and present-day access need verification before planning to train on those recordings. [Paper](https://arxiv.org/abs/2008.10267)

## Candidate corpus for frozen zero-shot evaluation

The [official MTG-Jamendo site](https://mtg.github.io/mtg-jamendo-dataset/) reports more than 55,000 full tracks and a full-quality audio collection of about 508 GB. It lists metadata under CC BY-NC-SA 4.0 and audio under per-track Creative Commons licenses. The dataset page limits use to non-commercial research and academic purposes. Under the current UUZ evaluation protocol, MTG-Jamendo is reserved for frozen zero-shot evaluation. It must not be repurposed as tuning data for this experiment plan. Audit each selected track's license and decide what may be redistributed with the paper and model.

The dataset's prepared splits are for music auto-tagging. They should not be assumed to satisfy UUZ's artist-, album-, and recording-family separation rule for transitions. Build and checksum a separate holdout manifest, group related artists and recordings, and check it against every tuning source before freezing the model. The full collection size argues for a predeclared representative subset rather than downloading the entire audio archive for an initial study. Any new tuning data must come from a separate source or from the existing tuning split under a newly versioned experiment, with a new untouched holdout.

## What this means for UUZ distillation

Use versioned objective names to make the target reproducible. `J6` is the rendered signal objective `uuz_v6_full`. `J7`, recorded as `uuz_v7_continuity`, combines `J6` and four source-continuity costs. The frozen iteration4 coefficients are `[0.75, 0.08, 0.06, 0.07, 0.04]` in the order `J6`, intro loss, outro loss, phrase cut, and energy discontinuity. The NKD student predicts `J7`. The unversioned name `J_uuz` should be avoided when referring to one of these targets.

The checked-in v7 student is a 2,981-byte additive-ridge model with 24 scalar inputs and no trees. Its recorded `analysis_version` is `uuz_saa_v4_measured_bar_phrases`, the corrected phrase-cue analysis version. The candidate dataset has 1,024 safe rows, 128 for each of eight tuning pairs grouped into seven artist-connected validation folds. The current profile's grouped-CV report records `J7` mean Spearman 0.549 and mean Top-4 regret 0.0149 under weights `[0.75, 0.08, 0.06, 0.07, 0.04]`. Those are ranking diagnostics against the rendered target and do not measure listener preference. The current report SHA-256 is `7aaa4a23237e139b6db8b0de307b49fd542fc70cbeef0010dca1b87388400ee3`; the student SHA-256 is `72afa9be1bd3a04b5379e3a908af522aeff6b94c860fb863ea32b7c696414078`.

The stored candidate rows carry the source `[0.60, 0.12, 0.10, 0.10, 0.08]` objective. The iteration4 trainer reconstructs `J6` on tuning rows and recomputes `J7` under the 0.75 profile. A separate `cv_final.json` reports the 0.60 profile and should not be cited as the selected 0.75 student's score. The two dataset JSONL snapshots have different file hashes because of metadata fields, although their candidate keys, features, and source scores match across all 1,024 rows.

Earlier cached analysis and teacher datasets produced before `uuz_saa_v4_measured_bar_phrases` remain historical and should not be mixed into the corrected-pipeline results. The current v7 model's version field matches the corrected analyzer. For the paper, cite the regenerated tuning-data digest and the frozen experiment record alongside the metrics.

The trainer already compares ridge, shallow depth-three trees, linear/tree blends, and the additive form that preserves the known continuity costs. The selected v7 model has zero tree weight. This is evidence against increasing student capacity on the present dataset. It is not evidence that every small nonlinear model will fail after the independent pair count and target improve.

Grinsztajn, Oyallon, and Varoquaux compare tree-based methods with deep learning on 45 tabular datasets and report strong tree-model performance on medium-sized tabular data. This is adjacent evidence only, not an AutoMix result. It supports testing compact tabular models against one another rather than assuming a neural architecture will be better. [Paper](https://arxiv.org/abs/2207.08815)

Classical knowledge distillation transfers a teacher's mapping into a smaller deployable model. It does not supply preference information absent from the teacher targets. A stronger student trained on J7 can become a better J7 predictor without making the underlying transition objective closer to human judgment. [Hinton, Vinyals, and Dean](https://arxiv.org/abs/1503.02531)

The available listening evidence is a small, single-listener exploratory pilot. The source provenance is insufficient to certify an independent holdout, and the sample cannot establish a system preference. The frozen protocol excludes listening results from training and selection. Individual tracks, ballots, trial mappings, session keys, and free-text comments are excluded from this repository.

For the paper, keep the current runtime and evaluation principles. Improve or validate the tuning-only teacher and transition-candidate representation first. Once more artist-disjoint tuning groups exist, compare the current additive model with low-capacity nonlinear tabular students using group-held-out ranking, Top-K regret, worst-pair outcomes, render safety, runtime, memory, and model size. Freeze the selected model before collecting a new artist-disjoint holdout.

## Claim controls for the manuscript

- Describe prior work by task and input scope. Do not merge cue detection, transition-effect generation, playlist selection, and stem mixing into a single baseline class.
- Report model size, precision, hardware, preprocessing cost, inference latency, render budget, and API use per system. Include only values stated in a primary source or measured in a matched local reproduction.
- Call student scores proxy imitation or candidate-ranking diagnostics. Do not label them listener-quality scores.
- Limit the current empirical claims to the actual corpus, splits, methods, and metrics run. The current snapshot does not establish broad cross-corpus generalization or human preference.
- Treat DJustify as close and recent prior work. UUZ's potential distinction is its resource-constrained deterministic search and compact non-neural deployment, if those properties and their quality trade-offs are verified in matched experiments.

## Bibliography

1. Mickaël Zehren, Marco Alunno, and Paolo Bientinesi. “Automatic Detection of Cue Points for DJ Mixing.” arXiv:2007.08411, 2020.
2. Giulia Argüello, Luca A. Lanzendörfer, and Roger Wattenhofer. “Cue Point Estimation using Object Detection.” arXiv:2407.06823, 2024.
3. Bo-Yu Chen, Wei-Han Hsu, Wei-Hsiang Liao, Marco A. Martínez Ramírez, Yuki Mitsufuji, and Yi-Hsuan Yang. “Automatic DJ Transitions with Differentiable Audio Effects and Generative Adversarial Networks.” ICASSP 2022. DOI 10.1109/ICASSP43922.2022.9746663.
4. Taejun Kim, Minsuk Choi, Evan Sacks, Yi-Hsuan Yang, and Juhan Nam. “A Computational Analysis of Real-World DJ Mixes using Mix-To-Track Subsequence Alignment.” arXiv:2008.10267, 2020.
5. Wei-Han Hsu, Li-Jie Lin, Po-Hsuan Lai, Po-Hsiang Huang, Jeng-Yue Liu, Li Su, and Yi-Hsuan Yang. “DJustify: Reason-and-Verify DJ Planning for Pop Transitions and Story-Driven Sets.” arXiv:2610.33434, 2026. Preprint submitted to ICASSP 2027.
6. Len Vande Veire and Tijl De Bie. “From raw audio to a seamless mix: creating an automated DJ system for Drum and Bass.” EURASIP Journal on Audio, Speech, and Music Processing, 2018, Article 13. DOI: 10.1186/s13636-018-0134-8.
7. Robert Sowula and Peter Knees. “Mosaikbox: Improving Fully Automatic DJ Mixing Through Rule-based Stem Modification and Precise Beat-Grid Estimation.” Proceedings of the 25th International Society for Music Information Retrieval Conference, 2024.
8. Rachel M. Bittner, Minwei Gu, Gandalf Hernandez, Eric J. Humphrey, Tristan Jehan, P. Hunter McCurry, and Nicola Montecchio. “Automatic Playlist Sequencing and Transitions.” Proceedings of the 18th International Society for Music Information Retrieval Conference, 2017, pp. 442–448. [Official programme](https://ismir2017.ismir.net/programschedule/index.html). The linked PDF returned 404 during the present audit. No technical or result claims are based on the original paper here.
9. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. “Distilling the Knowledge in a Neural Network.” arXiv:1503.02531, 2015.
10. Léo Grinsztajn, Edouard Oyallon, and Gaël Varoquaux. “Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?” NeurIPS 2022. arXiv:2207.08815.

DJustify's bibliography also lists a paper by Orkun Kınay et al. titled “DJ AI: Optimizing Playlist Alignment and Generating Transitions with Generative and Embedding Models,” Audio Mostly 2025, pp. 394–399. The original paper and official programme record were not located, so this entry remains outside the verified bibliography.

## Unresolved bibliography references

The [ISMIR 2017 official programme](https://ismir2017.ismir.net/programschedule/index.html) lists Rachel M. Bittner, Minwei Gu, Gandalf Hernandez, Eric J. Humphrey, Tristan Jehan, P. Hunter McCurry, and Nicola Montecchio, “Automatic Playlist Sequencing and Transitions,” pages 442–448. The linked conference PDF returned 404 during this audit. DJustify's preprint describes a reproduction of this work as a crossfade and cue baseline. Treat that role as a secondary description until the original paper can be read. Do not attribute original-system methods, data, or performance numbers without the primary paper.

DJustify's arXiv bibliography lists Orkun Kınay, Barış Tekdemir, Göktuğ Gökyılmaz, Ekmel Yavuz, Berk Ay, and Selim Balcisoy, “DJ AI: Optimizing Playlist Alignment and Generating Transitions with Generative and Embedding Models,” Audio Mostly 2025, pages 394–399. This metadata is known only from the DJustify reference list. The original Audio Mostly paper and official programme entry were not located in this audit. Do not infer its method or results from the title. If the original papers cannot be retrieved for the final manuscript, cite only a verified source that describes the baseline and label its description as secondary.
