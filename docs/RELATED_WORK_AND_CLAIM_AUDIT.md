# Related work

Prior systems and datasets close to UUZ, and what they mean for our claims. Sources were checked against the papers and official pages on 16 December 2026. Figures are the authors' own and have not been reproduced here. This is a focused review, not an exhaustive one.

## Four different tasks

"Automatic mixing" can mean any of these, and results do not transfer between them:

| Task | Input | Output | Examples |
| --- | --- | --- | --- |
| Finding cue points | One track | Good entry and exit times | Zehren et al., CUE-DETR |
| Creating a transition effect | A pair with fixed cues | Fader and EQ movements | DJtransGAN |
| Planning a transition or a set | Tracks, or a track pool | Cues, overlap and technique, sometimes track order | Bittner et al., Vande Veire and De Bie, Mosaikbox, DJustify, DJ AI |
| Mixing a multitrack | Separate instrument recordings | One song | FxNorm-Automix |

UUZ belongs in the third row, limited to a given pair of tracks. It does not choose or order tracks.

## Closest systems

### DJustify (2026 preprint)

A language model proposes the next track, cue points, overlap and technique. The program renders the plan, checks the audio with fixed acoustic rules, and asks for repairs, up to four rounds. It runs a 4-bit Qwen3.6-35B-A3B model on one 48 GB RTX 6000 Ada GPU. [Paper](https://arxiv.org/abs/2610.33434) · [Code, MIT](https://github.com/ddman1101/DJustify) · [Demo](https://jamie930625.github.io/djustify/)

In the transition test, 103 people (28 with DJ experience) rated 12 fixed pairs from 1 to 10:

| System | Mean rating |
| --- | ---: |
| Human DJ | 6.7 |
| DJustify | 5.6 |
| DJustify with cues from Bittner et al.'s method | 4.8 |
| Beat-matched crossfade | 4.7 |
| Mosaikbox | 4.0 |

The authors report that DJustify's difference from each of the others is significant. Mosaikbox was designed for electronic music and was tested here on pop. A second test on short sets had 99 participants. The share of plans that could be rendered rose from 91% to 98% with reasoning, and to 99% with repair added. Most of that gain came from reasoning. The versions with and without these parts did not differ significantly in listener ratings.

**For UUZ:** rendering a plan, measuring it and trying again is not new. The differences to test are the CPU-only operation and the fixed, small render budget.

### Mosaikbox (ISMIR 2024)

Selects songs and creates transitions for drum and bass, with beat tracking and changes to separated stems. Thirty listeners rated transitions from 16 tracks, drawn from a collection of 250. The scores were 3.457 (stem version), 3.076 (base), 3.033 (full) and 2.490 (AutoMashUpper). All versions beat AutoMashUpper, and the stem version beat the base version. [Paper](https://archives.ismir.net/ismir2024/paper/000093.pdf)

### Vande Veire and De Bie (2018)

A complete automatic DJ for drum and bass: beats, downbeats, cues, crossfades and track order. It relies on that genre's conventions. This rules out any claim that UUZ is the first complete system. [Paper](https://doi.org/10.1186/s13636-018-0134-8)

### Bittner et al. (ISMIR 2017)

Orders a playlist as a path through a graph, and treats each transition as an optimization problem. Four professional curators judged transitions for 48 random pairs. DJustify uses a version of it as a baseline. [Paper](https://archives.ismir.net/ismir2017/paper/000086.pdf)

### DJ AI (Audio Mostly 2025)

Orders a playlist as a graph using MERT embeddings and generates transition audio with MusicGen. The evaluation uses cosine and time-warping distances. [Paper](https://research.sabanciuniv.edu/52373/1/AI_DJ_AM2025.pdf)

### AutoMix v2.0 (2026, project report)

An on-device planner for a music player, using neural beat tracking and stem separation. It is not peer reviewed and has no listening study. Better beat tracking (beat F-measure from 0.796 to 0.953, and downbeat from 0.431 to 0.899) still changed 9 of 10 transitions that had been approved by ear. A mid-band heuristic for vocals was wrong on 44% of bars. [Project](https://github.com/James-H42/YouTube-Music-with-AutoMixing)

**For UUZ:** better analysis scores do not guarantee better transitions, and simple vocal heuristics can fail often. UUZ's own vocal estimate is also a heuristic and has not been tested on labeled data.

## Cue points and effects

- **Zehren, Alunno and Bientinesi (2020).** Rules from DJ interviews, tested on 134 electronic tracks labeled by five musicians. 86% precision and 49% recall. Experts called 95.8% of the suggested points usable, which describes the points and not finished transitions. [Paper](https://arxiv.org/abs/2007.08411)
- **CUE-DETR (ISMIR 2024).** An object detector trained on 21,461 cue points from four DJs, in 4,710 electronic tracks with constant tempo in 4/4. [Paper](https://arxiv.org/abs/2407.06823)
- **DJtransGAN (ICASSP 2022).** Learns fader and EQ curves for pairs whose cues are already set. Trained with 7,064 sections from 284 real mixes and 8,318 generated pairs. With 136 valid respondents, it did not differ significantly from linear or rule-based fades. [Paper](https://arxiv.org/abs/2110.06525)

## What real DJs do

Kim et al. (ISMIR 2020) aligned 1,557 mixes with 13,728 tracks, giving 20,765 transitions, mostly house and trance. The tempo change was under 5% in 86.1% of cases, under 10% in 94.5% and under 20% in 98.6%. Only 2.5% of tracks were transposed, and 94.3% of those by one semitone. [Paper](https://arxiv.org/abs/2008.10267)

**For UUZ:** the ±8% stretch limit and the absence of pitch shifting fit common practice in this repertoire. The data shows habits, not which transitions listeners prefer.

## Methods borrowed from elsewhere

- **FxNorm-Automix (ISMIR 2022)** mixes separate instruments. UUZ adapts its stereo and dynamics measurements for the waveform audit. [Paper](https://arxiv.org/abs/2208.11428) · [Code](https://github.com/sony/fxnorm-automix)
- **Knowledge distillation** (Hinton et al., 2015) trains a small model to imitate a larger one. It cannot add information that the target lacks. A student trained on J7 only becomes better at predicting J7. [Paper](https://arxiv.org/abs/1503.02531)
- **Tree models on tabular data** (Grinsztajn et al., NeurIPS 2022) often beat neural networks on medium-sized tables. This supports trying small models first, but the study did not cover audio transitions. [Paper](https://arxiv.org/abs/2207.08815)

## Datasets

| Dataset | Contents | Possible use | Watch for |
| --- | --- | --- | --- |
| [MTG-Jamendo](https://mtg.github.io/mtg-jamendo-dataset/) | Over 55,000 full tracks, 508 GB | Final check across genres | Audio has per-track Creative Commons licenses, metadata is CC BY-NC-SA 4.0, and use is limited to non-commercial research. Its splits are for tagging, so build and check your own |
| [MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html) | 150 full tracks with vocal, drum, bass and other stems | Testing vocal detection, and vocal and bass overlap | Reserved for the final check. Academic use only, and access must be requested |
| [Harmonix Set](https://github.com/urinieto/harmonixset) | Beat, downbeat and section labels for 912 Western pop tracks | Testing beat and section analysis | Audio is not included |
| [GiantSteps tempo](https://github.com/GiantSteps/giantsteps-tempo-dataset) | Tempo and genre labels for 664 electronic tracks | Testing tempo estimates | The audio is 2-minute previews, so it has no real intros or outros |

Do not tune on MTG-Jamendo or MUSDB18-HQ. Check each track's license before redistributing anything.

## What UUZ can and cannot claim

| Claim | Verdict |
| --- | --- |
| First automatic DJ, first planner that checks rendered audio | No. See the systems above |
| First use of genetic algorithms, distillation or surrogate models | No. These are standard methods |
| Plans transitions on a CPU with no neural model and a fixed render budget | Yes, as a description of the system |
| A 2.8 kB linear student helps the search under a small budget | Only for predicting J7 on tuning pairs. It needs a new holdout |
| Sounds better than other systems | No evidence |
| Uses fewer resources than DJustify or Mosaikbox | Likely, but measure time, memory and preprocessing on the same pairs before saying so |

## References

1. R. M. Bittner, M. Gu, G. Hernandez, E. J. Humphrey, T. Jehan, P. H. McCurry and N. Montecchio. "Automatic Playlist Sequencing and Transitions." ISMIR, 2017, pp. 442–448.
2. B.-Y. Chen, W.-H. Hsu, W.-H. Liao, M. A. Martínez Ramírez, Y. Mitsufuji and Y.-H. Yang. "Automatic DJ Transitions with Differentiable Audio Effects and Generative Adversarial Networks." ICASSP, 2022. doi:10.1109/ICASSP43922.2022.9746663.
3. G. Argüello, L. A. Lanzendörfer and R. Wattenhofer. "Cue Point Estimation using Object Detection." ISMIR, 2024. arXiv:2407.06823.
4. L. Grinsztajn, E. Oyallon and G. Varoquaux. "Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?" NeurIPS, 2022. arXiv:2207.08815.
5. G. Hinton, O. Vinyals and J. Dean. "Distilling the Knowledge in a Neural Network." arXiv:1503.02531, 2015.
6. W.-H. Hsu, L.-J. Lin, P.-H. Lai, P.-H. Huang, J.-Y. Liu, L. Su and Y.-H. Yang. "DJustify: Reason-and-Verify DJ Planning for Pop Transitions and Story-Driven Sets." arXiv:2610.33434, 2026. Submitted to ICASSP 2027.
7. T. Kim, M. Choi, E. Sacks, Y.-H. Yang and J. Nam. "A Computational Analysis of Real-World DJ Mixes using Mix-To-Track Subsequence Alignment." ISMIR, 2020, pp. 764–770. arXiv:2008.10267.
8. O. Kınay, M. B. Tekdemir, G. Gökyılmaz, E. Yavuz, B. Ay and S. Balcısoy. "DJ AI: Optimizing Playlist Alignment and Generating Transitions with Generative and Embedding Models." Audio Mostly, 2025.
9. M. A. Martínez-Ramírez et al. "Automatic Music Mixing with Deep Learning and Out-of-Domain Data." ISMIR, 2022. arXiv:2208.11428.
10. R. Sowula and P. Knees. "Mosaikbox: Improving Fully Automatic DJ Mixing Through Rule-based Stem Modification and Precise Beat-Grid Estimation." ISMIR, 2024.
11. L. Vande Veire and T. De Bie. "From Raw Audio to a Seamless Mix: Creating an Automated DJ System for Drum and Bass." *EURASIP Journal on Audio, Speech, and Music Processing*, 2018:13. doi:10.1186/s13636-018-0134-8.
12. M. Zehren, M. Alunno and P. Bientinesi. "Automatic Detection of Cue Points for DJ Mixing." arXiv:2007.08411, 2020.
