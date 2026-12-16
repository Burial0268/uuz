# Next step: confirm that J7 wins, then find out why

**Status:** updated on 17 December 2026. The first blind tests at home are done, a later ballot disagrees with one of them, `youmu` now uses v7 by default, and `blind_listen.py` can compare v7 with v6. The steps below have not started. This plan takes priority over the experiment list in the [paper blueprint](PAPER_BLUEPRINT.md#experiments-to-run-in-order).

## The question

> Is a smooth transition enough, or do listeners also care about the music it removes?

[J6](EVALUATION_PROTOCOL.md#j6) scores only how the transition itself sounds. [J7](EVALUATION_PROTOCOL.md#j7) is 75% J6, plus costs for skipped music, cut phrases and sudden energy changes.

## Where we stand

Three [blind tests](RESEARCH_LOG.md#11-listening-checks), on songs not used before:

| Test | Result | What it supports |
| --- | --- | --- |
| J7 against J6 | J7 won all 10 trials, two of them repeats | J7 is the score to continue with |
| UUZ with J7 against `CurrentPlanner`, the planner taken from GMPlayer | 8 wins, 1 loss and 1 tie in 10 trials, two of them repeats | Testing it further |
| The same comparison, one listener, new pairs | 1 win, 3 losses and 4 ties, with neither repeat consistent | The question is open |

These results justify the next step, but not yet a public claim. The first listeners know the project, there were only a few pairs, and the last two rows disagree.

**The reason is still open.** J7 differs from J6 in several ways, so its win does not prove that skipped music is what matters. Two facts make it a good guess:

- On eight real tuning pairs, v6 started the second song 24.2 s in on average, and [v7 started it 3.3 s in](RESEARCH_LOG.md#8-v7-keep-more-of-both-songs).
- On 12 synthetic pairs with up to 256 scored candidates each, the transition with the best J6 had an intro loss of 0.40. The one with the best J7 had 0.09. A single random candidate had 0.33.

**Why this is worth a paper:** two similar projects score loudness, clashes and smoothness in the overlap, and we found no term for skipped music in either. They are [On the Measurability of DJ Mix Quality](https://dm-projects-web.pages.dev/dj-mix-research-institute/paper/on_measurability_dj_mix_quality_daito_manabe_en.pdf) and MixWeaver. For MixWeaver we have read only its [reviews](https://cseweb.ucsd.edu/~jmcauley/reviews/ismir26c.txt), so check the paper when it appears.

## Step 1: save the evidence

Keep these files in a private backup, because the results cannot be used in a paper without them:

- the manifest, both reports and `simple_runs.jsonl`
- `key.json`, every ballot, and the clips
- the Git commit, the number of listeners, and the score of each ballot

Then add the result of each pair, without song names, to the [research log](RESEARCH_LOG.md#11-listening-checks). Count repeats separately. Do not commit ballots, keys or audio.

## Step 2: confirm with new listeners

Freeze J7, its student and the renderer first, and commit that student. The home tests helped to choose J7, so they cannot also confirm it.

| Comparison | Question |
| --- | --- |
| **A.** J7 against J6 | Does the home result hold for other people? |
| **B.** J7 against `CurrentPlanner` | Is UUZ better than what GMPlayer uses now? |

- **Pairs:** 24 new ones, with one track per artist. The [README](../README.md#blind-listening) has the commands for both comparisons.
- **Listeners:** nine people who have not heard about the result. Each does one session for A and one for B, with 8 pairs and 2 repeats. Each pair then gets three answers per comparison.
- **Why this is enough:** if the true win rate is 70%, about 47 non-tied answers are needed (80% power, 5% two-sided). This gives 72 answers per comparison. If the true rate is only 60%, about 200 are needed, and this study may miss it.
- **Songs:** ask whether the listener knows each song. Someone who does not know a song cannot tell that its introduction was skipped.
- **Questions:** ask which transition sounds smoother, and which one they would rather hear in their playlist. The second answer is the main result.

Before anyone listens, write down the items in the [listening-study rules](EVALUATION_PROTOCOL.md#listening-study), including the analysis. Do not look at results before all sessions are finished.

## Step 3: find out why J7 wins

Compare J7 with a version that has **no intro and outro costs**. Everything else stays the same.

| Result | What we can say |
| --- | --- |
| Full J7 wins | Listeners care about the music a transition removes. This is the main finding for a paper |
| No clear difference | The gain may come from the phrase or energy costs. Test those next |
| The reduced version wins | Our explanation is wrong, even if J7 is better than J6 |

The reduced version needs its own student. `distill_nkd_surrogate.py` can train one with `--objective-weights`, from the existing J7 training data.

## Step 4: try it in GMPlayer

The home results are enough to start an **experimental mode that is off by default**. Making it the default should wait for comparison B.

- The two projects have nearly the same `CrossfadePlan`, so plans should be easy to convert.
- One render takes about 0.3 s of CPU time. Search time and memory on phones are untested.
- GMPlayer can also invite listeners for steps 2 and 3. Taking part must be optional, and the app must say what it collects. Do not upload audio or song names, and do not use streamed NetEase songs in the study.
- Do not count skips as votes. People skip songs for many reasons.

## Tools to build

| Tool | Needed for |
| --- | --- |
| Add the familiarity and preference questions to the listening page | Step 2 |
| Combine several ballots, with intervals that account for both listeners and pairs | Step 2 |

While listening, watch for two known weaknesses of v7: [larger level steps after the fade and fewer beat-synced plans](RESEARCH_LOG.md#8-v7-keep-more-of-both-songs).

## What we pause

New genetic operators, larger students, new J7 weights apart from step 3, emotional arcs, playlists, stem separation, and tests of much larger search budgets.

## Decisions for you

1. **Can you find nine people outside your home?** A GMPlayer user group would be a good place to ask.
2. **Will you move UUZ to AGPL-3.0?** This would settle the [license conflict](../README.md#origins-and-licensing), and GMPlayer already uses that license.
