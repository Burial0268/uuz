//! Folia-inspired simplified rule-based planner (`FoliaSimple`), adapted from
//! `chthollyphile/folia-major` (`transitionChooser.ts`, `transitionPlanner.ts`,
//! `musicalTime.ts`, `signalAnalysis.ts`) onto SPlayer's `TrackAnalysis` & `CrossfadePlan`.
//!
//! Zero neural inference, zero iterative search (< 1 ms planning, 1 render — same overhead
//! as SPlayer's `CurrentPlanner`).

use serde::{Deserialize, Serialize};
use uuz_saa::{CamelotRelation, SongSectionKind, TrackAnalysis, camelot_relation};

use super::emotion::EmotionalArc;
use super::plan::{
    CrossfadePlan, DEFAULT_OVERLAP_HEADROOM_DB, MEET_MAX_TAIL, MIN_CROSSFADE_DURATION, MIN_LEAD_IN,
    Ride, arrival, arrival_swap, b_beat, choose_echo, choose_morph, departure, echo_into_arrival,
    incoming_gain, vocal_runs,
};
use crate::reimu::mixer::{BandMorph, BassSwap, ECHO_MAX_DELAY, EchoOut, FadeStyle};
use crate::reimu::types::{AutoMixConfig, CrossfadeCurve};
use crate::sakuya::beat_plan::{
    BEAT_MIX_BARS, BLEND_BARS, MAX_VOCAL_CLASH, MIX_STABILITY, PLACE_STABILITY, SWAP_RAMP_SECONDS,
    downbeats, vocal_clash,
};
use crate::sakuya::tempo::{RATE_RANGE, glide_time};

// ─── Folia Constants ─────────────────────────────────────────────────

const LOCKED_DEVIATION: f64 = 0.015;
const RAW_RATE_LIMIT: f64 = 0.0594;
const DRIFT_LIMIT: f64 = 0.25;
const MAX_TRIMMED_TAIL_SEC: f64 = 10.0;
const AUTOMIX_MAX_OVERLAP_SEC: f64 = 25.0;
const AUTOMIX_DEFAULT_OVERLAP_SEC: f64 = 5.0;
const SECTION_SNAP_SEC: f64 = 2.0;
const ENTRY_MARGIN_SEC: f64 = 0.1;
const MAX_TILT_DB: f32 = 3.0;
const ENERGY_STEP_CEILING_DB: f64 = 12.0;
const ENERGY_STEP_SCALE: f64 = 0.4;
const HOT_START_SCALE: f64 = 0.6;
const INTRO_SILENCE_SEC: f64 = 0.3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TempoRelation {
    Locked,
    Near,
    Stretchable,
    Drifting,
    Far,
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TempoMatch {
    pub relation: TempoRelation,
    pub ratio: f64,
    pub stretch: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoliaStyle {
    BeatCut,
    BassSwap,
    TailRide,
    PlainBlend,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyRelation {
    Compatible,
    Adjacent,
    Neutral,
    Clashing,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoliaDecision {
    pub style: FoliaStyle,
    pub tempo: TempoMatch,
    pub key_relation: KeyRelation,
    pub length_scale: f64,
    pub body_end: f64,
    pub sounding_end: f64,
    pub reason: String,
}

/// Octave-fold a ratio into [1/sqrt(2), sqrt(2)].
pub fn fold_ratio(mut ratio: f64) -> f64 {
    if !ratio.is_finite() || ratio <= 0.0 {
        return 1.0;
    }
    let hi = std::f64::consts::SQRT_2;
    let lo = 1.0 / hi;
    while ratio > hi {
        ratio *= 0.5;
    }
    while ratio < lo {
        ratio *= 2.0;
    }
    ratio
}

/// Folia `tempoMatch` bounded to SPlayer's real `RATE_RANGE` (8% max pitch-preserved stretch).
pub fn tempo_match(from_bpm: Option<f64>, to_bpm: Option<f64>) -> TempoMatch {
    let (Some(a), Some(b)) = (from_bpm, to_bpm) else {
        return TempoMatch {
            relation: TempoRelation::Unknown,
            ratio: 1.0,
            stretch: 1.0,
        };
    };
    if a <= 0.0 || b <= 0.0 {
        return TempoMatch {
            relation: TempoRelation::Unknown,
            ratio: 1.0,
            stretch: 1.0,
        };
    }
    let ratio = fold_ratio(b / a);
    let dev = (ratio - 1.0).abs();
    let max_stretch = (*RATE_RANGE.end() - 1.0).min(0.12);
    if dev < LOCKED_DEVIATION {
        TempoMatch {
            relation: TempoRelation::Locked,
            ratio,
            stretch: if RATE_RANGE.contains(&ratio) {
                ratio
            } else {
                1.0
            },
        }
    } else if dev <= RAW_RATE_LIMIT && RATE_RANGE.contains(&ratio) {
        TempoMatch {
            relation: TempoRelation::Near,
            ratio,
            stretch: ratio,
        }
    } else if dev <= max_stretch && RATE_RANGE.contains(&ratio) {
        TempoMatch {
            relation: TempoRelation::Stretchable,
            ratio,
            stretch: ratio,
        }
    } else if dev <= DRIFT_LIMIT {
        TempoMatch {
            relation: TempoRelation::Drifting,
            ratio,
            stretch: 1.0,
        }
    } else {
        TempoMatch {
            relation: TempoRelation::Far,
            ratio,
            stretch: 1.0,
        }
    }
}

fn tempo_length_scale(rel: TempoRelation) -> f64 {
    match rel {
        TempoRelation::Locked => 1.3,
        TempoRelation::Near => 1.2,
        TempoRelation::Stretchable => 1.1,
        TempoRelation::Drifting => 0.6,
        TempoRelation::Far => 0.5,
        TempoRelation::Unknown => 1.0,
    }
}

/// True music-theory Camelot / Circle-of-Fifths key compatibility using Krumhansl-Kessler
/// chroma key estimates (`outro` of track A vs `intro` of track B, 0 MB ML).
fn music_key_relation(a: &TrackAnalysis, b: &TrackAnalysis) -> KeyRelation {
    match camelot_relation(a.key.as_ref(), b.key.as_ref()) {
        CamelotRelation::Compatible => KeyRelation::Compatible,
        CamelotRelation::Adjacent => KeyRelation::Adjacent,
        CamelotRelation::Neutral => KeyRelation::Neutral,
        CamelotRelation::Clashing => KeyRelation::Clashing,
        CamelotRelation::Unknown => KeyRelation::Unknown,
    }
}

fn key_length_scale(rel: KeyRelation) -> f64 {
    match rel {
        KeyRelation::Compatible | KeyRelation::Unknown => 1.0,
        KeyRelation::Adjacent => 0.85,
        KeyRelation::Neutral => 0.7,
        KeyRelation::Clashing => 0.4,
    }
}

/// Separate `sounding` (digital silence end) from `body` (where decay begins), capped at 10 s trim.
pub fn ends_of(track: &TrackAnalysis) -> (f64, f64) {
    let dur = f64::from(track.duration);
    let silence = f64::from(track.energy.trailing_silence).clamp(0.0, MAX_TRIMMED_TAIL_SEC);
    let sounding = (dur - silence).max(0.0);

    // Estimate decay start (`body`) from outro short-term loudness (-8 LU below p80).
    let body = track
        .outro
        .as_ref()
        .and_then(|outro| {
            let lufs = &outro.short_term_loudness;
            if lufs.len() < 16 {
                return None;
            }
            let mut sorted = lufs.clone();
            let rank = (sorted.len() - 1) * 8 / 10;
            let p80 = *sorted.select_nth_unstable_by(rank, f32::total_cmp).1;
            let last_loud = lufs.iter().rposition(|&v| v >= p80 - 8.0)?;
            let drop = sounding - (lufs.len() - 1 - last_loud) as f64 * 0.25;
            let trimmed = (sounding - drop).clamp(0.0, MAX_TRIMMED_TAIL_SEC);
            Some((sounding - trimmed).max(0.0))
        })
        .unwrap_or(sounding);

    (sounding, body)
}

/// Folia `alignEntry`: pick earliest incoming downbeat >= `earliest` whose bar phase aligns
/// with outgoing bar phase (`outgoing_bar_phase_wall_sec`).
pub fn align_entry_to_bar(
    earliest: f64,
    incoming_downbeats: &[f64],
    incoming_bar_period: f64,
    outgoing_bar_phase: f64,
) -> f64 {
    let Some(&first_bar) = incoming_downbeats.first() else {
        return earliest;
    };
    if incoming_bar_period <= 0.0 {
        return earliest;
    }
    let offset = first_bar.rem_euclid(incoming_bar_period);
    let bars_in = ((earliest - offset) / incoming_bar_period).ceil().max(0.0);
    let line = offset + bars_in * incoming_bar_period;
    let entry = line - outgoing_bar_phase;
    if entry >= earliest - 1e-4 {
        entry.max(0.0)
    } else {
        (entry + incoming_bar_period).max(0.0)
    }
}

/// Folia `toneTilt`: lightweight [-3, +3] dB mid/high tilt from outro vs intro band shares.
fn folia_tone_tilt(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> Option<BandMorph> {
    let mut morph = choose_morph(plan, outgoing, incoming)?;
    for d in &mut morph.db {
        *d = d.clamp(-MAX_TILT_DB, MAX_TILT_DB);
    }
    if plan.bass_swap.is_some() {
        morph.db[0] = 0.0;
    }
    (morph.db.iter().any(|d| d.abs() >= 1.0)).then_some(morph)
}

/// Plan a transition using Folia's simplified ordered rule architecture mapped onto SPlayer's
/// `CrossfadePlan`. Runs in < 1 ms with 0 search renders.
pub fn plan_folia_simple(
    config: &AutoMixConfig,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> (CrossfadePlan, FoliaDecision) {
    let (sounding_end, body_end) = ends_of(outgoing);
    let a_grid = outgoing.bpm.as_ref().and_then(|b| b.tail.as_ref());
    let b_grid = incoming.bpm.as_ref().and_then(|b| b.head.as_ref());

    let a_bpm = a_grid
        .filter(|g| g.period > 0.0 && g.stability >= PLACE_STABILITY)
        .map(|g| 60.0 / f64::from(g.period));
    let b_bpm = b_grid
        .filter(|g| g.period > 0.0 && g.stability >= PLACE_STABILITY)
        .map(|g| 60.0 / f64::from(g.period));
    let both_mix_steady = a_grid.is_some_and(|g| g.stability >= MIX_STABILITY)
        && b_grid.is_some_and(|g| g.stability >= MIX_STABILITY);

    let tempo = tempo_match(a_bpm, b_bpm);
    let key_relation = music_key_relation(outgoing, incoming);

    let lead_in = incoming
        .intro
        .as_ref()
        .map_or(0.0, |i| f64::from(i.quiet_intro_duration));
    let starts_hot = incoming.intro.as_ref().is_some_and(|i| {
        i.quiet_intro_duration < INTRO_SILENCE_SEC as f32 && i.intro_energy_ratio >= 0.8
    });
    let ends_hot = (sounding_end - body_end) < 1.5;
    let is_fade_out = outgoing.energy.is_fade_out
        || outgoing
            .outro
            .as_ref()
            .is_some_and(|o| o.outro_type == "fadeOut" && o.outro_confidence >= 0.6);

    // Ordered style selection (Folia `chooseTransitionStyle` order):
    let (style, extra_scale, reason) = if let Some(bpm) = a_bpm
        && starts_hot
        && !both_mix_steady
    {
        if lead_in >= 60.0 / bpm {
            (FoliaStyle::BeatCut, 1.0, "hot_start_beat_cut")
        } else {
            (
                FoliaStyle::BassSwap,
                HOT_START_SCALE,
                "hot_start_short_swap",
            )
        }
    } else if let Some(bpm) = a_bpm
        && tempo.relation == TempoRelation::Far
        && lead_in >= 60.0 / bpm
    {
        (FoliaStyle::BeatCut, 1.0, "far_tempo_beat_cut")
    } else if is_fade_out {
        (FoliaStyle::BassSwap, 1.0, "produced_fadeout_swap")
    } else if !ends_hot && (lead_in > INTRO_SILENCE_SEC || !starts_hot) {
        (FoliaStyle::TailRide, 1.0, "decay_tail_ride")
    } else if a_bpm.is_some() || b_bpm.is_some() {
        (FoliaStyle::BassSwap, 1.0, "default_bass_swap")
    } else {
        (FoliaStyle::PlainBlend, 1.0, "unmeasured_plain_blend")
    };

    let style_scale = match style {
        FoliaStyle::TailRide => 1.4,
        _ => 1.0,
    };
    let energy_step = (f64::from(outgoing.volume.estimated_lufs)
        - f64::from(incoming.volume.estimated_lufs))
    .abs()
    .min(ENERGY_STEP_CEILING_DB);
    let energy_scale = if style == FoliaStyle::BeatCut {
        1.0
    } else {
        1.0 + (energy_step / ENERGY_STEP_CEILING_DB) * ENERGY_STEP_SCALE
    };
    let length_scale = (key_length_scale(key_relation)
        * style_scale
        * extra_scale
        * tempo_length_scale(tempo.relation)
        * energy_scale)
        .max(0.25);

    let decision = FoliaDecision {
        style,
        tempo,
        key_relation,
        length_scale,
        body_end,
        sounding_end,
        reason: reason.to_string(),
    };

    let inc_gain = incoming_gain(config, 1.0, Some(outgoing), Some(incoming));
    let a_vocals = vocal_runs(outgoing, 0.8);
    let b_vocals = vocal_runs(incoming, 0.4);
    let last_sung = a_vocals
        .iter()
        .rev()
        .map(|r| r.1.min(sounding_end))
        .find(|&e| e > sounding_end - 60.0);

    // Folia asymmetric vocal window (`max(tailRoom, introRoom)` rather than `min`):
    // Only ONE side needs to vouch for being vocal-free to avoid stacked dual vocals.
    let vouch_for = |w: Option<f64>| w.filter(|&v| v >= MIN_CROSSFADE_DURATION);
    let tail_room = vouch_for(last_sung.map(|s| (sounding_end - s).max(0.0)));
    let intro_room = vouch_for(incoming.sections.as_ref().and_then(|secs| {
        secs.sections
            .iter()
            .find(|s| !matches!(s.section_type, SongSectionKind::Intro))
            .map(|s| f64::from(s.start))
            .filter(|&t| t > INTRO_SILENCE_SEC)
    }));
    let vocal_ceiling = match (tail_room, intro_room) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let together_frac = match style {
        FoliaStyle::BassSwap => 0.55_f32,
        FoliaStyle::TailRide => 0.50_f32,
        FoliaStyle::BeatCut | FoliaStyle::PlainBlend => 0.0_f32,
    };

    // 1. TailRide with measured sharp drop + quiet arrival -> RingOut arrival alignment.
    if style == FoliaStyle::TailRide
        && let (Some((drop, meet, step, ride)), Some(arrive)) =
            (departure(outgoing, incoming), arrival(incoming))
        && arrive >= MIN_LEAD_IN
        && sounding_end - drop <= MEET_MAX_TAIL
    {
        let start = Ride::start_before(ride.as_ref(), meet, arrive);
        let duration = Ride::played(ride.as_ref(), start, sounding_end);
        if start >= 0.0 && (MIN_CROSSFADE_DURATION..=AUTOMIX_MAX_OVERLAP_SEC).contains(&duration) {
            let handoff = (Ride::played(ride.as_ref(), start, drop.min(meet)) / duration)
                .clamp(0.05, 0.95) as f32;
            let landed = (arrive / duration).clamp(0.05, 1.0) as f32;
            let mut plan = CrossfadePlan {
                start_time: start,
                duration,
                incoming_gain_adjustment: inc_gain,
                overlap_headroom_db: DEFAULT_OVERLAP_HEADROOM_DB,
                curve: CrossfadeCurve::EqualPower,
                in_shape: 1.0,
                out_shape: 1.0,
                arc: EmotionalArc::Neutral,
                section_cue: None,
                outgoing_rate: ride.map_or(1.0, |r| r.rate),
                tempo_ramp: ride.map(|r| (r.from, r.to)),
                incoming_rate: 1.0,
                beat_synced: false,
                bass_swap: Some(arrival_swap(
                    handoff,
                    landed,
                    b_beat(incoming, step) / duration,
                )),
                morph: None,
                echo: None,
                style: FadeStyle::RingOut { handoff, landed },
                incoming_start: 0.0,
            };
            plan.morph = folia_tone_tilt(&plan, outgoing, incoming);
            let meet_info = crate::yukari::plan::Meet {
                swap: plan.bass_swap.unwrap(),
                beat: arrive,
                step,
            };
            plan.echo = echo_into_arrival(config, &plan, &meet_info);
            return (plan, decision);
        }
    }

    // 2. Beat-synced BassSwap / BeatMix when both grids are steady and tempo is matchable.
    let can_beat_mix = both_mix_steady
        && config.bpm_match
        && config.beat_align
        && matches!(
            tempo.relation,
            TempoRelation::Locked | TempoRelation::Near | TempoRelation::Stretchable
        );

    if can_beat_mix {
        let a = a_grid.unwrap();
        let b = b_grid.unwrap();
        let a_period = f64::from(a.period);
        let b_period = f64::from(b.period);
        let rate = tempo.stretch;
        let beat = a_period * glide_time(1.0, rate, 0.0, 1.0);
        let bar = 4.0 * beat;
        let a_dbs = downbeats(a);
        let b_dbs = downbeats(b);
        let a_end = a.beats.last().map_or(sounding_end, |&t| {
            (f64::from(t) + 0.5 * a_period).min(sounding_end)
        });
        let b_end = b.beats.last().map_or(f64::from(incoming.duration), |&t| {
            f64::from(t) + 0.5 * b_period
        });

        // Folia target overlap: 8 beats (2 bars) * 2 phrases scaled by `length_scale`,
        // quantized to BEAT_MIX_BARS and capped by 25s & asymmetric vocal-free room.
        let max_room =
            vocal_ceiling.map_or(AUTOMIX_MAX_OVERLAP_SEC, |c| c.min(AUTOMIX_MAX_OVERLAP_SEC));
        let wanted_secs = (beat * 16.0 * length_scale).clamp(2.0 * bar, max_room.max(2.0 * bar));
        let mut bar_order = BEAT_MIX_BARS;
        bar_order.sort_by(|&x, &y| {
            let dx = (x as f64 * bar - wanted_secs).abs();
            let dy = (y as f64 * bar - wanted_secs).abs();
            dx.total_cmp(&dy).then(x.cmp(&y))
        });

        let entry_floor = (lead_in - ENTRY_MARGIN_SEC).clamp(0.0, MAX_TRIMMED_TAIL_SEC);
        let b_first_db = b_dbs
            .iter()
            .copied()
            .find(|&t| t >= entry_floor - 0.05)
            .or_else(|| b_dbs.first().copied())
            .unwrap_or(0.0);

        for bars in bar_order {
            let duration = bars as f64 * bar;
            if duration < MIN_CROSSFADE_DURATION || duration > AUTOMIX_MAX_OVERLAP_SEC {
                continue;
            }
            let span = bars as f64 * 4.0 * a_period;
            let b_span = span / rate;
            if b_first_db + b_span > b_end {
                continue;
            }

            // Folia outgoing anchor: `min(latest, max(body_end, last_sung))`, snapped to section/bar.
            let latest = a_end - span;
            let anchor = latest.min(body_end.max(last_sung.unwrap_or(0.0)));
            let section_snap = outgoing.sections.as_ref().and_then(|secs| {
                secs.sections
                    .iter()
                    .filter(|s| {
                        matches!(
                            s.section_type,
                            SongSectionKind::Chorus
                                | SongSectionKind::Outro
                                | SongSectionKind::Verse
                        )
                    })
                    .flat_map(|s| [f64::from(s.start), f64::from(s.end)])
                    .filter(|&t| t <= latest + 0.05 && (t - anchor).abs() <= SECTION_SNAP_SEC)
                    .min_by(|x, y| (x - anchor).abs().total_cmp(&(y - anchor).abs()))
            });
            let target_exit = section_snap.unwrap_or(anchor);
            let Some(exit) = a_dbs
                .iter()
                .copied()
                .filter(|&t| t <= latest + 0.05 && t >= (sounding_end - 45.0).max(0.0))
                .min_by(|x, y| (x - target_exit).abs().total_cmp(&(y - target_exit).abs()))
            else {
                continue;
            };
            if last_sung.is_some_and(|end| end > exit + span + a_period.min(0.8)) {
                continue;
            }

            let a_ride = ((rate - 1.0).abs() > 1e-6).then_some(Ride {
                from: exit,
                to: exit + span,
                start: 1.0,
                rate,
            });
            let b_ride = a_ride.map(|_| Ride {
                from: b_first_db,
                to: b_first_db + b_span,
                start: 1.0 / rate,
                rate: 1.0,
            });

            // Handoff at midpoint bar line (or right after last vocal).
            let handoff_src =
                crate::sakuya::beat_plan::handoff_fraction(last_sung, exit, span, bars);
            let handoff = Ride::played(a_ride.as_ref(), exit, exit + handoff_src * span) / duration;
            let clash = vocal_clash(
                &a_vocals,
                &b_vocals,
                |tau| Ride::source_after(a_ride.as_ref(), exit, tau),
                |tau| Ride::source_after(b_ride.as_ref(), b_first_db, tau),
                duration * (handoff + 0.7 * (1.0 - handoff)),
            );
            if clash > MAX_VOCAL_CLASH {
                continue;
            }

            let ramp = SWAP_RAMP_SECONDS / duration;
            let mut plan = CrossfadePlan {
                start_time: exit,
                duration,
                incoming_gain_adjustment: inc_gain,
                overlap_headroom_db: DEFAULT_OVERLAP_HEADROOM_DB,
                curve: CrossfadeCurve::EqualPower,
                in_shape: 1.0,
                out_shape: 1.0,
                arc: EmotionalArc::Neutral,
                section_cue: section_snap,
                outgoing_rate: rate,
                tempo_ramp: a_ride.map(|r| (r.from, r.to)),
                incoming_rate: b_ride.map_or(1.0, |r| r.start),
                beat_synced: true,
                bass_swap: Some(BassSwap {
                    start: (handoff - ramp).max(0.0) as f32,
                    end: handoff as f32,
                }),
                morph: None,
                echo: None,
                style: if together_frac > 0.0 {
                    FadeStyle::PlateauMix {
                        handoff: handoff as f32,
                        together: together_frac,
                    }
                } else {
                    FadeStyle::BeatMix(handoff as f32)
                },
                incoming_start: b_first_db,
            };
            plan.morph = folia_tone_tilt(&plan, outgoing, incoming);
            plan.echo = choose_echo(config, outgoing, &plan);
            return (plan, decision);
        }
    }

    // 3. Unsynced Bar-Aligned or Body-Anchored Blend / BeatCut fallback.
    let duration = if let Some(bpm) = a_bpm {
        let bar = 4.0 * 60.0 / bpm;
        let wanted = if style == FoliaStyle::BeatCut {
            (2.0 * bar).min(4.0)
        } else {
            (bar * 4.0 * length_scale).clamp(2.0 * bar, AUTOMIX_MAX_OVERLAP_SEC)
        };
        BLEND_BARS
            .iter()
            .map(|&b| b as f64 * bar)
            .min_by(|x, y| (x - wanted).abs().total_cmp(&(y - wanted).abs()))
            .unwrap_or(AUTOMIX_DEFAULT_OVERLAP_SEC)
            .clamp(
                MIN_CROSSFADE_DURATION,
                (sounding_end / 4.0).max(MIN_CROSSFADE_DURATION),
            )
    } else {
        (AUTOMIX_DEFAULT_OVERLAP_SEC * length_scale).clamp(
            MIN_CROSSFADE_DURATION,
            (sounding_end / 4.0).max(MIN_CROSSFADE_DURATION),
        )
    };

    let latest = (sounding_end - duration).max(0.0);
    let anchor = latest.min(body_end.max(last_sung.unwrap_or(0.0)));
    let start_time = a_grid
        .filter(|g| g.stability >= PLACE_STABILITY)
        .and_then(|g| {
            downbeats(g)
                .into_iter()
                .filter(|&t| t <= latest + 0.05 && t >= (sounding_end - 45.0).max(0.0))
                .min_by(|x, y| (x - anchor).abs().total_cmp(&(y - anchor).abs()))
        })
        .unwrap_or(anchor)
        .clamp(0.0, latest);

    let entry_floor = (lead_in - ENTRY_MARGIN_SEC).clamp(0.0, MAX_TRIMMED_TAIL_SEC);
    let incoming_start = b_grid
        .filter(|g| g.stability >= PLACE_STABILITY)
        .and_then(|g| downbeats(g).into_iter().find(|&t| t >= entry_floor - 0.05))
        .unwrap_or(0.0)
        .min((f64::from(incoming.duration) - duration).max(0.0));

    let bass_swap = if style == FoliaStyle::PlainBlend || style == FoliaStyle::BeatCut {
        None
    } else {
        Some(BassSwap::MIDDLE)
    };
    let echo = if style == FoliaStyle::BeatCut && config.transition_effects {
        let delay = a_bpm.map_or(0.32, |bpm| {
            (30.0 / bpm).clamp(0.16, f64::from(ECHO_MAX_DELAY))
        }) as f32;
        Some(EchoOut {
            delay,
            feedback: 0.35,
            cutoff_hz: 3_000.0,
            wet: 0.28,
            start: 0.0,
            attack: 0.15,
            duration: (duration as f32 * 0.6).clamp(1.0, 3.0),
        })
    } else {
        None
    };

    let mut plan = CrossfadePlan {
        start_time,
        duration,
        incoming_gain_adjustment: inc_gain,
        overlap_headroom_db: DEFAULT_OVERLAP_HEADROOM_DB,
        curve: if style == FoliaStyle::TailRide {
            CrossfadeCurve::SCurve
        } else {
            CrossfadeCurve::EqualPower
        },
        in_shape: 1.0,
        out_shape: 1.0,
        arc: EmotionalArc::Neutral,
        section_cue: None,
        outgoing_rate: 1.0,
        tempo_ramp: None,
        incoming_rate: 1.0,
        beat_synced: false,
        bass_swap,
        morph: None,
        echo,
        style: if together_frac > 0.0 {
            FadeStyle::PlateauMix {
                handoff: 0.5,
                together: together_frac,
            }
        } else {
            FadeStyle::Blend
        },
        incoming_start,
    };
    plan.morph = if style == FoliaStyle::PlainBlend || style == FoliaStyle::BeatCut {
        None
    } else {
        folia_tone_tilt(&plan, outgoing, incoming)
    };
    if plan.echo.is_none() {
        plan.echo = choose_echo(config, outgoing, &plan);
    }

    (plan, decision)
}

/// Hybrid deterministic planner (0 search, < 1 ms, 1 render — identical overhead to
/// SPlayer's `CurrentPlanner`).
///
/// Combines the two empirically strongest zero-search primitives identified by Blind ML evaluation:
/// 1. When both grids are steady (`>= MIX_STABILITY`) and tempo is matchable, runs SPlayer's
///    5-bar `beat_plan::align` (with `PairScore` selection), bounded by Folia's `body` decay
///    ceiling (`AUTOMIX_MAX_OVERLAP_SEC` & `length_scale`) so beat-mixes never stretch across
///    a fade-out decay, and caps any `BandMorph` to Folia's gentle `[-3, +3] dB` tilt.
/// 2. On tempo gaps, fade-out decays, hard endings, RingOut arrivals, and gridless tracks,
///    uses Folia's clean ordered style rules (`body/sounding`, `length_scale`, `beatCut` +
///    echo throw, `tailRide`/`RingOut`, clean `plainBlend`).
pub fn plan_folia_splayer_hybrid(
    config: &AutoMixConfig,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> (CrossfadePlan, FoliaDecision) {
    let (folia_plan, decision) = plan_folia_simple(config, outgoing, incoming);

    let a_grid = outgoing.bpm.as_ref().and_then(|b| b.tail.as_ref());
    let b_grid = incoming.bpm.as_ref().and_then(|b| b.head.as_ref());
    let both_mix_steady = a_grid.is_some_and(|g| g.stability >= MIX_STABILITY)
        && b_grid.is_some_and(|g| g.stability >= MIX_STABILITY);
    let tempo_matchable = matches!(
        decision.tempo.relation,
        TempoRelation::Locked | TempoRelation::Near | TempoRelation::Stretchable
    );
    let is_decay_outro = (decision.sounding_end - decision.body_end) >= 2.5
        || outgoing.energy.is_fade_out
        || outgoing
            .outro
            .as_ref()
            .is_some_and(|o| o.outro_type == "fadeOut" && o.outro_confidence >= 0.6);

    if both_mix_steady
        && tempo_matchable
        && !is_decay_outro
        && config.bpm_match
        && config.beat_align
    {
        let (baseline, effective_end, placed) =
            crate::yukari::plan::compute_pre_align_baseline(config, outgoing, incoming, 1.0);
        // Cap overlap duration cleanly at 12 s (4-8 bars) to prevent muddy 16-bar superposition.
        let cap = (config.crossfade_duration * 1.5 * decision.length_scale)
            .clamp(6.0, 12.0)
            .min(AUTOMIX_MAX_OVERLAP_SEC);
        let bounded_placed = placed
            .map(|(drop, c)| (drop, c.min(cap)))
            .or(Some((decision.body_end, cap)));
        if let Some(mut beat_plan) = crate::sakuya::beat_plan::align(
            &baseline,
            outgoing,
            incoming,
            effective_end,
            config.bpm_match,
            config.crossfade_duration,
            bounded_placed,
        ) && beat_plan.beat_synced
        {
            beat_plan.morph = folia_tone_tilt(&beat_plan, outgoing, incoming);
            beat_plan.echo = choose_echo(config, outgoing, &beat_plan);
            return (beat_plan, decision);
        }
    }

    (folia_plan, decision)
}
