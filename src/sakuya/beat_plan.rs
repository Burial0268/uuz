//! Paired beat plans ported faithfully from SPlayer `audio-backend/src/player/automix/beat_plan.rs`.

use serde::{Deserialize, Serialize};
use uuz_saa::{BeatRegion, TrackAnalysis};

use super::tempo::{RATE_RANGE, glide_time};
use crate::reimu::mixer::{BassSwap, FadeStyle};
use crate::reimu::types::CrossfadeCurve;
use crate::yukari::plan::{CrossfadePlan, PairScore, Ride, score_pair_candidate, vocal_runs};

pub const MAX_OVERLAP: f64 = 40.0;
pub const MIN_TARGET: f64 = 8.0;
pub const BEAT_MIX_BARS: [usize; 5] = [16, 8, 4, 3, 2];
pub const BLEND_BARS: [usize; 3] = [8, 4, 2];
pub const MAX_VOCAL_CLASH: f64 = 1.0;
pub const EXIT_WINDOW: f64 = 45.0;
pub const SWAP_RAMP_SECONDS: f64 = 0.03;
pub const MIX_STABILITY: f32 = 0.9;
pub const PLACE_STABILITY: f32 = 0.7;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignDiagnostic {
    pub candidates_evaluated: usize,
    pub accepted: usize,
    pub synced: bool,
    pub rate: f64,
    pub chosen_bars: Option<usize>,
    pub top_level_refusal: Option<String>,
    pub refused_bars: Vec<(usize, String)>,
}

pub fn align(
    baseline: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
    allow_tempo: bool,
    crossfade_duration: f64,
    placed: Option<(f64, f64)>,
) -> Option<CrossfadePlan> {
    align_with_diagnostics(
        baseline,
        outgoing,
        incoming,
        effective_end,
        allow_tempo,
        crossfade_duration,
        placed,
    )
    .0
    .map(|(plan, _)| plan)
}

pub fn align_with_diagnostics(
    baseline: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
    allow_tempo: bool,
    crossfade_duration: f64,
    placed: Option<(f64, f64)>,
) -> (Option<(CrossfadePlan, PairScore)>, AlignDiagnostic) {
    let mut diag = AlignDiagnostic {
        candidates_evaluated: 0,
        accepted: 0,
        synced: false,
        rate: 1.0,
        chosen_bars: None,
        top_level_refusal: None,
        refused_bars: Vec::new(),
    };

    let Some(a) = outgoing.bpm.as_ref().and_then(|bpm| bpm.tail.as_ref()) else {
        diag.top_level_refusal = Some("outgoing_tail_grid_missing".into());
        return (None, diag);
    };
    let Some(b) = incoming.bpm.as_ref().and_then(|bpm| bpm.head.as_ref()) else {
        diag.top_level_refusal = Some("incoming_head_grid_missing".into());
        return (None, diag);
    };
    let stability = a.stability.min(b.stability);
    if stability < PLACE_STABILITY || a.period <= 0.0 || b.period <= 0.0 {
        diag.top_level_refusal = Some("grid_unsteady".into());
        return (None, diag);
    }
    let (a_period, b_period) = (f64::from(a.period), f64::from(b.period));
    let Some(folded_rate) = folded_rate_for_periods(a_period, b_period) else {
        diag.top_level_refusal = Some("invalid_period".into());
        return (None, diag);
    };
    let (rate, synced) = if allow_tempo && RATE_RANGE.contains(&folded_rate) {
        (folded_rate, true)
    } else {
        (1.0, (folded_rate - 1.0).abs() <= 0.001 + 1e-6)
    };
    diag.rate = rate;
    diag.synced = synced;
    if synced && stability < MIX_STABILITY {
        diag.top_level_refusal = Some("beat_grid_stability".into());
        return (None, diag);
    }
    let bar_counts: &[usize] = if synced { &BEAT_MIX_BARS } else { &BLEND_BARS };
    let Some(a_last) = a.beats.last() else {
        diag.top_level_refusal = Some("outgoing_grid_empty".into());
        return (None, diag);
    };
    let Some(b_last) = b.beats.last() else {
        diag.top_level_refusal = Some("incoming_grid_empty".into());
        return (None, diag);
    };

    let a_end = (f64::from(*a_last) + a_period * 0.5).min(effective_end);
    let b_end = f64::from(*b_last) + b_period * 0.5;
    let a_downbeats = downbeats(a);
    let b_downbeats = downbeats(b);
    let phrase = phrase_anchor(outgoing, &a_downbeats, a.downbeat.is_some());
    let a_vocals = vocal_runs(outgoing, 0.8);
    let b_vocals = vocal_runs(incoming, 0.4);
    let beat = a_period * glide_time(1.0, rate, 0.0, 1.0);
    let bar = 4.0 * beat;
    let last_line = a_vocals
        .iter()
        .rev()
        .map(|run| run.1.min(effective_end))
        .find(|end| *end > effective_end - 60.0);
    let Some(first_b) = b_downbeats.first().copied() else {
        diag.top_level_refusal = Some("incoming_downbeat_missing".into());
        return (None, diag);
    };
    let first_line_b = b_vocals
        .iter()
        .map(|run| run.0)
        .find(|start| *start >= first_b - 0.5);
    let tolerance = a_period.min(0.8);
    let target = (crossfade_duration * 2.0)
        .clamp(MIN_TARGET, MAX_OVERLAP)
        .min(placed.map_or(MAX_OVERLAP, |(_, cap)| cap));
    let target_start = baseline
        .section_cue
        .unwrap_or_else(|| (effective_end - target).max(0.0));

    let mut order = [0usize; BEAT_MIX_BARS.len()];
    let order = &mut order[..bar_counts.len()];
    order.copy_from_slice(bar_counts);
    order.sort_unstable_by(|x, y| {
        let off = |bars: usize| (bars as f64 * bar - target).abs();
        off(*x).total_cmp(&off(*y)).then(x.cmp(y))
    });

    let mut best: Option<(CrossfadePlan, PairScore, usize)> = None;
    for &bars in order.iter() {
        diag.candidates_evaluated += 1;
        let duration = bars as f64 * bar;
        if !(2.0..=MAX_OVERLAP).contains(&duration)
            || placed.is_some_and(|(_, cap)| duration > cap + 1e-6)
        {
            diag.refused_bars.push((bars, "overlap_length".into()));
            continue;
        }
        let span = bars as f64 * 4.0 * a_period;
        let b_span = if synced { span / rate } else { duration };
        let hold = placed.map(|(drop, _)| drop - bar);
        let entry = choose_entry(&b_downbeats, first_line_b, duration, bar, incoming.duration);
        if entry + b_span > b_end {
            diag.refused_bars.push((bars, "past_incoming_grid".into()));
            continue;
        }
        let Some(exit) = choose_exit(
            &a_downbeats,
            phrase,
            baseline,
            effective_end,
            hold.map_or(0.0, |hold| hold - span),
            a_end - span,
            bar,
        ) else {
            diag.refused_bars.push((bars, "no_exit_bar".into()));
            continue;
        };
        if last_line.is_some_and(|end| end > exit + span + tolerance) {
            diag.refused_bars
                .push((bars, "a_sings_past_overlap".into()));
            continue;
        }
        let a_ride = ((rate - 1.0).abs() > 1e-6).then_some(Ride {
            from: exit,
            to: exit + span,
            start: 1.0,
            rate,
        });
        let b_ride = a_ride.map(|_| Ride {
            from: entry,
            to: entry + b_span,
            start: 1.0 / rate,
            rate: 1.0,
        });
        let handoff = handoff_fraction(last_line, exit, span, bars);
        let handoff = hold.map_or(handoff, |hold| handoff.max((hold - exit) / span).min(0.95));
        let handoff = Ride::played(a_ride.as_ref(), exit, exit + handoff * span) / duration;
        let audible = duration * (handoff + 0.7 * (1.0 - handoff));
        let a_at = |tau| Ride::source_after(a_ride.as_ref(), exit, tau);
        let b_at = |tau| Ride::source_after(b_ride.as_ref(), entry, tau);
        let vocal_clash_seconds = vocal_clash(&a_vocals, &b_vocals, a_at, b_at, audible);
        if vocal_clash_seconds > MAX_VOCAL_CLASH {
            diag.refused_bars.push((bars, "vocal_clash".into()));
            continue;
        }
        let mut plan = baseline.clone();
        plan.start_time = exit;
        plan.duration = duration;
        plan.outgoing_rate = rate;
        plan.tempo_ramp = a_ride.map(|ride| (ride.from, ride.to));
        plan.incoming_rate = b_ride.map_or(1.0, |ride| ride.start);
        plan.incoming_start = entry;
        plan.in_shape = 1.0;
        plan.out_shape = 1.0;
        if synced {
            plan.beat_synced = true;
            plan.style = FadeStyle::BeatMix(handoff as f32);
            let ramp = SWAP_RAMP_SECONDS / duration;
            plan.bass_swap = Some(BassSwap {
                start: (handoff - ramp) as f32,
                end: handoff as f32,
            });
        } else {
            plan.beat_synced = false;
            plan.style = FadeStyle::Blend;
            plan.curve = CrossfadeCurve::EqualPower;
            plan.bass_swap = Some(BassSwap::MIDDLE);
        }
        diag.accepted += 1;
        let score = score_pair_candidate(
            &plan,
            outgoing,
            incoming,
            a,
            b,
            target_start,
            vocal_clash_seconds,
        );
        let replace = best
            .as_ref()
            .is_none_or(|(_, previous, _)| score.total < previous.total);
        if replace {
            best = Some((plan, score, bars));
        }
    }

    match best {
        Some((plan, score, bars)) => {
            diag.chosen_bars = Some(bars);
            (Some((plan, score)), diag)
        }
        None => (None, diag),
    }
}

pub fn folded_rate_for_periods(a_period: f64, b_period: f64) -> Option<f64> {
    if a_period <= 0.0 || b_period <= 0.0 {
        return None;
    }
    [0.5, 1.0, 2.0]
        .into_iter()
        .map(|fold| a_period / (b_period * fold))
        .min_by(|left, right| left.ln().abs().total_cmp(&right.ln().abs()))
}

pub fn downbeats(grid: &BeatRegion) -> Vec<f64> {
    let (first, step) = grid.downbeat.map_or((0, 1), |d| (usize::from(d), 4));
    grid.beats
        .iter()
        .skip(first)
        .step_by(step)
        .map(|t| f64::from(*t))
        .collect()
}

pub fn phrase_anchor(track: &TrackAnalysis, downbeats: &[f64], bars_known: bool) -> Option<usize> {
    if !bars_known {
        return None;
    }
    let outro = track
        .outro
        .as_ref()
        .and_then(|outro| outro.outro_section_start)
        .map(f64::from)
        .or_else(|| {
            (track.energy.outro_start_offset > 0.0)
                .then(|| f64::from(track.duration - track.energy.outro_start_offset))
        })?;
    downbeats.iter().position(|t| *t >= outro - 0.05)
}

fn choose_exit(
    downbeats: &[f64],
    phrase: Option<usize>,
    baseline: &CrossfadePlan,
    effective_end: f64,
    floor: f64,
    latest: f64,
    bar: f64,
) -> Option<f64> {
    let earliest = (effective_end - EXIT_WINDOW).max(floor).max(0.0);
    let candidates = downbeats
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, t)| *t <= latest + 0.05);
    if let Some(cue) = baseline.section_cue {
        return candidates
            .map(|(_, t)| t)
            .filter(|t| (t - cue).abs() <= bar)
            .min_by(|a, b| (a - cue).abs().total_cmp(&(b - cue).abs()));
    }
    let candidates: Vec<(usize, f64)> = candidates.filter(|(_, t)| *t >= earliest).collect();
    phrase
        .and_then(|p| {
            candidates
                .iter()
                .rev()
                .find(|(i, _)| (*i as isize - p as isize).rem_euclid(4) == 0)
        })
        .or(candidates.last())
        .map(|(_, t)| *t)
}

fn choose_entry(
    downbeats: &[f64],
    first_line: Option<f64>,
    duration: f64,
    bar: f64,
    track_duration: f32,
) -> f64 {
    let first = downbeats[0];
    let Some(line) = first_line.filter(|line| line - first >= duration + 2.0 * bar) else {
        return first;
    };
    downbeats
        .iter()
        .rev()
        .copied()
        .find(|t| *t <= line - duration + 0.25 * bar && *t > first + bar)
        .filter(|t| *t <= 0.4 * f64::from(track_duration))
        .unwrap_or(first)
}

pub fn handoff_fraction(last_line: Option<f64>, exit: f64, span: f64, bars: usize) -> f64 {
    let wanted = last_line
        .filter(|end| *end > exit)
        .map_or(0.5, |end| ((end - exit) / span).clamp(0.5, 0.9));
    let bars = bars as f64;
    let latest = (bars - 1.0) / bars;
    ((wanted * bars).ceil() / bars)
        .min(latest)
        .max(0.5_f64.min(latest))
}

pub fn vocal_clash(
    a: &[(f64, f64)],
    b: &[(f64, f64)],
    a_at: impl Fn(f64) -> f64,
    b_at: impl Fn(f64) -> f64,
    audible: f64,
) -> f64 {
    const STEP: f64 = 0.1;
    let sings = |runs: &[(f64, f64)], t: f64| runs.iter().any(|(from, to)| t >= *from && t < *to);
    (0..(audible / STEP) as usize)
        .map(|i| i as f64 * STEP)
        .filter(|tau| sings(a, a_at(*tau)) && sings(b, b_at(*tau)))
        .count() as f64
        * STEP
}
