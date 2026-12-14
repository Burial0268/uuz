//! Stage 1: Typed Mixing Primitives Genome, CueTable, pure decode/validate/canonicalize,
//! and exact search-space census.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use uuz_saa::TrackAnalysis;

use super::plan::{
    self, CrossfadePlan, MEET_MAX_TAIL, MIN_CROSSFADE_DURATION, MIN_LEAD_IN, PairScore, Ride,
    arrival, arrival_swap, b_beat, build_time_based_plan, choose_bass_swap, choose_echo,
    choose_morph, clamp_plan_to_content, compute_pre_align_baseline, departure, echo_into_arrival,
    hold_for_last_vocal, longest_fade, meet_on_arrival, overlap_windows, score_pair_candidate,
    score_plan_any_grid, shape_for_pair, vocal_runs,
};
use crate::reimu::mixer::{BassSwap, FadeStyle};
use crate::reimu::types::{AutoMixConfig, CrossfadeCurve};
use crate::sakuya::beat_plan::{
    self, EXIT_WINDOW, MAX_OVERLAP, MAX_VOCAL_CLASH, MIX_STABILITY, PLACE_STABILITY,
    SWAP_RAMP_SECONDS, downbeats, folded_rate_for_periods, vocal_clash,
};
use crate::sakuya::tempo::{RATE_RANGE, glide_time};

// ─── Cue Tables (stable IDs; seconds never enter mutation) ───────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutgoingCueId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IncomingCueId(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutgoingCueSource {
    TailDownbeat,
    SectionBoundary,
    MixCandidate,
    PreAlignBaseline,
    DepartureDrop,
    TimeCrossfade,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncomingCueSource {
    TrackStart,
    HeadDownbeat,
    SectionBoundary,
    Arrival,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutgoingCue {
    pub id: OutgoingCueId,
    pub time: f64,
    pub source: OutgoingCueSource,
    /// True if this cue aligns with the outgoing tail beat/downbeat grid.
    pub on_tail_grid: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncomingCue {
    pub id: IncomingCueId,
    pub time: f64,
    pub source: IncomingCueSource,
    /// True if this cue aligns with the incoming head beat/downbeat grid.
    pub on_head_grid: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CueTable {
    pub outgoing: Vec<OutgoingCue>,
    pub incoming: Vec<IncomingCue>,
}

/// Pair planning context shared by decode/validate and all search algorithms.
pub struct PairPlanningContext<'a> {
    pub config: &'a AutoMixConfig,
    pub outgoing: &'a TrackAnalysis,
    pub incoming: &'a TrackAnalysis,
    pub effective_end: f64,
    pub pre_align_baseline: CrossfadePlan,
    pub placed: Option<(f64, f64)>,
    pub cues: CueTable,
    pub a_vocals: Vec<(f64, f64)>,
    pub b_vocals: Vec<(f64, f64)>,
    pub last_line_a: Option<f64>,
    pub target_start: f64,
}

impl<'a> PairPlanningContext<'a> {
    pub fn build(
        config: &'a AutoMixConfig,
        outgoing: &'a TrackAnalysis,
        incoming: &'a TrackAnalysis,
    ) -> Self {
        let (pre_align_baseline, effective_end, placed) =
            compute_pre_align_baseline(config, outgoing, incoming, 1.0);
        let cues = build_cue_table(
            config,
            outgoing,
            incoming,
            effective_end,
            &pre_align_baseline,
        );
        let a_vocals = vocal_runs(outgoing, 0.8);
        let b_vocals = vocal_runs(incoming, 0.4);
        let last_line_a = a_vocals
            .iter()
            .rev()
            .map(|run| run.1.min(effective_end))
            .find(|end| *end > effective_end - 60.0);
        let target = (config.crossfade_duration * 2.0)
            .clamp(beat_plan::MIN_TARGET, MAX_OVERLAP)
            .min(placed.map_or(MAX_OVERLAP, |(_, cap)| cap));
        let target_start = pre_align_baseline
            .section_cue
            .unwrap_or_else(|| (effective_end - target).max(0.0));
        Self {
            config,
            outgoing,
            incoming,
            effective_end,
            pre_align_baseline,
            placed,
            cues,
            a_vocals,
            b_vocals,
            last_line_a,
            target_start,
        }
    }

    pub fn outgoing_cue(&self, id: OutgoingCueId) -> Option<&OutgoingCue> {
        self.cues.outgoing.get(id.0 as usize)
    }

    pub fn incoming_cue(&self, id: IncomingCueId) -> Option<&IncomingCue> {
        self.cues.incoming.get(id.0 as usize)
    }
}

fn build_cue_table(
    config: &AutoMixConfig,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
    pre_align: &CrossfadePlan,
) -> CueTable {
    let mut raw_out: Vec<(f64, OutgoingCueSource, bool)> = Vec::new();
    let earliest_exit = (effective_end - EXIT_WINDOW).max(0.0);

    // 1. Outgoing tail downbeats / beats in the exit window.
    if let Some(a_grid) = outgoing.bpm.as_ref().and_then(|b| b.tail.as_ref()) {
        for t in downbeats(a_grid) {
            if t >= earliest_exit - 0.05 && t <= effective_end {
                raw_out.push((t, OutgoingCueSource::TailDownbeat, true));
            }
        }
    }
    // 2. Section boundaries & bar-synchronous orchestration step cues inside exit window.
    if let Some(sections) = outgoing.sections.as_ref() {
        for sec in &sections.sections {
            for t in [f64::from(sec.start), f64::from(sec.end)] {
                if t >= earliest_exit && t <= effective_end - MIN_CROSSFADE_DURATION {
                    raw_out.push((t, OutgoingCueSource::SectionBoundary, false));
                }
            }
        }
    }
    if let Some(bs) = outgoing.bar_structure.as_ref() {
        for cue in &bs.tail_phrase_cues {
            let t = f64::from(cue.time_secs);
            if cue.strength >= 0.35
                && t >= earliest_exit
                && t <= effective_end - MIN_CROSSFADE_DURATION
            {
                raw_out.push((t, OutgoingCueSource::SectionBoundary, true));
            }
        }
    }
    // 3. Mix candidates inside exit window.
    if let Some(mix) = outgoing.mix_candidates.as_ref() {
        for c in &mix.candidates {
            let t = f64::from(c.time);
            if t >= earliest_exit && t <= effective_end - MIN_CROSSFADE_DURATION {
                raw_out.push((t, OutgoingCueSource::MixCandidate, false));
            }
        }
    }
    // 4. Pre-align baseline start (clamped) & departure drop & time-crossfade start.
    let clamped_base = clamp_plan_to_content(pre_align.clone(), effective_end);
    raw_out.push((
        clamped_base.start_time,
        OutgoingCueSource::PreAlignBaseline,
        false,
    ));
    if let Some((drop, _, _, _)) = departure(outgoing, incoming) {
        raw_out.push((drop, OutgoingCueSource::DepartureDrop, false));
    }
    let time_plan = build_time_based_plan(config, f64::from(outgoing.duration));
    raw_out.push((
        time_plan.start_time,
        OutgoingCueSource::TimeCrossfade,
        false,
    ));

    // Sort by time and deduplicate within 1 ms (preserving on_tail_grid=true if any match is on grid).
    raw_out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.2.cmp(&a.2)));
    let mut outgoing_cues: Vec<OutgoingCue> = Vec::new();
    for (time, source, on_grid) in raw_out {
        if !time.is_finite() || time < 0.0 || time > f64::from(outgoing.duration) {
            continue;
        }
        if let Some(last) = outgoing_cues.last_mut()
            && (last.time - time).abs() < 1e-3
        {
            last.on_tail_grid |= on_grid;
            continue;
        }
        let id = OutgoingCueId(outgoing_cues.len() as u16);
        outgoing_cues.push(OutgoingCue {
            id,
            time,
            source,
            on_tail_grid: on_grid,
        });
    }

    // Incoming cues:
    let mut raw_in: Vec<(f64, IncomingCueSource, bool)> = Vec::new();
    raw_in.push((0.0, IncomingCueSource::TrackStart, false));
    let max_entry = 0.4 * f64::from(incoming.duration);

    if let Some(b_grid) = incoming.bpm.as_ref().and_then(|b| b.head.as_ref()) {
        for t in downbeats(b_grid) {
            if t >= 0.0 && t <= max_entry + 1e-6 {
                raw_in.push((t, IncomingCueSource::HeadDownbeat, true));
            }
        }
    }
    if let Some(sections) = incoming.sections.as_ref() {
        for sec in &sections.sections {
            let t = f64::from(sec.start);
            if t >= 0.0 && t <= max_entry {
                raw_in.push((t, IncomingCueSource::SectionBoundary, false));
            }
        }
    }
    if let Some(bs) = incoming.bar_structure.as_ref() {
        for cue in &bs.head_phrase_cues {
            let t = f64::from(cue.time_secs);
            if cue.strength >= 0.35 && t >= 0.0 && t <= max_entry {
                raw_in.push((t, IncomingCueSource::SectionBoundary, true));
            }
        }
    }
    if let Some(arrive) = arrival(incoming)
        && arrive >= 0.0
        && arrive <= max_entry
    {
        raw_in.push((arrive, IncomingCueSource::Arrival, false));
    }

    raw_in.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.2.cmp(&a.2)));
    let mut incoming_cues: Vec<IncomingCue> = Vec::new();
    for (time, source, on_grid) in raw_in {
        if !time.is_finite() || time < 0.0 || time > f64::from(incoming.duration) {
            continue;
        }
        if let Some(last) = incoming_cues.last_mut()
            && (last.time - time).abs() < 1e-3
        {
            last.on_head_grid |= on_grid;
            continue;
        }
        let id = IncomingCueId(incoming_cues.len() as u16);
        incoming_cues.push(IncomingCue {
            id,
            time,
            source,
            on_head_grid: on_grid,
        });
    }

    CueTable {
        outgoing: outgoing_cues,
        incoming: incoming_cues,
    }
}

// ─── Finite-Domain Typed Genome ──────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RecipeKind {
    BeatMix,
    Blend,
    Handoff,
    RingOut,
}

impl RecipeKind {
    pub const ALL: [Self; 4] = [Self::BeatMix, Self::Blend, Self::Handoff, Self::RingOut];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BeatMixBars {
    Bars2 = 2,
    Bars3 = 3,
    Bars4 = 4,
    Bars8 = 8,
    Bars16 = 16,
}

impl BeatMixBars {
    pub const ALL: [Self; 5] = [
        Self::Bars2,
        Self::Bars3,
        Self::Bars4,
        Self::Bars8,
        Self::Bars16,
    ];
    pub fn count(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BlendBars {
    Bars2 = 2,
    Bars4 = 4,
    Bars8 = 8,
}

impl BlendBars {
    pub const ALL: [Self; 3] = [Self::Bars2, Self::Bars4, Self::Bars8];
    pub fn count(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BlendDuration {
    /// Bar-counted blend over valid grids (`BLEND_BARS`).
    Bars(BlendBars),
    /// Exact pre-align rule-derived duration (covers fallback planner output).
    BaselineRule,
    /// Ordinary time-based crossfade duration (covers TimeCrossfade fallback).
    TimeCrossfade,
    /// Discrete fallback durations (seconds) when operating without beat grids.
    FixedSeconds(u8),
}

impl BlendDuration {
    pub const ALL: [Self; 10] = [
        Self::Bars(BlendBars::Bars2),
        Self::Bars(BlendBars::Bars4),
        Self::Bars(BlendBars::Bars8),
        Self::BaselineRule,
        Self::TimeCrossfade,
        Self::FixedSeconds(2),
        Self::FixedSeconds(4),
        Self::FixedSeconds(6),
        Self::FixedSeconds(8),
        Self::FixedSeconds(12),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HandoffSlot {
    /// BeatMix bar line (1..bars).
    BarLine(u8),
    /// Folia-inspired plateau BeatMix centered on bar line `k` (`together = 0.50` equal-power hold).
    PlateauBarLine(u8),
    /// Measured decay hold floor (when `placed` lifts BeatMix handoff off a bar line).
    MeasuredHold,
    /// Quantized handoff fraction in tenths (`2..=8`, i.e. 0.2..=0.8) for Handoff recipe.
    FractionTenths(u8),
    /// Exact `hold_for_last_vocal` rule for Handoff recipe.
    MeasuredVocalHold,
}

impl HandoffSlot {
    pub fn beatmix_slots_for(bars: BeatMixBars) -> Vec<Self> {
        let mut out: Vec<Self> = (1..bars.count() as u8).map(Self::BarLine).collect();
        out.push(Self::MeasuredHold);
        out
    }

    pub const HANDOFF_SLOTS: [Self; 8] = [
        Self::FractionTenths(2),
        Self::FractionTenths(3),
        Self::FractionTenths(4),
        Self::FractionTenths(5),
        Self::FractionTenths(6),
        Self::FractionTenths(7),
        Self::FractionTenths(8),
        Self::MeasuredVocalHold,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TempoChoice {
    Original,
    FoldedMatch,
    /// Minimal-intervention outgoing-only tempo match: ramps outgoing A smoothly over 1 bar
    /// BEFORE the overlap so incoming track B enters at 100% lossless native speed (`1.0x`).
    OutgoingOnly,
}

impl TempoChoice {
    pub const ALL: [Self; 2] = [Self::Original, Self::FoldedMatch];
    pub const ALL_EXTENDED: [Self; 3] = [Self::Original, Self::FoldedMatch, Self::OutgoingOnly];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BassSwapChoice {
    Off,
    Middle,
    AutoRule,
    /// Folia-inspired `bassSwap` plateau mix (`together = 0.55` equal-power hold + low-end handover).
    PlateauSwap,
}

impl BassSwapChoice {
    pub const ALL: [Self; 3] = [Self::Off, Self::Middle, Self::AutoRule];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RingOutDuration {
    MeasuredTail,
    Sec1,
    Sec2,
    Sec3,
    Sec4,
}

impl RingOutDuration {
    pub const ALL: [Self; 5] = [
        Self::MeasuredTail,
        Self::Sec1,
        Self::Sec2,
        Self::Sec3,
        Self::Sec4,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransitionGenome {
    BeatMix {
        exit_cue: OutgoingCueId,
        entry_cue: IncomingCueId,
        bars: BeatMixBars,
        handoff: HandoffSlot,
        tempo: TempoChoice,
    },
    Blend {
        exit_cue: OutgoingCueId,
        entry_cue: IncomingCueId,
        duration: BlendDuration,
        bass_swap: BassSwapChoice,
    },
    Handoff {
        exit_cue: OutgoingCueId,
        entry_cue: IncomingCueId,
        duration: BlendDuration,
        handoff: HandoffSlot,
    },
    RingOut {
        drop_cue: OutgoingCueId,
        entry_cue: IncomingCueId,
        tail: RingOutDuration,
    },
}

impl TransitionGenome {
    pub fn recipe(&self) -> RecipeKind {
        match self {
            Self::BeatMix { .. } => RecipeKind::BeatMix,
            Self::Blend { .. } => RecipeKind::Blend,
            Self::Handoff { .. } => RecipeKind::Handoff,
            Self::RingOut { .. } => RecipeKind::RingOut,
        }
    }

    pub fn exit_cue(&self) -> OutgoingCueId {
        match *self {
            Self::BeatMix { exit_cue, .. }
            | Self::Blend { exit_cue, .. }
            | Self::Handoff { exit_cue, .. } => exit_cue,
            Self::RingOut { drop_cue, .. } => drop_cue,
        }
    }

    pub fn entry_cue(&self) -> IncomingCueId {
        match *self {
            Self::BeatMix { entry_cue, .. }
            | Self::Blend { entry_cue, .. }
            | Self::Handoff { entry_cue, .. }
            | Self::RingOut { entry_cue, .. } => entry_cue,
        }
    }
}

// ─── Reject Reasons & Canonicalization ───────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    GridMissing,
    GridUnsteady,
    BeatGridStability,
    InvalidCueId,
    CueNotOnGrid,
    OutsideContent,
    PastIncomingGrid,
    OverlapOutOfRange,
    SingingPastOverlap,
    VocalClash,
    TempoOutOfRange,
    HandoffInvalid,
    RingOutPrecondition,
    EffectIncompatible,
}

impl RejectReason {
    pub fn code(self) -> &'static str {
        match self {
            Self::GridMissing => "grid_missing",
            Self::GridUnsteady => "grid_unsteady",
            Self::BeatGridStability => "beat_grid_stability",
            Self::InvalidCueId => "invalid_cue_id",
            Self::CueNotOnGrid => "cue_not_on_grid",
            Self::OutsideContent => "outside_content",
            Self::PastIncomingGrid => "past_incoming_grid",
            Self::OverlapOutOfRange => "overlap_out_of_range",
            Self::SingingPastOverlap => "singing_past_overlap",
            Self::VocalClash => "vocal_clash",
            Self::TempoOutOfRange => "tempo_out_of_range",
            Self::HandoffInvalid => "handoff_invalid",
            Self::RingOutPrecondition => "ringout_precondition",
            Self::EffectIncompatible => "effect_incompatible",
        }
    }
}

/// Deterministic canonical phenotype key for a decoded `CrossfadePlan`.
/// Two genomes that decode to the same effective plan produce the exact same key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalKey(pub String);

pub fn canonicalize_plan(plan: &CrossfadePlan) -> CanonicalKey {
    let q_ms = |s: f64| (s * 2000.0).round() as i64; // 0.5 ms quantization
    let q4 = |x: f64| (x * 10_000.0).round() as i64;
    let q3 = |x: f32| (x * 1_000.0).round() as i64;

    let style = match plan.style {
        FadeStyle::Blend => "blend".to_string(),
        FadeStyle::Handoff(h) => format!("handoff:{}", q3(h)),
        FadeStyle::BeatMix(h) => format!("beatmix:{}", q3(h)),
        FadeStyle::RingOut { handoff, landed } => {
            format!("ringout:{}:{}", q3(handoff), q3(landed))
        }
        FadeStyle::PlateauMix { handoff, together } => {
            format!("plateau:{}:{}", q3(handoff), q3(together))
        }
    };
    let ramp = match plan.tempo_ramp {
        Some((a, b)) => format!("{}:{}", q_ms(a), q_ms(b)),
        None => "none".to_string(),
    };
    let swap = match plan.bass_swap {
        Some(s) => format!("{}:{}", q3(s.start), q3(s.end)),
        None => "none".to_string(),
    };
    let morph = match plan.morph {
        Some(m) => format!("{}:{}:{}", q3(m.db[0]), q3(m.db[1]), q3(m.db[2])),
        None => "none".to_string(),
    };
    let echo = match plan.echo {
        Some(e) => format!(
            "{}:{}:{}:{}:{}:{}:{}",
            q3(e.delay),
            q3(e.feedback),
            q3(e.cutoff_hz),
            q3(e.wet),
            q3(e.start),
            q3(e.attack),
            q3(e.duration)
        ),
        None => "none".to_string(),
    };
    CanonicalKey(format!(
        "s={}|d={}|in={}|sty={}|cur={:?}|sh={}:{}|or={}|ir={}|rmp={}|bs={}|sw={}|mr={}|ec={}|ig={}|hr={}",
        q_ms(plan.start_time),
        q_ms(plan.duration),
        q_ms(plan.incoming_start),
        style,
        plan.curve,
        q4(plan.in_shape),
        q4(plan.out_shape),
        q4(plan.outgoing_rate),
        q4(plan.incoming_rate),
        ramp,
        u8::from(plan.beat_synced),
        swap,
        morph,
        echo,
        q4(plan.incoming_gain_adjustment),
        q4(plan.overlap_headroom_db),
    ))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedCandidate {
    pub genome: TransitionGenome,
    pub canonical_key: CanonicalKey,
    pub plan: CrossfadePlan,
    pub pair_score: PairScore,
    pub vocal_clash_seconds: f64,
}

// ─── Pure Decode + Validate (NO silent repair!) ──────────────────────

pub fn decode_and_validate(
    genome: TransitionGenome,
    ctx: &PairPlanningContext<'_>,
) -> Result<DecodedCandidate, RejectReason> {
    match genome {
        TransitionGenome::BeatMix {
            exit_cue,
            entry_cue,
            bars,
            handoff,
            tempo,
        } => decode_beat_mix(genome, exit_cue, entry_cue, bars, handoff, tempo, ctx),
        TransitionGenome::Blend {
            exit_cue,
            entry_cue,
            duration,
            bass_swap,
        } => decode_blend(genome, exit_cue, entry_cue, duration, bass_swap, ctx),
        TransitionGenome::Handoff {
            exit_cue,
            entry_cue,
            duration,
            handoff,
        } => decode_handoff(genome, exit_cue, entry_cue, duration, handoff, ctx),
        TransitionGenome::RingOut {
            drop_cue,
            entry_cue,
            tail,
        } => decode_ring_out(genome, drop_cue, entry_cue, tail, ctx),
    }
}

fn decode_beat_mix(
    genome: TransitionGenome,
    exit_cue_id: OutgoingCueId,
    entry_cue_id: IncomingCueId,
    bars_enum: BeatMixBars,
    handoff_slot: HandoffSlot,
    tempo: TempoChoice,
    ctx: &PairPlanningContext<'_>,
) -> Result<DecodedCandidate, RejectReason> {
    if !ctx.config.bpm_match || !ctx.config.beat_align {
        return Err(RejectReason::EffectIncompatible);
    }
    let a = ctx
        .outgoing
        .bpm
        .as_ref()
        .and_then(|b| b.tail.as_ref())
        .ok_or(RejectReason::GridMissing)?;
    let b = ctx
        .incoming
        .bpm
        .as_ref()
        .and_then(|b| b.head.as_ref())
        .ok_or(RejectReason::GridMissing)?;
    let stability = a.stability.min(b.stability);
    if a.period <= 0.0 || b.period <= 0.0 || stability < PLACE_STABILITY {
        return Err(RejectReason::GridUnsteady);
    }
    if stability < MIX_STABILITY {
        return Err(RejectReason::BeatGridStability);
    }
    let a_last = *a.beats.last().ok_or(RejectReason::GridMissing)?;
    let b_last = *b.beats.last().ok_or(RejectReason::GridMissing)?;

    let (a_period, b_period) = (f64::from(a.period), f64::from(b.period));
    let folded_rate =
        folded_rate_for_periods(a_period, b_period).ok_or(RejectReason::TempoOutOfRange)?;
    let (rate, outgoing_only) = match tempo {
        TempoChoice::FoldedMatch => {
            if !RATE_RANGE.contains(&folded_rate) {
                return Err(RejectReason::TempoOutOfRange);
            }
            (folded_rate, false)
        }
        TempoChoice::OutgoingOnly => {
            if !RATE_RANGE.contains(&folded_rate) || (folded_rate - 1.0).abs() <= 0.002 {
                return Err(RejectReason::TempoOutOfRange);
            }
            (folded_rate, true)
        }
        TempoChoice::Original => {
            if (folded_rate - 1.0).abs() > 0.001 + 1e-6 {
                return Err(RejectReason::TempoOutOfRange);
            }
            (1.0, false)
        }
    };

    let exit_cue = ctx
        .outgoing_cue(exit_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let entry_cue = ctx
        .incoming_cue(entry_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    if !exit_cue.on_tail_grid || !entry_cue.on_head_grid {
        return Err(RejectReason::CueNotOnGrid);
    }

    let bars = bars_enum.count();
    let beat = if outgoing_only {
        a_period / rate
    } else {
        a_period * glide_time(1.0, rate, 0.0, 1.0)
    };
    let bar = 4.0 * beat;
    let duration = bars as f64 * bar;
    if !(MIN_CROSSFADE_DURATION..=MAX_OVERLAP).contains(&duration) {
        return Err(RejectReason::OverlapOutOfRange);
    }

    let span = bars as f64 * 4.0 * a_period;
    let b_span = span / rate;
    let a_end = (f64::from(a_last) + a_period * 0.5).min(ctx.effective_end);
    let b_end = f64::from(b_last) + b_period * 0.5;
    let exit = exit_cue.time;
    let entry = entry_cue.time;

    let earliest = (ctx.effective_end - EXIT_WINDOW).max(0.0);
    if exit < earliest - 0.05
        || exit + span > a_end + 0.05
        || exit + span > ctx.effective_end + 0.05
    {
        return Err(RejectReason::OutsideContent);
    }
    if outgoing_only && exit < 4.0 * a_period + 0.5 {
        return Err(RejectReason::OutsideContent);
    }
    if entry > 0.4 * f64::from(ctx.incoming.duration) + 1e-6 || entry + b_span > b_end {
        return Err(RejectReason::PastIncomingGrid);
    }

    let tolerance = a_period.min(0.8);
    if ctx
        .last_line_a
        .is_some_and(|end| end > exit + span + tolerance)
    {
        return Err(RejectReason::SingingPastOverlap);
    }

    let a_ride = if outgoing_only {
        Some(Ride {
            from: (exit - 4.0 * a_period).max(0.0),
            to: exit,
            start: 1.0,
            rate,
        })
    } else {
        ((rate - 1.0).abs() > 1e-6).then_some(Ride {
            from: exit,
            to: exit + span,
            start: 1.0,
            rate,
        })
    };
    let b_ride = if outgoing_only {
        None
    } else {
        a_ride.map(|_| Ride {
            from: entry,
            to: entry + b_span,
            start: 1.0 / rate,
            rate: 1.0,
        })
    };

    // Validate handoff slot strictly (no silent repair).
    let min_handoff_source = ctx
        .last_line_a
        .filter(|end| *end > exit)
        .map_or(0.0, |end| ((end - exit) / span).clamp(0.0, 0.95));
    let is_plateau = matches!(handoff_slot, HandoffSlot::PlateauBarLine(_));
    let handoff_source = match handoff_slot {
        HandoffSlot::BarLine(k) | HandoffSlot::PlateauBarLine(k) => {
            if k == 0 || usize::from(k) >= bars {
                return Err(RejectReason::HandoffInvalid);
            }
            let frac = f64::from(k) / bars as f64;
            // Must respect A's last vocal line (rounded up to bar line ceiling in beat_plan).
            if min_handoff_source > 0.0 {
                let latest = (bars as f64 - 1.0) / bars as f64;
                let required = ((min_handoff_source.clamp(0.5, 0.9) * bars as f64).ceil()
                    / bars as f64)
                    .min(latest);
                if frac + 1e-6 < required {
                    return Err(RejectReason::HandoffInvalid);
                }
            }
            frac
        }
        HandoffSlot::MeasuredHold => {
            let Some((drop, _)) = ctx.placed else {
                return Err(RejectReason::HandoffInvalid);
            };
            let hold = drop - bar;
            let base_h = beat_plan::handoff_fraction(ctx.last_line_a, exit, span, bars);
            let lifted = base_h.max((hold - exit) / span).min(0.95);
            if lifted <= 0.05 || lifted >= 0.96 {
                return Err(RejectReason::HandoffInvalid);
            }
            lifted
        }
        HandoffSlot::FractionTenths(_) | HandoffSlot::MeasuredVocalHold => {
            return Err(RejectReason::HandoffInvalid);
        }
    };

    let handoff = Ride::played(a_ride.as_ref(), exit, exit + handoff_source * span) / duration;
    if !(0.05..=0.95).contains(&handoff) {
        return Err(RejectReason::HandoffInvalid);
    }

    let audible = duration * (handoff + 0.7 * (1.0 - handoff));
    let a_at = |tau| Ride::source_after(a_ride.as_ref(), exit, tau);
    let b_at = |tau| Ride::source_after(b_ride.as_ref(), entry, tau);
    let vocal_clash_seconds = vocal_clash(&ctx.a_vocals, &ctx.b_vocals, a_at, b_at, audible);
    if vocal_clash_seconds > MAX_VOCAL_CLASH {
        return Err(RejectReason::VocalClash);
    }

    let mut plan = ctx.pre_align_baseline.clone();
    plan.start_time = exit;
    plan.duration = duration;
    plan.outgoing_rate = rate;
    plan.tempo_ramp = a_ride.map(|r| (r.from, r.to));
    plan.incoming_rate = b_ride.map_or(1.0, |r| r.start);
    plan.incoming_start = entry;
    plan.in_shape = 1.0;
    plan.out_shape = 1.0;
    plan.beat_synced = true;
    plan.style = if is_plateau {
        FadeStyle::PlateauMix {
            handoff: handoff as f32,
            together: 0.50,
        }
    } else {
        FadeStyle::BeatMix(handoff as f32)
    };
    let ramp = SWAP_RAMP_SECONDS / duration;
    plan.bass_swap = Some(BassSwap {
        start: (handoff - ramp).max(0.0) as f32,
        end: handoff as f32,
    });
    plan.morph = choose_morph(&plan, ctx.outgoing, ctx.incoming);
    plan.echo = choose_echo(ctx.config, ctx.outgoing, &plan);

    let pair_score = score_pair_candidate(
        &plan,
        ctx.outgoing,
        ctx.incoming,
        a,
        b,
        ctx.target_start,
        vocal_clash_seconds,
    );
    let canonical_key = canonicalize_plan(&plan);

    Ok(DecodedCandidate {
        genome,
        canonical_key,
        plan,
        pair_score,
        vocal_clash_seconds,
    })
}

fn decode_blend(
    genome: TransitionGenome,
    exit_cue_id: OutgoingCueId,
    entry_cue_id: IncomingCueId,
    duration_slot: BlendDuration,
    bass_swap_choice: BassSwapChoice,
    ctx: &PairPlanningContext<'_>,
) -> Result<DecodedCandidate, RejectReason> {
    let exit_cue = ctx
        .outgoing_cue(exit_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let entry_cue = ctx
        .incoming_cue(entry_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let exit = exit_cue.time;
    let entry = entry_cue.time;

    match duration_slot {
        BlendDuration::Bars(bars_enum) => {
            let a = ctx
                .outgoing
                .bpm
                .as_ref()
                .and_then(|b| b.tail.as_ref())
                .ok_or(RejectReason::GridMissing)?;
            let b = ctx
                .incoming
                .bpm
                .as_ref()
                .and_then(|b| b.head.as_ref())
                .ok_or(RejectReason::GridMissing)?;
            let stability = a.stability.min(b.stability);
            if a.period <= 0.0 || b.period <= 0.0 || stability < PLACE_STABILITY {
                return Err(RejectReason::GridUnsteady);
            }
            if !exit_cue.on_tail_grid || !entry_cue.on_head_grid {
                return Err(RejectReason::CueNotOnGrid);
            }
            let a_last = *a.beats.last().ok_or(RejectReason::GridMissing)?;
            let b_last = *b.beats.last().ok_or(RejectReason::GridMissing)?;
            let a_period = f64::from(a.period);
            let b_period = f64::from(b.period);
            let bars = bars_enum.count();
            let duration = bars as f64 * 4.0 * a_period;
            if !(MIN_CROSSFADE_DURATION..=MAX_OVERLAP).contains(&duration) {
                return Err(RejectReason::OverlapOutOfRange);
            }
            let a_end = (f64::from(a_last) + a_period * 0.5).min(ctx.effective_end);
            let b_end = f64::from(b_last) + b_period * 0.5;
            let earliest = (ctx.effective_end - EXIT_WINDOW).max(0.0);
            if exit < earliest - 0.05 || exit + duration > a_end + 0.05 {
                return Err(RejectReason::OutsideContent);
            }
            if entry > 0.4 * f64::from(ctx.incoming.duration) + 1e-6 || entry + duration > b_end {
                return Err(RejectReason::PastIncomingGrid);
            }
            let tolerance = a_period.min(0.8);
            if ctx
                .last_line_a
                .is_some_and(|end| end > exit + duration + tolerance)
            {
                return Err(RejectReason::SingingPastOverlap);
            }
            let audible = duration * (0.5 + 0.7 * 0.5);
            let clash = vocal_clash(
                &ctx.a_vocals,
                &ctx.b_vocals,
                |tau| exit + tau,
                |tau| entry + tau,
                audible,
            );
            if clash > MAX_VOCAL_CLASH {
                return Err(RejectReason::VocalClash);
            }

            let mut plan = ctx.pre_align_baseline.clone();
            plan.start_time = exit;
            plan.duration = duration;
            plan.outgoing_rate = 1.0;
            plan.tempo_ramp = None;
            plan.incoming_rate = 1.0;
            plan.incoming_start = entry;
            plan.in_shape = 1.0;
            plan.out_shape = 1.0;
            plan.beat_synced = false;
            plan.style = if bass_swap_choice == BassSwapChoice::PlateauSwap {
                FadeStyle::PlateauMix {
                    handoff: 0.5,
                    together: 0.55,
                }
            } else {
                FadeStyle::Blend
            };
            plan.curve = CrossfadeCurve::EqualPower;
            plan.bass_swap = resolve_blend_bass_swap(&plan, bass_swap_choice, ctx);
            plan.morph = choose_morph(&plan, ctx.outgoing, ctx.incoming);
            plan.echo = choose_echo(ctx.config, ctx.outgoing, &plan);

            let pair_score = score_pair_candidate(
                &plan,
                ctx.outgoing,
                ctx.incoming,
                a,
                b,
                ctx.target_start,
                clash,
            );
            let canonical_key = canonicalize_plan(&plan);
            Ok(DecodedCandidate {
                genome,
                canonical_key,
                plan,
                pair_score,
                vocal_clash_seconds: clash,
            })
        }
        BlendDuration::TimeCrossfade => {
            let plan = build_time_based_plan(ctx.config, f64::from(ctx.outgoing.duration));
            if (exit_cue.time - plan.start_time).abs() > 1e-3
                || entry_cue.time.abs() > 1e-3
                || bass_swap_choice != BassSwapChoice::Off
            {
                return Err(RejectReason::EffectIncompatible);
            }
            if plan.incoming_start + plan.duration > f64::from(ctx.incoming.duration) + 1e-6 {
                return Err(RejectReason::OutsideContent);
            }
            let pair_score = score_plan_any_grid(
                &plan,
                ctx.outgoing,
                ctx.incoming,
                ctx.effective_end,
                ctx.config.crossfade_duration,
            );
            let canonical_key = canonicalize_plan(&plan);
            Ok(DecodedCandidate {
                genome,
                canonical_key,
                plan,
                pair_score,
                vocal_clash_seconds: pair_score.vocal,
            })
        }
        BlendDuration::BaselineRule | BlendDuration::FixedSeconds(_) => {
            let mut plan = clamp_plan_to_content(ctx.pre_align_baseline.clone(), ctx.effective_end);
            let duration = match duration_slot {
                BlendDuration::BaselineRule => plan.duration,
                BlendDuration::FixedSeconds(s) => f64::from(s),
                _ => unreachable!(),
            };
            if !(0.5..=MAX_OVERLAP).contains(&duration) {
                return Err(RejectReason::OverlapOutOfRange);
            }
            if exit < 0.0 || exit + duration > ctx.effective_end + 0.05 {
                return Err(RejectReason::OutsideContent);
            }
            if entry < 0.0
                || entry > 0.4 * f64::from(ctx.incoming.duration) + 1e-6
                || entry + duration > f64::from(ctx.incoming.duration) + 1e-6
            {
                return Err(RejectReason::OutsideContent);
            }

            plan.start_time = exit;
            plan.duration = duration;
            plan.incoming_start = entry;
            plan.outgoing_rate = 1.0;
            plan.incoming_rate = 1.0;
            plan.tempo_ramp = None;
            plan.beat_synced = false;
            plan.style = if bass_swap_choice == BassSwapChoice::PlateauSwap {
                FadeStyle::PlateauMix {
                    handoff: 0.5,
                    together: 0.55,
                }
            } else {
                FadeStyle::Blend
            };

            // Check vocal clash for non-baseline exploratory candidates (BaselineRule stays valid
            // as the fallback representation even if vocals exist).
            let clash = vocal_clash(
                &ctx.a_vocals,
                &ctx.b_vocals,
                |tau| exit + tau,
                |tau| entry + tau,
                duration * 0.85,
            );
            if !matches!(duration_slot, BlendDuration::BaselineRule) && clash > MAX_VOCAL_CLASH {
                return Err(RejectReason::VocalClash);
            }

            shape_for_pair(&mut plan, ctx.outgoing, ctx.incoming);
            plan.bass_swap = resolve_blend_bass_swap(&plan, bass_swap_choice, ctx);
            plan.morph = choose_morph(&plan, ctx.outgoing, ctx.incoming);
            plan.echo = choose_echo(ctx.config, ctx.outgoing, &plan);

            let pair_score = score_plan_any_grid(
                &plan,
                ctx.outgoing,
                ctx.incoming,
                ctx.effective_end,
                ctx.config.crossfade_duration,
            );
            let canonical_key = canonicalize_plan(&plan);
            Ok(DecodedCandidate {
                genome,
                canonical_key,
                plan,
                pair_score,
                vocal_clash_seconds: clash,
            })
        }
    }
}

fn resolve_blend_bass_swap(
    plan: &CrossfadePlan,
    choice: BassSwapChoice,
    ctx: &PairPlanningContext<'_>,
) -> Option<BassSwap> {
    match choice {
        BassSwapChoice::Off => None,
        BassSwapChoice::Middle | BassSwapChoice::PlateauSwap => Some(BassSwap::MIDDLE),
        BassSwapChoice::AutoRule => {
            let (out_w, in_w) = overlap_windows(plan);
            choose_bass_swap(plan, ctx.outgoing, ctx.incoming, out_w, in_w)
        }
    }
}

fn decode_handoff(
    genome: TransitionGenome,
    exit_cue_id: OutgoingCueId,
    entry_cue_id: IncomingCueId,
    duration_slot: BlendDuration,
    handoff_slot: HandoffSlot,
    ctx: &PairPlanningContext<'_>,
) -> Result<DecodedCandidate, RejectReason> {
    if matches!(duration_slot, BlendDuration::TimeCrossfade) {
        return Err(RejectReason::EffectIncompatible);
    }
    let exit_cue = ctx
        .outgoing_cue(exit_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let entry_cue = ctx
        .incoming_cue(entry_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let exit = exit_cue.time;
    let entry = entry_cue.time;

    let mut plan = clamp_plan_to_content(ctx.pre_align_baseline.clone(), ctx.effective_end);
    let duration = match duration_slot {
        BlendDuration::Bars(bars_enum) => {
            let a = ctx
                .outgoing
                .bpm
                .as_ref()
                .and_then(|b| b.tail.as_ref())
                .ok_or(RejectReason::GridMissing)?;
            if a.period <= 0.0 || a.stability < PLACE_STABILITY {
                return Err(RejectReason::GridUnsteady);
            }
            if !exit_cue.on_tail_grid {
                return Err(RejectReason::CueNotOnGrid);
            }
            bars_enum.count() as f64 * 4.0 * f64::from(a.period)
        }
        BlendDuration::BaselineRule => plan.duration,
        BlendDuration::FixedSeconds(s) => f64::from(s),
        BlendDuration::TimeCrossfade => unreachable!(),
    };

    if !(0.5..=MAX_OVERLAP).contains(&duration) {
        return Err(RejectReason::OverlapOutOfRange);
    }
    if exit < 0.0 || exit + duration > ctx.effective_end + 0.05 {
        return Err(RejectReason::OutsideContent);
    }
    if entry < 0.0
        || entry > 0.4 * f64::from(ctx.incoming.duration) + 1e-6
        || entry + duration > f64::from(ctx.incoming.duration) + 1e-6
    {
        return Err(RejectReason::OutsideContent);
    }

    plan.start_time = exit;
    plan.duration = duration;
    plan.incoming_start = entry;
    plan.outgoing_rate = 1.0;
    plan.incoming_rate = 1.0;
    plan.tempo_ramp = None;
    plan.beat_synced = false;
    shape_for_pair(&mut plan, ctx.outgoing, ctx.incoming);

    match handoff_slot {
        HandoffSlot::FractionTenths(tenths) => {
            if !(2..=8).contains(&tenths) {
                return Err(RejectReason::HandoffInvalid);
            }
            let h = f64::from(tenths) / 10.0;
            // Must not drop A before its last vocal line if singing inside the fade.
            if let Some(end) = ctx.last_line_a
                && end > exit
                && end <= exit + duration
            {
                let needed = ((end - exit) / duration).clamp(0.0, 0.8);
                if h + 1e-6 < needed {
                    return Err(RejectReason::HandoffInvalid);
                }
            }
            plan.style = FadeStyle::Handoff(h as f32);
        }
        HandoffSlot::MeasuredVocalHold => {
            plan.style = FadeStyle::Blend;
            hold_for_last_vocal(&mut plan, ctx.outgoing);
            if !matches!(plan.style, FadeStyle::Handoff(_)) {
                return Err(RejectReason::HandoffInvalid);
            }
        }
        HandoffSlot::BarLine(_) | HandoffSlot::PlateauBarLine(_) | HandoffSlot::MeasuredHold => {
            return Err(RejectReason::HandoffInvalid);
        }
    }

    let h = match plan.style {
        FadeStyle::Handoff(h) => f64::from(h),
        _ => return Err(RejectReason::HandoffInvalid),
    };
    let clash = vocal_clash(
        &ctx.a_vocals,
        &ctx.b_vocals,
        |tau| exit + tau,
        |tau| entry + tau,
        duration * (h + 0.7 * (1.0 - h)),
    );
    if !matches!(duration_slot, BlendDuration::BaselineRule) && clash > MAX_VOCAL_CLASH {
        return Err(RejectReason::VocalClash);
    }

    plan.echo = choose_echo(ctx.config, ctx.outgoing, &plan);
    let pair_score = score_plan_any_grid(
        &plan,
        ctx.outgoing,
        ctx.incoming,
        ctx.effective_end,
        ctx.config.crossfade_duration,
    );
    let canonical_key = canonicalize_plan(&plan);

    Ok(DecodedCandidate {
        genome,
        canonical_key,
        plan,
        pair_score,
        vocal_clash_seconds: clash,
    })
}

fn decode_ring_out(
    genome: TransitionGenome,
    drop_cue_id: OutgoingCueId,
    entry_cue_id: IncomingCueId,
    tail: RingOutDuration,
    ctx: &PairPlanningContext<'_>,
) -> Result<DecodedCandidate, RejectReason> {
    let drop_cue = ctx
        .outgoing_cue(drop_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;
    let entry_cue = ctx
        .incoming_cue(entry_cue_id)
        .ok_or(RejectReason::InvalidCueId)?;

    let (measured_drop, measured_meet, step, ride) =
        departure(ctx.outgoing, ctx.incoming).ok_or(RejectReason::RingOutPrecondition)?;
    let measured_arrive = arrival(ctx.incoming).ok_or(RejectReason::RingOutPrecondition)?;

    if entry_cue.time.abs() > 1e-3 {
        return Err(RejectReason::RingOutPrecondition);
    }

    // MeasuredTail reproduces `meet_on_arrival` verbatim when drop_cue is DepartureDrop.
    if tail == RingOutDuration::MeasuredTail && (drop_cue.time - measured_drop).abs() < 1e-3 {
        let mut plan = clamp_plan_to_content(ctx.pre_align_baseline.clone(), ctx.effective_end);
        let meet = meet_on_arrival(
            &mut plan,
            ctx.config,
            ctx.outgoing,
            ctx.incoming,
            ctx.effective_end,
        )
        .ok_or(RejectReason::RingOutPrecondition)?;
        shape_for_pair(&mut plan, ctx.outgoing, ctx.incoming);
        plan.bass_swap = plan.bass_swap.map(|_| meet.swap);
        hold_for_last_vocal(&mut plan, ctx.outgoing);
        plan.echo = echo_into_arrival(ctx.config, &plan, &meet);

        let pair_score = score_plan_any_grid(
            &plan,
            ctx.outgoing,
            ctx.incoming,
            ctx.effective_end,
            ctx.config.crossfade_duration,
        );
        let canonical_key = canonicalize_plan(&plan);
        return Ok(DecodedCandidate {
            genome,
            canonical_key,
            plan,
            pair_score,
            vocal_clash_seconds: pair_score.vocal,
        });
    }

    // Exploratory RingOut variants around measured drop / discrete tail spans.
    let drop = drop_cue.time;
    if (drop - measured_drop).abs() > 4.0 {
        return Err(RejectReason::RingOutPrecondition);
    }
    let tail_secs = match tail {
        RingOutDuration::MeasuredTail => (ctx.effective_end - drop).max(0.0),
        RingOutDuration::Sec1 => 1.0,
        RingOutDuration::Sec2 => 2.0,
        RingOutDuration::Sec3 => 3.0,
        RingOutDuration::Sec4 => 4.0,
    };
    if measured_arrive < MIN_LEAD_IN || tail_secs > MEET_MAX_TAIL || tail_secs < 0.25 {
        return Err(RejectReason::RingOutPrecondition);
    }
    let meet_point = if (drop - measured_drop).abs() < 1e-3 {
        measured_meet
    } else {
        drop
    };
    let end_point = (drop + tail_secs).min(ctx.effective_end);
    if end_point <= drop + 0.1 {
        return Err(RejectReason::OutsideContent);
    }
    let start = Ride::start_before(ride.as_ref(), meet_point, measured_arrive);
    let duration = Ride::played(ride.as_ref(), start, end_point);
    if start < 0.0
        || duration < MIN_CROSSFADE_DURATION
        || duration > longest_fade(ctx.config, ctx.effective_end)
    {
        return Err(RejectReason::OutsideContent);
    }

    let mut plan = clamp_plan_to_content(ctx.pre_align_baseline.clone(), ctx.effective_end);
    plan.start_time = start;
    plan.duration = duration;
    plan.incoming_start = 0.0;
    plan.section_cue = None;
    if let Some(r) = ride {
        plan.outgoing_rate = r.rate;
        plan.tempo_ramp = Some((r.from, r.to));
    } else {
        plan.outgoing_rate = 1.0;
        plan.tempo_ramp = None;
    }
    plan.incoming_rate = 1.0;
    plan.beat_synced = false;
    let handoff = (Ride::played(ride.as_ref(), start, drop.min(meet_point)) / duration)
        .clamp(0.05, 0.95) as f32;
    let landed = (measured_arrive / duration).clamp(0.05, 1.0) as f32;
    plan.style = FadeStyle::RingOut { handoff, landed };
    shape_for_pair(&mut plan, ctx.outgoing, ctx.incoming);
    let swap = arrival_swap(handoff, landed, b_beat(ctx.incoming, step) / duration);
    plan.bass_swap = plan.bass_swap.map(|_| swap);
    hold_for_last_vocal(&mut plan, ctx.outgoing);
    let meet = plan::Meet {
        swap,
        beat: measured_arrive,
        step,
    };
    plan.echo = echo_into_arrival(ctx.config, &plan, &meet);

    let pair_score = score_plan_any_grid(
        &plan,
        ctx.outgoing,
        ctx.incoming,
        ctx.effective_end,
        ctx.config.crossfade_duration,
    );
    if pair_score.vocal > MAX_VOCAL_CLASH {
        return Err(RejectReason::VocalClash);
    }
    let canonical_key = canonicalize_plan(&plan);
    Ok(DecodedCandidate {
        genome,
        canonical_key,
        plan,
        pair_score,
        vocal_clash_seconds: pair_score.vocal,
    })
}

// ─── Full Enumeration & Search Space Census ──────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchSpaceCensus {
    pub outgoing_cues: usize,
    pub outgoing_grid_cues: usize,
    pub incoming_cues: usize,
    pub incoming_grid_cues: usize,
    pub raw_combinations: usize,
    pub valid_genomes: usize,
    pub unique_canonical_phenotypes: usize,
    pub dedup_ratio: f64,
    pub per_recipe_valid: BTreeMap<String, usize>,
    pub per_recipe_unique: BTreeMap<String, usize>,
    pub reject_reasons: BTreeMap<String, usize>,
    pub covers_current_planner: bool,
    pub covers_time_crossfade: bool,
    pub current_planner_key: CanonicalKey,
    pub time_crossfade_key: CanonicalKey,
}

/// Enumerate every typed `TransitionGenome` in the finite MVP domain for a pair.
/// Returns the census AND the deduplicated map of `CanonicalKey -> DecodedCandidate`
/// (tie-broken deterministically by first encounter in canonical enumeration order).
pub fn enumerate_search_space(
    ctx: &PairPlanningContext<'_>,
) -> (SearchSpaceCensus, BTreeMap<CanonicalKey, DecodedCandidate>) {
    let mut raw_combinations = 0usize;
    let mut valid_genomes = 0usize;
    let mut per_recipe_valid: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_recipe_unique_sets: BTreeMap<String, BTreeSet<CanonicalKey>> = BTreeMap::new();
    let mut reject_reasons: BTreeMap<String, usize> = BTreeMap::new();
    let mut unique: BTreeMap<CanonicalKey, DecodedCandidate> = BTreeMap::new();

    let mut visit = |g: TransitionGenome| {
        raw_combinations += 1;
        match decode_and_validate(g, ctx) {
            Ok(decoded) => {
                valid_genomes += 1;
                let rname = format!("{:?}", g.recipe());
                *per_recipe_valid.entry(rname.clone()).or_insert(0) += 1;
                per_recipe_unique_sets
                    .entry(rname)
                    .or_default()
                    .insert(decoded.canonical_key.clone());
                unique
                    .entry(decoded.canonical_key.clone())
                    .or_insert(decoded);
            }
            Err(reason) => {
                *reject_reasons.entry(reason.code().to_string()).or_insert(0) += 1;
            }
        }
    };

    let n_out = ctx.cues.outgoing.len();
    let n_in = ctx.cues.incoming.len();

    // 1. BeatMix
    for out_i in 0..n_out {
        for in_i in 0..n_in {
            for &bars in &BeatMixBars::ALL {
                for handoff in HandoffSlot::beatmix_slots_for(bars) {
                    for &tempo in &TempoChoice::ALL {
                        visit(TransitionGenome::BeatMix {
                            exit_cue: OutgoingCueId(out_i as u16),
                            entry_cue: IncomingCueId(in_i as u16),
                            bars,
                            handoff,
                            tempo,
                        });
                    }
                }
            }
        }
    }

    // 2. Blend
    for out_i in 0..n_out {
        for in_i in 0..n_in {
            for &duration in &BlendDuration::ALL {
                for &bass_swap in &BassSwapChoice::ALL {
                    visit(TransitionGenome::Blend {
                        exit_cue: OutgoingCueId(out_i as u16),
                        entry_cue: IncomingCueId(in_i as u16),
                        duration,
                        bass_swap,
                    });
                }
            }
        }
    }

    // 3. Handoff
    for out_i in 0..n_out {
        for in_i in 0..n_in {
            for &duration in &BlendDuration::ALL {
                for &handoff in &HandoffSlot::HANDOFF_SLOTS {
                    visit(TransitionGenome::Handoff {
                        exit_cue: OutgoingCueId(out_i as u16),
                        entry_cue: IncomingCueId(in_i as u16),
                        duration,
                        handoff,
                    });
                }
            }
        }
    }

    // 4. RingOut
    for out_i in 0..n_out {
        for in_i in 0..n_in {
            for &tail in &RingOutDuration::ALL {
                visit(TransitionGenome::RingOut {
                    drop_cue: OutgoingCueId(out_i as u16),
                    entry_cue: IncomingCueId(in_i as u16),
                    tail,
                });
            }
        }
    }

    let current_plan = plan::plan_for_pair(ctx.config, ctx.outgoing, ctx.incoming);
    let time_plan = build_time_based_plan(ctx.config, f64::from(ctx.outgoing.duration));
    let current_key = canonicalize_plan(&current_plan);
    let time_key = canonicalize_plan(&time_plan);

    let per_recipe_unique = per_recipe_unique_sets
        .into_iter()
        .map(|(k, v)| (k, v.len()))
        .collect();
    let unique_count = unique.len();
    let dedup_ratio = if valid_genomes > 0 {
        1.0 - (unique_count as f64 / valid_genomes as f64)
    } else {
        0.0
    };

    let census = SearchSpaceCensus {
        outgoing_cues: ctx.cues.outgoing.len(),
        outgoing_grid_cues: ctx.cues.outgoing.iter().filter(|c| c.on_tail_grid).count(),
        incoming_cues: ctx.cues.incoming.len(),
        incoming_grid_cues: ctx.cues.incoming.iter().filter(|c| c.on_head_grid).count(),
        raw_combinations,
        valid_genomes,
        unique_canonical_phenotypes: unique_count,
        dedup_ratio,
        per_recipe_valid,
        per_recipe_unique,
        reject_reasons,
        covers_current_planner: unique.contains_key(&current_key),
        covers_time_crossfade: unique.contains_key(&time_key),
        current_planner_key: current_key,
        time_crossfade_key: time_key,
    };

    (census, unique)
}
