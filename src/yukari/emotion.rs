//! Emotional transitions ported faithfully from SPlayer `audio-backend/src/automix/emotion.rs`.

use serde::{Deserialize, Serialize};
use uuz_saa::{SectionAnalysis, SongSection, SongSectionKind, TrackAnalysis};

use crate::reimu::types::CrossfadeCurve;

const CUE_LOOKBACK_SECONDS: f32 = 20.0;
const MIN_ANALYSIS_CONFIDENCE: f32 = 0.35;
const MIN_CUE_CONFIDENCE: f32 = 0.4;
const HIGH_ENERGY: f32 = 0.62;
const LOW_ENERGY: f32 = 0.42;
const VOCAL_CLASH_RISK: f32 = 0.6;
const VOCAL_CLASH_DURATION_SCALE: f32 = 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmotionalArc {
    Afterglow,
    Lift,
    Sustain,
    Drift,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcProfile {
    pub duration_scale: f32,
    pub curve: Option<CrossfadeCurve>,
    pub in_shape: f32,
    pub out_shape: f32,
    pub overlap_headroom_db: Option<f32>,
}

pub fn section_mix_out_cue(
    sections: &SectionAnalysis,
    baseline_start: f32,
    effective_end: f32,
    min_duration: f32,
) -> Option<f32> {
    if sections.confidence < MIN_ANALYSIS_CONFIDENCE {
        return None;
    }
    let last_confident = |kind: SongSectionKind| {
        sections
            .sections
            .iter()
            .rev()
            .find(|s| s.section_type == kind && s.confidence >= MIN_CUE_CONFIDENCE)
    };
    let cue = last_confident(SongSectionKind::Chorus)
        .map(|s| s.end)
        .or_else(|| last_confident(SongSectionKind::Outro).map(|s| s.start))?;
    (cue >= baseline_start - CUE_LOOKBACK_SECONDS && cue <= effective_end - min_duration)
        .then_some(cue)
}

pub fn plan_arc(
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    start: f32,
    duration: f32,
) -> Option<(EmotionalArc, ArcProfile)> {
    let end = start + duration;
    let arc = classify_arc(
        passage_energy(outgoing, start, end)?,
        passage_energy(incoming, 0.0, duration)?,
    );
    let mut profile = arc_profile(arc);
    let clash = matches!(
        (
            passage_vocal_risk(outgoing, start, end),
            passage_vocal_risk(incoming, 0.0, duration),
        ),
        (Some(out), Some(inc)) if out >= VOCAL_CLASH_RISK && inc >= VOCAL_CLASH_RISK
    );
    if clash {
        profile.duration_scale = profile.duration_scale.min(VOCAL_CLASH_DURATION_SCALE);
    }
    Some((arc, profile))
}

fn classify_arc(outgoing: f32, incoming: f32) -> EmotionalArc {
    let high = |energy: f32| energy >= HIGH_ENERGY;
    let low = |energy: f32| energy <= LOW_ENERGY;
    if high(outgoing) && low(incoming) {
        EmotionalArc::Afterglow
    } else if low(outgoing) && high(incoming) {
        EmotionalArc::Lift
    } else if high(outgoing) && high(incoming) {
        EmotionalArc::Sustain
    } else if low(outgoing) && low(incoming) {
        EmotionalArc::Drift
    } else {
        EmotionalArc::Neutral
    }
}

fn arc_profile(arc: EmotionalArc) -> ArcProfile {
    match arc {
        EmotionalArc::Afterglow => ArcProfile {
            duration_scale: 1.25,
            curve: Some(CrossfadeCurve::SCurve),
            in_shape: 1.0,
            out_shape: 1.1,
            overlap_headroom_db: Some(-1.2),
        },
        EmotionalArc::Lift => ArcProfile {
            duration_scale: 0.8,
            curve: Some(CrossfadeCurve::EqualPower),
            in_shape: 1.2,
            out_shape: 1.0,
            overlap_headroom_db: Some(-1.6),
        },
        EmotionalArc::Sustain => ArcProfile {
            duration_scale: 0.8,
            curve: Some(CrossfadeCurve::EqualPower),
            in_shape: 1.15,
            out_shape: 1.15,
            overlap_headroom_db: Some(-2.0),
        },
        EmotionalArc::Drift => ArcProfile {
            duration_scale: 1.2,
            curve: Some(CrossfadeCurve::SCurve),
            in_shape: 0.9,
            out_shape: 0.9,
            overlap_headroom_db: None,
        },
        EmotionalArc::Neutral => ArcProfile {
            duration_scale: 1.0,
            curve: None,
            in_shape: 1.0,
            out_shape: 1.0,
            overlap_headroom_db: None,
        },
    }
}

fn passage_energy(analysis: &TrackAnalysis, start: f32, end: f32) -> Option<f32> {
    if end <= start {
        return None;
    }
    sections_average(analysis, start, end, |s| s.energy).or_else(|| {
        let values = &analysis.energy.energy_per_second;
        let from = (start.max(0.0).floor() as usize).min(values.len());
        let to = (end.ceil() as usize).clamp(from, values.len());
        (to > from).then(|| values[from..to].iter().sum::<f32>() / (to - from) as f32)
    })
}

fn passage_vocal_risk(analysis: &TrackAnalysis, start: f32, end: f32) -> Option<f32> {
    if end <= start {
        return None;
    }
    sections_average(analysis, start, end, |s| s.vocal_risk)
}

fn sections_average(
    analysis: &TrackAnalysis,
    start: f32,
    end: f32,
    value: impl Fn(&SongSection) -> f32,
) -> Option<f32> {
    let sections = analysis
        .sections
        .as_ref()
        .filter(|s| s.confidence >= MIN_ANALYSIS_CONFIDENCE)?;
    let (sum, weight) = sections
        .sections
        .iter()
        .filter(|s| s.section_type != SongSectionKind::Silence)
        .fold((0.0f32, 0.0f32), |(sum, weight), section| {
            let overlap = end.min(section.end) - start.max(section.start);
            if overlap > 0.0 {
                (sum + value(section) * overlap, weight + overlap)
            } else {
                (sum, weight)
            }
        });
    (weight >= 0.5 * (end - start)).then(|| sum / weight)
}
