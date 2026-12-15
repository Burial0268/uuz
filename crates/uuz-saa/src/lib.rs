//! `uuz-saa` — UUZ Structural Audio Analysis crate (0 MB ML, pure DSP, WASM-ready).
//!
//! Core modules:
//! - [`satori`]: Audio Feature Extraction
//! - [`sakuya`]: Beat, Tempo, Downbeat & Rhythm Analysis
//! - [`sanae`]: Structural Analysis & Cue Point Detection
//!
//! Baseline PCM analysis primitives adapted from SPlayer `gmplayer-automix-analysis`.

use serde::{Deserialize, Serialize};

// ─── Output types ────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeAnalysis {
    pub peak: f32,
    pub rms: f32,
    #[serde(rename = "estimatedLUFS")]
    pub estimated_lufs: f32,
    pub gain_adjustment: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EnergyAnalysis {
    pub energy_per_second: Vec<f32>,
    pub outro_start_offset: f32,
    pub intro_end_offset: f32,
    pub average_energy: f32,
    pub trailing_silence: f32,
    pub is_fade_out: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BeatRegion {
    /// Absolute song seconds, fitted only inside an observed stable run.
    pub beats: Vec<f32>,
    /// Absolute time of the first fitted beat in this head or tail window.
    pub phase: f32,
    pub period: f32,
    pub stability: f32,
    /// Seconds covered by the fitted run.
    pub coverage: f32,
    /// Confidence for this region only. Head and tail are never merged.
    pub confidence: f32,
    /// Evidence that the selected phase is a 4/4 downbeat. Other meters remain
    /// unknown until their detector is added.
    pub meter_confidence: f32,
    /// Index into `beats` of the first bar start, when the low band (kick, bass
    /// note changes) or chroma harmonic rhythm clearly accents one of the four phases.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub downbeat: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BPMResult {
    pub bpm: f32,
    pub confidence: f32,
    pub beat_grid: Vec<f32>,
    pub analysis_offset: f32,
    /// Ranked tempo hypotheses retained for callers that can use local evidence
    /// to resolve half-time and double-time ambiguity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tempo_candidates: Vec<TempoCandidate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head: Option<BeatRegion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tail: Option<BeatRegion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TempoCandidate {
    pub bpm: f32,
    pub period: f32,
    pub score: f32,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phrase {
    /// Absolute song time of the first beat in this phrase.
    pub start: f32,
    /// Absolute song time of the last beat in this phrase.
    pub end: f32,
    pub index: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhraseAnalysis {
    pub phrases: Vec<Phrase>,
    pub mix_out_phrase: Option<Phrase>,
    pub mix_in_phrase: Option<Phrase>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SongSectionKind {
    Intro,
    Verse,
    Chorus,
    Bridge,
    Breakdown,
    Outro,
    Silence,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SongSection {
    pub section_type: SongSectionKind,
    pub start: f32,
    pub end: f32,
    pub index: u32,
    pub confidence: f32,
    pub energy: f32,
    pub vocal_risk: f32,
    pub mix_suitability: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SectionAnalysis {
    pub sections: Vec<SongSection>,
    pub confidence: f32,
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VocalActivityAnalysis {
    pub window_duration: f32,
    pub risk: Vec<f32>,
    pub confidence: f32,
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MixPointCandidate {
    pub time: f32,
    pub score: f32,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section_type: Option<SongSectionKind>,
    pub vocal_risk: f32,
    pub energy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MixPointAnalysis {
    pub candidates: Vec<MixPointCandidate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected: Option<MixPointCandidate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpectralFingerprint {
    pub bands: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IntroAnalysis {
    pub quiet_intro_duration: f32,
    pub energy_build_duration: f32,
    pub intro_energy_ratio: f32,
    pub multiband_energy: Option<MultibandEnergy>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MultibandEnergy {
    pub low: Vec<f32>,
    pub mid: Vec<f32>,
    pub high: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OutroAnalysis {
    pub outro_type: String,
    pub outro_confidence: f32,
    pub musical_end_offset: f32,
    pub suggested_crossfade_start: f32,
    pub multiband_energy: MultibandEnergy,
    pub spectral_flux: Vec<f32>,
    pub short_term_loudness: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deceleration_start: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sustain_onset: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outro_section_start: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_period: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackAnalysis {
    pub volume: VolumeAnalysis,
    pub energy: EnergyAnalysis,
    pub bpm: Option<BPMResult>,
    pub fingerprint: SpectralFingerprint,
    pub outro: Option<OutroAnalysis>,
    pub intro: Option<IntroAnalysis>,
    pub phrases: Option<PhraseAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sections: Option<SectionAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocal_activity: Option<VocalActivityAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mix_candidates: Option<MixPointAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<KeyAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foreground: Option<ForegroundAnalysis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bar_structure: Option<BarStructureAnalysis>,
    pub duration: f32,
}

// ─── Constants ───────────────────────────────────────────────────────

pub(crate) const TARGET_LUFS: f32 = -14.0;
pub(crate) const REFERENCE_RMS: f32 = 0.707;
pub(crate) const SILENCE_THRESHOLD: f32 = 0.003;
pub(crate) const BPM_ANALYSIS_DURATION: usize = 30;
pub(crate) const BPM_ANALYSIS_RATE: u32 = 11025;
pub(crate) const MIN_BPM: f32 = 60.0;
pub(crate) const MAX_BPM: f32 = 200.0;
pub(crate) const OUTRO_WINDOW_MS: f32 = 250.0;
pub(crate) const OUTRO_ANALYSIS_SECONDS: f32 = 60.0;
pub(crate) const INTRO_SCAN_SECONDS: usize = 20;
pub(crate) const SECTION_PHRASE_BEATS: f32 = 16.0;
pub(crate) const SECTION_FALLBACK_SECONDS: f32 = 8.0;
pub(crate) const SECTION_MIN_SECONDS: f32 = 4.0;
pub(crate) const SECTION_MAX_SECONDS: f32 = 24.0;
pub(crate) const MAX_SONG_SECTIONS: usize = 48;
pub(crate) const VOCAL_WINDOW_SECONDS: f32 = OUTRO_WINDOW_MS / 1000.0;

// ─── Structural Audio Analysis Modules ───────────────────────────────

pub mod sakuya;
pub mod sanae;
pub mod satori;

// Flat compatibility re-exports:
pub use sakuya::rhythm;
pub use sanae::{BarDescriptor, BarPhraseCue, BarStructureAnalysis, bar_structure, sections};
pub use satori::{
    CamelotRelation, ForegroundAnalysis, KeyAnalysis, KeyEstimate, MonoPcm, analyze_foreground_pcm,
    analyze_pcm, camelot_relation, foreground, harmony,
};

use sanae::structure::{
    analyze_intro, analyze_legacy_grid_sections, analyze_outro_multiband, build_mix_point_analysis,
};
use satori::analysis::{analyze_energy, analyze_volume, compute_fingerprint, run_bpm_detection};
use satori::vocal::analyze_vocal_activity;

pub fn analyze_mono_samples(
    samples: &[f32],
    sample_rate: u32,
    duration: f32,
    analyze_bpm: bool,
) -> TrackAnalysis {
    let volume = analyze_volume(samples);
    let energy = analyze_energy(samples, sample_rate, duration);
    let bpm = if analyze_bpm {
        run_bpm_detection(samples, sample_rate, duration)
    } else {
        None
    };
    let fingerprint = compute_fingerprint(samples, sample_rate);
    let outro = analyze_outro_multiband(samples, sample_rate, duration, energy.trailing_silence);
    let intro = analyze_intro(
        &energy.energy_per_second,
        energy.average_energy,
        samples,
        sample_rate,
        duration,
    );

    let vocal_activity = analyze_vocal_activity(samples, sample_rate, duration);
    let content_end = (duration - energy.trailing_silence).clamp(0.0, duration);
    let (sections, key) = sections::analyze_song_sections_and_key(
        samples,
        sample_rate,
        &sections::SectionHints {
            duration,
            content_end,
            tempo: bpm.as_ref().and_then(sections::confident_structure_tempo),
            vocal_activity: vocal_activity.as_ref(),
        },
    );
    complete_analysis(TrackAnalysis {
        volume,
        energy,
        bpm,
        fingerprint,
        outro,
        intro,
        phrases: None,
        sections,
        vocal_activity,
        mix_candidates: None,
        key,
        foreground: None,
        bar_structure: None,
        duration,
    })
}

/// Full stereo-aware (or mono fallback) structural audio analysis: preserves stereo Mid/Side
/// cues for foreground lead-instrument salience, HPSS harmonic/percussive separation, and
/// bar-synchronous orchestration structure (0 MB ML).
pub fn analyze_pcm_interleaved(
    interleaved: &[f32],
    sample_rate: u32,
    channels: usize,
    duration: f32,
    analyze_bpm: bool,
) -> TrackAnalysis {
    let ch = channels.max(1);
    let mono: Vec<f32> = if ch == 1 {
        interleaved.to_vec()
    } else {
        let frames = interleaved.len() / ch;
        let inv = 1.0 / ch as f32;
        (0..frames)
            .map(|f| {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    sum += interleaved[f * ch + c];
                }
                sum * inv
            })
            .collect()
    };
    let mut analysis = analyze_mono_samples(&mono, sample_rate, duration, analyze_bpm);
    let fg = foreground::analyze_foreground_pcm(interleaved, sample_rate, ch, duration);
    let bar_struct =
        bar_structure::analyze_bar_structure(analysis.bpm.as_ref(), fg.as_ref(), &analysis.energy);
    analysis.foreground = fg;
    analysis.bar_structure = bar_struct;
    analysis
}

pub(crate) fn complete_analysis(mut result: TrackAnalysis) -> TrackAnalysis {
    let TrackAnalysis {
        energy,
        bpm,
        outro,
        intro,
        vocal_activity,
        duration,
        ..
    } = &result;
    let phrases = bpm
        .as_ref()
        .and_then(|b| phrase_analysis(b, intro.as_ref()));
    // Mix candidates keep the old grid so that AutoMix without emotional
    // transitions plans exactly as it did before sections were detected.
    let legacy_sections = analyze_legacy_grid_sections(
        energy,
        bpm.as_ref(),
        intro.as_ref(),
        outro.as_ref(),
        vocal_activity.as_ref(),
        *duration,
    );
    let mix_candidates = build_mix_point_analysis(
        energy,
        bpm.as_ref(),
        outro.as_ref(),
        phrases.as_ref(),
        legacy_sections.as_ref(),
        vocal_activity.as_ref(),
        *duration,
    );
    result.phrases = phrases;
    result.mix_candidates = mix_candidates;
    result
}

fn phrase_analysis(bpm: &BPMResult, intro: Option<&IntroAnalysis>) -> Option<PhraseAnalysis> {
    let head_phrases = confident_bar_phrases(bpm.head.as_ref());
    let tail_phrases = confident_bar_phrases(bpm.tail.as_ref());
    if head_phrases.is_empty() && tail_phrases.len() < 2 {
        return None;
    }

    let intro_end = intro
        .map(|value| value.energy_build_duration)
        .unwrap_or(0.0);
    let mix_in_start = head_phrases
        .iter()
        .find(|phrase| phrase.start >= intro_end)
        .or_else(|| head_phrases.first())
        .map(|phrase| phrase.start);
    let mix_out_start = if tail_phrases.len() >= 4 {
        tail_phrases
            .get(tail_phrases.len() - 4)
            .map(|phrase| phrase.start)
    } else if tail_phrases.len() >= 2 {
        tail_phrases
            .get(tail_phrases.len() - 2)
            .map(|phrase| phrase.start)
    } else {
        None
    };

    let mut phrases = head_phrases;
    phrases.extend(tail_phrases);
    phrases.sort_by(|left, right| left.start.total_cmp(&right.start));
    phrases.dedup_by(|left, right| (left.start - right.start).abs() < 0.25);
    for (index, phrase) in phrases.iter_mut().enumerate() {
        phrase.index = index as u32;
    }
    let phrase_at = |start: Option<f32>| {
        start.and_then(|start| {
            phrases
                .iter()
                .find(|phrase| (phrase.start - start).abs() < 0.25)
                .cloned()
        })
    };
    let mix_out_phrase = phrase_at(mix_out_start);
    let mix_in_phrase = phrase_at(mix_in_start);

    Some(PhraseAnalysis {
        phrases,
        mix_out_phrase,
        mix_in_phrase,
    })
}

fn confident_bar_phrases(region: Option<&BeatRegion>) -> Vec<Phrase> {
    let Some(region) = region.filter(|region| {
        region.confidence >= 0.5
            && region.meter_confidence >= 0.35
            && region.period.is_finite()
            && region.period > 0.0
    }) else {
        return Vec::new();
    };
    let Some(downbeat_index) = region.downbeat.map(usize::from) else {
        return Vec::new();
    };
    const BEATS_PER_PHRASE: usize = 16;
    if downbeat_index >= region.beats.len() {
        return Vec::new();
    }

    (downbeat_index..region.beats.len())
        .step_by(BEATS_PER_PHRASE)
        .filter_map(|start| {
            let end = start.checked_add(BEATS_PER_PHRASE - 1)?;
            (end < region.beats.len()).then(|| Phrase {
                start: region.beats[start],
                end: region.beats[end],
                index: 0,
            })
        })
        .collect()
}

#[cfg(test)]
mod phrase_tests {
    use super::*;

    fn beat_region(start: f32, count: usize, downbeat: Option<u8>) -> BeatRegion {
        let period = 0.5;
        BeatRegion {
            beats: (0..count)
                .map(|index| start + index as f32 * period)
                .collect(),
            phase: start,
            period,
            stability: 0.95,
            coverage: count as f32 * period,
            confidence: 0.9,
            meter_confidence: if downbeat.is_some() { 0.8 } else { 0.0 },
            downbeat,
        }
    }

    #[test]
    fn phrases_use_absolute_measured_beats_and_bar_phase() {
        let bpm = BPMResult {
            bpm: 120.0,
            confidence: 0.9,
            beat_grid: (0..64).map(|index| index as f32 * 0.5).collect(),
            analysis_offset: 90.0,
            tempo_candidates: Vec::new(),
            head: Some(beat_region(0.2, 80, Some(2))),
            tail: Some(beat_region(150.1, 96, Some(1))),
        };
        let intro = IntroAnalysis {
            quiet_intro_duration: 8.0,
            energy_build_duration: 8.0,
            intro_energy_ratio: 0.5,
            multiband_energy: None,
        };

        let analysis = phrase_analysis(&bpm, Some(&intro)).expect("measured bar phrases");
        assert!((analysis.mix_in_phrase.as_ref().unwrap().start - 9.2).abs() < 1e-3);
        assert!((analysis.mix_out_phrase.as_ref().unwrap().start - 158.6).abs() < 1e-3);
        assert_eq!(analysis.mix_in_phrase.as_ref().unwrap().index, 1);
        assert_eq!(analysis.mix_out_phrase.as_ref().unwrap().index, 5);
        assert!(analysis.phrases.iter().all(|phrase| phrase.start >= 0.2));
        assert!(analysis.phrases.iter().any(|phrase| phrase.start >= 150.0));
    }

    #[test]
    fn phrases_are_omitted_when_bar_phase_is_unknown() {
        let bpm = BPMResult {
            bpm: 120.0,
            confidence: 0.9,
            beat_grid: (0..64).map(|index| index as f32 * 0.5).collect(),
            analysis_offset: 90.0,
            tempo_candidates: Vec::new(),
            head: Some(beat_region(0.0, 40, None)),
            tail: Some(beat_region(150.0, 40, None)),
        };

        assert!(phrase_analysis(&bpm, None).is_none());
    }
}
