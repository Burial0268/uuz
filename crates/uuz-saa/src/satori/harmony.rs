//! Pure-DSP music-theory harmonic key estimation (Temperley / Krumhansl-Schmuckler
//! 24-key chroma correlation) and Camelot / Circle-of-Fifths compatibility rules.
//!
//! Zero neural weights; operates directly on the 12-bin chroma frames already extracted
//! by `sections::StructureFeatureExtractor`.

use serde::{Deserialize, Serialize};

/// Pitch class 0..11 (`0 = C, 1 = C#, 2 = D, ..., 11 = B`) + mode + correlation confidence.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeyEstimate {
    pub pitch_class: u8,
    pub major: bool,
    pub confidence: f32,
}

impl KeyEstimate {
    pub const MIN_CONFIDENCE: f32 = 0.22;

    pub fn is_usable(self) -> bool {
        self.pitch_class < 12 && self.confidence >= Self::MIN_CONFIDENCE
    }

    pub fn name(self) -> String {
        const NAMES: [&str; 12] = [
            "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
        ];
        let pc = NAMES.get(self.pitch_class as usize).copied().unwrap_or("?");
        if self.major {
            format!("{pc} maj")
        } else {
            format!("{pc} min")
        }
    }
}

/// Whole-track plus local intro/outro key estimates (songs modulate, so transitions
/// care primarily about `outro` of track A vs `intro` of track B).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KeyAnalysis {
    pub overall: KeyEstimate,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intro: Option<KeyEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outro: Option<KeyEstimate>,
}

/// Standard DJ Circle-of-Fifths / Camelot Wheel harmonic relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CamelotRelation {
    /// Same key, +/- fifth (dominant/subdominant), or relative major/minor (same 7 notes).
    Compatible,
    /// Parallel major/minor (shared tonic) or +/- whole tone (two steps on circle of fifths).
    Adjacent,
    /// Neither strongly consonant nor severely clashing.
    Neutral,
    /// Semitone (+/-1) or tritone (6 semitones): harsh dissonance when overlapped.
    Clashing,
    /// Either side lacks a reliable tonal estimate (percussive, ambient noise, etc.).
    Unknown,
}

impl CamelotRelation {
    pub fn length_scale(self) -> f64 {
        match self {
            Self::Compatible | Self::Unknown => 1.0,
            Self::Adjacent => 0.85,
            Self::Neutral => 0.70,
            Self::Clashing => 0.40,
        }
    }

    pub fn clash_risk(self) -> f64 {
        match self {
            Self::Compatible => 0.0,
            Self::Adjacent => 0.20,
            Self::Neutral => 0.45,
            Self::Clashing => 1.0,
            Self::Unknown => 0.25,
        }
    }
}

/// Krumhansl-Kessler (1990) perceptual major/minor tonal hierarchy profiles (MIR industry
/// standard; handles natural minor b7 cleanly alongside harmonic minor #7).
const MAJOR_PROFILE: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const MINOR_PROFILE: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn pearson_12(x: &[f32; 12], template: &[f32; 12], shift: usize) -> f32 {
    let mean_x = x.iter().sum::<f32>() / 12.0;
    let mean_t = template.iter().sum::<f32>() / 12.0;
    let mut num = 0.0f32;
    let mut den_x = 0.0f32;
    let mut den_t = 0.0f32;
    for pc in 0..12 {
        let dx = x[pc] - mean_x;
        // Shift template so tonic aligns with pitch class `shift`.
        let dt = template[(pc + 12 - shift) % 12] - mean_t;
        num += dx * dt;
        den_x += dx * dx;
        den_t += dt * dt;
    }
    let denom = (den_x * den_t).sqrt();
    if denom <= 1e-9 { 0.0 } else { num / denom }
}

/// Estimate key from an accumulated 12-bin chroma vector (`0 = C .. 11 = B`).
pub fn estimate_key_from_chroma(chroma: &[f32; 12]) -> KeyEstimate {
    let total: f32 = chroma.iter().copied().filter(|v| *v > 0.0).sum();
    if total <= 1e-6 {
        return KeyEstimate {
            pitch_class: 0,
            major: true,
            confidence: 0.0,
        };
    }

    let mut norm = [0.0f32; 12];
    for i in 0..12 {
        norm[i] = chroma[i].max(0.0) / total;
    }

    // Flat chroma (noise / pure unpitched percussion) has near-zero variance.
    let mean = 1.0 / 12.0;
    let std = (norm.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 12.0).sqrt();
    if std < 0.012 {
        return KeyEstimate {
            pitch_class: 0,
            major: true,
            confidence: 0.0,
        };
    }

    let mut scores: Vec<(u8, bool, f32)> = Vec::with_capacity(24);
    for shift in 0..12u8 {
        scores.push((
            shift,
            true,
            pearson_12(&norm, &MAJOR_PROFILE, shift as usize),
        ));
        scores.push((
            shift,
            false,
            pearson_12(&norm, &MINOR_PROFILE, shift as usize),
        ));
    }
    scores.sort_by(|a, b| b.2.total_cmp(&a.2));

    let (best_pc, best_maj, best_r) = scores[0];
    // Compare against the best non-relative rival so relative major/minor closeness
    // does not artificially collapse confidence on genuinely tonal music.
    let rel_pc = if best_maj {
        (best_pc + 9) % 12
    } else {
        (best_pc + 3) % 12
    };
    let rival_r = scores
        .iter()
        .skip(1)
        .find(|&&(pc, maj, _)| !(pc == rel_pc && maj != best_maj))
        .map_or(0.0, |s| s.2);

    let margin = ((best_r - rival_r) / 0.18).clamp(0.0, 1.0);
    let confidence = (best_r.max(0.0) * (0.45 + 0.55 * margin)).clamp(0.0, 1.0);

    KeyEstimate {
        pitch_class: best_pc,
        major: best_maj,
        confidence,
    }
}

/// Evaluate harmonic transition compatibility between outgoing `outro` key and incoming `intro` key.
pub fn camelot_relation(
    outgoing: Option<&KeyAnalysis>,
    incoming: Option<&KeyAnalysis>,
) -> CamelotRelation {
    let pick = |ka: Option<&KeyAnalysis>, outro: bool| -> Option<KeyEstimate> {
        let ka = ka?;
        let local = if outro { ka.outro } else { ka.intro };
        local
            .filter(|k| k.is_usable())
            .or_else(|| ka.overall.is_usable().then_some(ka.overall))
    };

    let (Some(a), Some(b)) = (pick(outgoing, true), pick(incoming, false)) else {
        return CamelotRelation::Unknown;
    };

    let interval = (b.pitch_class + 12 - a.pitch_class) % 12;
    if a.major == b.major {
        // Same key or +/- fifth on the circle of fifths.
        if matches!(interval, 0 | 5 | 7) {
            return CamelotRelation::Compatible;
        }
        // Two steps on the circle of fifths (+/- whole tone).
        if matches!(interval, 2 | 10) {
            return CamelotRelation::Adjacent;
        }
    } else if (a.major && interval == 9) || (!a.major && interval == 3) {
        // Relative major / relative minor (share exact same 7 diatonic pitch classes).
        return CamelotRelation::Compatible;
    } else if interval == 0 {
        // Parallel major / minor (shared tonic).
        return CamelotRelation::Adjacent;
    }

    // Semitone (+/-1) or tritone (6 semitones): harsh dissonance.
    if matches!(interval, 1 | 6 | 11) {
        return CamelotRelation::Clashing;
    }
    CamelotRelation::Neutral
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperley_key_estimator_identifies_major_and_minor_chords() {
        // C major triad + diatonic scale emphasis: C(0), E(4), G(7), F(5), D(2), A(9), B(11)
        let c_maj = [
            1.0, 0.0, 0.35, 0.0, 0.8, 0.45, 0.0, 0.85, 0.0, 0.35, 0.0, 0.3,
        ];
        let est = estimate_key_from_chroma(&c_maj);
        assert_eq!((est.pitch_class, est.major), (0, true));
        assert!(est.confidence > 0.5, "conf={}", est.confidence);

        // A minor triad + natural minor scale: A(9), C(0), E(4), D(2), G(7), F(5), B(11)
        let a_min = [0.75, 0.0, 0.4, 0.0, 0.8, 0.35, 0.0, 0.4, 0.0, 1.0, 0.0, 0.3];
        let est_min = estimate_key_from_chroma(&a_min);
        assert_eq!((est_min.pitch_class, est_min.major), (9, false));
        assert!(est_min.confidence > 0.4, "conf={}", est_min.confidence);

        // Flat unpitched noise must have zero confidence.
        let noise = [1.0; 12];
        assert!(!estimate_key_from_chroma(&noise).is_usable());
    }

    #[test]
    fn camelot_wheel_rules_match_standard_music_theory() {
        let mk = |pc: u8, major: bool| KeyAnalysis {
            overall: KeyEstimate {
                pitch_class: pc,
                major,
                confidence: 0.8,
            },
            intro: None,
            outro: None,
        };
        let c_maj = mk(0, true);
        let g_maj = mk(7, true);
        let f_maj = mk(5, true);
        let a_min = mk(9, false);
        let c_min = mk(0, false);
        let d_maj = mk(2, true);
        let cs_maj = mk(1, true);
        let fs_maj = mk(6, true);

        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&c_maj)),
            CamelotRelation::Compatible
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&g_maj)),
            CamelotRelation::Compatible
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&f_maj)),
            CamelotRelation::Compatible
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&a_min)),
            CamelotRelation::Compatible
        );
        assert_eq!(
            camelot_relation(Some(&a_min), Some(&c_maj)),
            CamelotRelation::Compatible
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&c_min)),
            CamelotRelation::Adjacent
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&d_maj)),
            CamelotRelation::Adjacent
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&cs_maj)),
            CamelotRelation::Clashing
        );
        assert_eq!(
            camelot_relation(Some(&c_maj), Some(&fs_maj)),
            CamelotRelation::Clashing
        );
    }
}
