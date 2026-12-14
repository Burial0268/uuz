//! Core configuration types for the `reimu` mixing engine (`CrossfadeCurve`,
//! `AutoMixConfig`, and `LimiterConfig`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrossfadeCurve {
    #[serde(rename = "linear")]
    Linear,
    #[serde(rename = "equalPower", alias = "equal_power")]
    EqualPower,
    #[serde(rename = "sCurve", alias = "s_curve")]
    SCurve,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoMixConfig {
    pub enabled: bool,
    pub crossfade_duration: f64,
    pub bpm_match: bool,
    pub beat_align: bool,
    pub volume_norm: bool,
    pub transition_effects: bool,
    pub vocal_guard: bool,
    pub emotional_transition: bool,
}

impl Default for AutoMixConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            crossfade_duration: 8.0,
            bpm_match: true,
            beat_align: true,
            volume_norm: true,
            transition_effects: true,
            vocal_guard: true,
            emotional_transition: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LimiterConfig {
    pub enabled: bool,
    pub threshold_db: f32,
    pub ceiling_db: f32,
    pub release_ms: f32,
}

impl Default for LimiterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold_db: -0.26,
            ceiling_db: -0.26,
            release_ms: 120.0,
        }
    }
}
