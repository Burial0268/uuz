//! Frozen signal-proxy fitness `J_proxy` (lower is better, bounded in [0, 1]).
//!
//! Design invariant from the research plan:
//! - Each perceptual construct enters the objective ONCE (no double-counting RMS, vocal,
//!   or low-band between PairScore and rendered metrics).
//! - Lightweight complexity penalty only penalizes unnecessary extra effect primitives,
//!   never genre or style labels.
//! - PairScore is always preserved alongside `J_proxy` as an independent reference ranker.

use serde::{Deserialize, Serialize};

use crate::reimu::renderer::{RenderMetrics, RenderStatus};
use crate::yukari::plan::{CrossfadePlan, PairScore};

pub const FITNESS_VERSION: &str = "proxy_v1";
pub const FITNESS_V2_VERSION: &str = "proxy_v2_anti_hack";
pub const FITNESS_V3_VERSION: &str = "dsp_v3_physical";
pub const FITNESS_V4_VERSION: &str = "dsp_v4_length_invariant";
pub const FITNESS_V5_VERSION: &str = "dsp_v5_musical";
pub const FITNESS_V6_VERSION: &str = "uuz_v6_full";
pub const FITNESS_V7_VERSION: &str = "uuz_v7_continuity";
pub const V7_BASE_WEIGHTS: [f64; 5] = [0.75, 0.08, 0.06, 0.07, 0.04];

/// V7 reuses the rendered v6 objective and adds costs for the music outside
/// the overlap. Both teacher collection and search must use the same blend.
pub fn continuity_objective(
    v6: &ProxyScoreBreakdown,
    features: [f64; 4],
    weights: [f64; 5],
) -> f64 {
    if !v6.safety_passed {
        return v6.j_proxy;
    }
    let [intro, outro, phrase_cut, energy_change] = features;
    weights[0] * v6.j_proxy
        + weights[1] * intro
        + weights[2] * outro
        + weights[3] * phrase_cut
        + weights[4] * energy_change
}

/// UUZ Unified Resource-Efficient & Musically Constrained Objective (`uuz_v6_full`, 0 MB ML):
/// Directly instantiates UUZ §2.4:
///   `J_UUZ(z) = sum_k w_k D_k(z) + lambda_t C_warp(z) + lambda_a C_artifact(z)`
/// Integrates all 6 pure-DSP music-theory layers + stereo Mid/Side foreground lead clash +
/// bar-synchronous orchestration texture opening + explicit Minimal-Intervention warp cost.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeightsV6 {
    pub mel_excess_step: f64,
    pub mel_excess_jerk: f64,
    pub mel_excess_shock: f64,
    pub momentary_smooth: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub mid_clash: f64,
    pub harmonic_clash: f64,
    pub beat_and_groove: f64,
    pub lead_and_vocal_clash: f64,
    pub bar_phrase_texture: f64,
    pub warp_cost: f64,
    pub limiter_activity: f64,
}

impl Default for ProxyWeightsV6 {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            mel_excess_step: 0.11,
            mel_excess_jerk: 0.11,
            mel_excess_shock: 0.13,
            momentary_smooth: 0.12,
            post_step: 0.06,
            low_clash: 0.09,
            mid_clash: 0.03,
            harmonic_clash: 0.07,
            beat_and_groove: 0.09,
            lead_and_vocal_clash: 0.08,
            bar_phrase_texture: 0.05,
            warp_cost: 0.04,
            limiter_activity: 0.02,
        }
    }
}

pub fn evaluate_uuz_fitness_v6(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeightsV6,
) -> ProxyScoreBreakdown {
    // 1. Length-invariant context-relative 24-band log-mel smoothness
    let mel_excess_step = (f64::from(metrics.rendered_mel_excess_step) / 0.12).clamp(0.0, 1.0);
    let mel_excess_jerk = (f64::from(metrics.rendered_mel_excess_jerk) / 0.16).clamp(0.0, 1.0);
    let mel_excess_shock = ((f64::from(metrics.rendered_mel_excess_shock) / 0.08) * 0.70
        + (f64::from(metrics.rendered_mel_peak_shock) / 0.18) * 0.30)
        .clamp(0.0, 1.0);

    // 2. Context-relative 400 ms momentary loudness smoothness + post-fade step
    let momentary_smooth = ((f64::from(metrics.momentary_excess_jump_db) / 4.0) * 0.55
        + (f64::from(metrics.momentary_excess_jerk_db) / 1.0) * 0.25
        + (f64::from(metrics.momentary_max_jump_db) / 8.0) * 0.20)
        .clamp(0.0, 1.0);
    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 4.5).clamp(0.0, 1.0);

    // 3. Hybrid density + soft-cap low/mid band clash
    let dur = plan.duration.max(1.0);
    let low_clash = (0.5 * (f64::from(metrics.low_clash_secs) / dur).clamp(0.0, 1.0)
        + 0.5 * (f64::from(metrics.low_clash_secs) / 3.5).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);
    let mid_clash = (0.5 * (f64::from(metrics.mid_clash_secs) / dur).clamp(0.0, 1.0)
        + 0.5 * (f64::from(metrics.mid_clash_secs) / 7.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);

    // 4. L6 Harmony: rendered parabolic-peak chroma dissonance + Camelot overlap risk
    let dur_overlap_exposure = ((dur - 3.0) / 10.0).clamp(0.0, 1.0);
    let camelot_pen = metrics.camelot_relation.clash_risk() * dur_overlap_exposure;
    let harmonic_clash =
        (0.70 * f64::from(metrics.rendered_harmonic_clash) + 0.30 * camelot_pen).clamp(0.0, 1.0);

    // 5. L2+L4 Beat phase + 50 fps rendered dual-deck groove alignment
    let grid_pen = if metrics.beat_phase_pairs_checked > 0 {
        if plan.beat_synced {
            (metrics.beat_phase_error_rms_ms / 50.0).clamp(0.0, 1.0)
        } else {
            (0.28 + (metrics.beat_phase_error_rms_ms / 80.0).clamp(0.0, 1.0) * 0.45).clamp(0.0, 1.0)
        }
    } else {
        0.15
    };
    let beat_and_groove = if metrics.rendered_groove_active {
        let groove_pen = (1.0 - f64::from(metrics.rendered_groove_alignment)).clamp(0.0, 1.0);
        (0.55 * groove_pen + 0.45 * grid_pen).clamp(0.0, 1.0)
    } else {
        (grid_pen * 0.6).clamp(0.0, 1.0)
    };

    // 6. Stereo Mid/Side foreground lead instrument clash + vocal overlap
    let vocal_pen = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let lead_pen = f64::from(metrics.rendered_lead_clash).clamp(0.0, 1.0);
    let lead_and_vocal_clash = (0.60 * lead_pen + 0.40 * vocal_pen).clamp(0.0, 1.0);

    // 7. L5 Bar-synchronous orchestration texture opening + phrase boundary alignment
    let texture_pen = (1.0 - f64::from(metrics.texture_opening_score)).clamp(0.0, 1.0);
    let phrase_pen = (1.0 - f64::from(metrics.phrase_alignment_score)).clamp(0.0, 1.0);
    let structural =
        (pair_score.timing * 0.35 + pair_score.phrase * 0.35 + pair_score.boundary * 0.30)
            .clamp(0.0, 1.0);
    let bar_phrase_texture =
        (0.45 * texture_pen + 0.35 * phrase_pen + 0.20 * structural).clamp(0.0, 1.0);

    // 8. Minimal-intervention C_warp & limiter artifact cost
    let warp_cost = f64::from(metrics.warp_intervention_cost).clamp(0.0, 1.0);
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: bar_phrase_texture,
        boundary: pair_score.boundary,
        rhythm: mel_excess_step,
        tempo_stretch: warp_cost,
        loudness_path: momentary_smooth,
        loudness_bump_dip: mel_excess_jerk,
        post_step,
        low_clash,
        tonal_step: mel_excess_shock,
        vocal_overlap: lead_and_vocal_clash,
        beat_phase: beat_and_groove,
        limiter_activity,
        effect_complexity: harmonic_clash,
    };

    let raw_j = mel_excess_step * weights.mel_excess_step
        + mel_excess_jerk * weights.mel_excess_jerk
        + mel_excess_shock * weights.mel_excess_shock
        + momentary_smooth * weights.momentary_smooth
        + post_step * weights.post_step
        + low_clash * weights.low_clash
        + mid_clash * weights.mid_clash
        + harmonic_clash * weights.harmonic_clash
        + beat_and_groove * weights.beat_and_groove
        + lead_and_vocal_clash * weights.lead_and_vocal_clash
        + bar_phrase_texture * weights.bar_phrase_texture
        + warp_cost * weights.warp_cost
        + limiter_activity * weights.limiter_activity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_V6_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}

/// Pure-DSP length-invariant + music-theory grounded fitness (`dsp_v5_musical`, ZERO ML weights):
/// Extends `dsp_v4_length_invariant` with full 6-layer music-theory physics computed strictly
/// from PCM & isolated deck renders (0 MB neural weights):
/// - L6 Harmony: rendered 12-bin chroma cross-dissonance (minor-2nd & tritone clash) +
///   Camelot / Circle-of-Fifths key compatibility overlap modulation.
/// - L2+L4 Rhythm & Groove: fuses beat-grid phase error with rendered dual-deck 50 fps
///   percussion onset-flux zero-lag alignment (`rendered_groove_alignment`), preventing
///   real-audio flamming / trainwrecking even when heuristic grids are imperfect.
/// - L5 Hypermeter: 4-bar / 8-bar phrase & section boundary alignment (`phrase_alignment_score`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeightsV5 {
    pub mel_excess_step: f64,
    pub mel_excess_jerk: f64,
    pub mel_excess_shock: f64,
    pub momentary_smooth: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub mid_clash: f64,
    pub harmonic_clash: f64,
    pub beat_and_groove: f64,
    pub vocal_overlap: f64,
    pub phrase_placement: f64,
    pub limiter_activity: f64,
}

impl Default for ProxyWeightsV5 {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            mel_excess_step: 0.12,
            mel_excess_jerk: 0.12,
            mel_excess_shock: 0.14,
            momentary_smooth: 0.13,
            post_step: 0.06,
            low_clash: 0.10,
            mid_clash: 0.04,
            harmonic_clash: 0.08,
            beat_and_groove: 0.10,
            vocal_overlap: 0.05,
            phrase_placement: 0.04,
            limiter_activity: 0.02,
        }
    }
}

pub fn evaluate_dsp_fitness_v5(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeightsV5,
) -> ProxyScoreBreakdown {
    // 1. Length-invariant context-relative 24-band log-mel smoothness
    let mel_excess_step = (f64::from(metrics.rendered_mel_excess_step) / 0.12).clamp(0.0, 1.0);
    let mel_excess_jerk = (f64::from(metrics.rendered_mel_excess_jerk) / 0.16).clamp(0.0, 1.0);
    let mel_excess_shock = ((f64::from(metrics.rendered_mel_excess_shock) / 0.08) * 0.70
        + (f64::from(metrics.rendered_mel_peak_shock) / 0.18) * 0.30)
        .clamp(0.0, 1.0);

    // 2. Context-relative 400 ms momentary loudness smoothness + post-fade step
    let momentary_smooth = ((f64::from(metrics.momentary_excess_jump_db) / 4.0) * 0.55
        + (f64::from(metrics.momentary_excess_jerk_db) / 1.0) * 0.25
        + (f64::from(metrics.momentary_max_jump_db) / 8.0) * 0.20)
        .clamp(0.0, 1.0);
    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 4.5).clamp(0.0, 1.0);

    // 3. Hybrid density + soft-cap low/mid band clash
    let dur = plan.duration.max(1.0);
    let low_clash = (0.5 * (f64::from(metrics.low_clash_secs) / dur).clamp(0.0, 1.0)
        + 0.5 * (f64::from(metrics.low_clash_secs) / 3.5).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);
    let mid_clash = (0.5 * (f64::from(metrics.mid_clash_secs) / dur).clamp(0.0, 1.0)
        + 0.5 * (f64::from(metrics.mid_clash_secs) / 7.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);

    // 4. L6 Music-theory harmony: rendered chroma cross-dissonance + Camelot overlap risk
    let dur_overlap_exposure = ((dur - 3.0) / 10.0).clamp(0.0, 1.0);
    let camelot_pen = metrics.camelot_relation.clash_risk() * dur_overlap_exposure;
    let harmonic_clash =
        (0.70 * f64::from(metrics.rendered_harmonic_clash) + 0.30 * camelot_pen).clamp(0.0, 1.0);

    // 5. L2+L4 Beat & real-audio groove alignment
    let grid_pen = if metrics.beat_phase_pairs_checked > 0 {
        if plan.beat_synced {
            (metrics.beat_phase_error_rms_ms / 50.0).clamp(0.0, 1.0)
        } else {
            (0.28 + (metrics.beat_phase_error_rms_ms / 80.0).clamp(0.0, 1.0) * 0.45).clamp(0.0, 1.0)
        }
    } else {
        0.15
    };
    let beat_and_groove = if metrics.rendered_groove_active {
        let groove_pen = (1.0 - f64::from(metrics.rendered_groove_alignment)).clamp(0.0, 1.0);
        (0.55 * groove_pen + 0.45 * grid_pen).clamp(0.0, 1.0)
    } else {
        (grid_pen * 0.6).clamp(0.0, 1.0)
    };

    // 6. Vocal overlap, L5 phrase hypermeter placement & limiter safety
    let vocal_overlap = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let structural =
        (pair_score.timing * 0.35 + pair_score.phrase * 0.35 + pair_score.boundary * 0.30)
            .clamp(0.0, 1.0);
    let phrase_pen = (1.0 - f64::from(metrics.phrase_alignment_score)).clamp(0.0, 1.0);
    let phrase_placement = (0.55 * phrase_pen + 0.45 * structural).clamp(0.0, 1.0);
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: phrase_pen,
        boundary: pair_score.boundary,
        rhythm: mel_excess_step,
        tempo_stretch: harmonic_clash,
        loudness_path: momentary_smooth,
        loudness_bump_dip: mel_excess_jerk,
        post_step,
        low_clash,
        tonal_step: mel_excess_shock,
        vocal_overlap,
        beat_phase: beat_and_groove,
        limiter_activity,
        effect_complexity: mid_clash,
    };

    let raw_j = mel_excess_step * weights.mel_excess_step
        + mel_excess_jerk * weights.mel_excess_jerk
        + mel_excess_shock * weights.mel_excess_shock
        + momentary_smooth * weights.momentary_smooth
        + post_step * weights.post_step
        + low_clash * weights.low_clash
        + mid_clash * weights.mid_clash
        + harmonic_clash * weights.harmonic_clash
        + beat_and_groove * weights.beat_and_groove
        + vocal_overlap * weights.vocal_overlap
        + phrase_placement * weights.phrase_placement
        + limiter_activity * weights.limiter_activity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_V5_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}

/// Strictly length-invariant pure-DSP fitness (`dsp_v4_length_invariant`, ZERO ML weights):
/// Designed directly from Discovery 4 (`b_7a97470d.wav` human listening audit):
/// 1. Replaces cumulative `rendered_mel_detour` (which grew linearly with frame count `T`) and
///    `duration_parsimony` / `stretch_load` with context-relative per-frame mel excess step,
///    excess jerk, and excess shock (`seam - context`), eliminating short-cut bias against
///    musical 4–8 bar beat-mixes and plateau mixes.
/// 2. Uses context-relative 400 ms momentary loudness excess jump/jerk + post-fade step.
/// 3. Balances low/mid clash via a 50/50 density + soft-cap blend so BassSwap / PlateauMix
///    transitions are rewarded cleanly without incentivizing either 3 s abrupt cuts or 16 s mud.
/// 4. Protects genuine beat-synced alignment so search cannot cheat by dropping BeatMix.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeightsV4 {
    pub mel_excess_step: f64,
    pub mel_excess_jerk: f64,
    pub mel_excess_shock: f64,
    pub momentary_smooth: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub mid_clash: f64,
    pub beat_phase: f64,
    pub vocal_overlap: f64,
    pub structural_placement: f64,
    pub limiter_activity: f64,
}

impl Default for ProxyWeightsV4 {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            mel_excess_step: 0.14,
            mel_excess_jerk: 0.14,
            mel_excess_shock: 0.16,
            momentary_smooth: 0.14,
            post_step: 0.07,
            low_clash: 0.11,
            mid_clash: 0.05,
            beat_phase: 0.09,
            vocal_overlap: 0.05,
            structural_placement: 0.03,
            limiter_activity: 0.02,
        }
    }
}

pub fn evaluate_dsp_fitness_v4(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeightsV4,
) -> ProxyScoreBreakdown {
    // 1. Length-invariant context-relative 24-band log-mel smoothness
    let mel_excess_step = (f64::from(metrics.rendered_mel_excess_step) / 0.12).clamp(0.0, 1.0);
    let mel_excess_jerk = (f64::from(metrics.rendered_mel_excess_jerk) / 0.16).clamp(0.0, 1.0);
    let mel_excess_shock = ((f64::from(metrics.rendered_mel_excess_shock) / 0.08) * 0.70
        + (f64::from(metrics.rendered_mel_peak_shock) / 0.18) * 0.30)
        .clamp(0.0, 1.0);

    // 2. Context-relative 400 ms momentary loudness smoothness + post-fade step
    let momentary_smooth = ((f64::from(metrics.momentary_excess_jump_db) / 4.0) * 0.55
        + (f64::from(metrics.momentary_excess_jerk_db) / 1.0) * 0.25
        + (f64::from(metrics.momentary_max_jump_db) / 8.0) * 0.20)
        .clamp(0.0, 1.0);
    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 4.5).clamp(0.0, 1.0);

    // 3. Hybrid density + soft-cap band clash (no 3s shortcut bias, no 16s mud loophole)
    let dur = plan.duration.max(1.0);
    let low_density = (f64::from(metrics.low_clash_secs) / dur).clamp(0.0, 1.0);
    let low_abs = (f64::from(metrics.low_clash_secs) / 3.5).clamp(0.0, 1.0);
    let low_clash = (0.5 * low_density + 0.5 * low_abs).clamp(0.0, 1.0);

    let mid_density = (f64::from(metrics.mid_clash_secs) / dur).clamp(0.0, 1.0);
    let mid_abs = (f64::from(metrics.mid_clash_secs) / 7.0).clamp(0.0, 1.0);
    let mid_clash = (0.5 * mid_density + 0.5 * mid_abs).clamp(0.0, 1.0);

    // 4. Musical alignment, vocal separation, structural placement & safety
    let beat_phase = if metrics.beat_phase_pairs_checked > 0 {
        if plan.beat_synced {
            (metrics.beat_phase_error_rms_ms / 50.0).clamp(0.0, 1.0)
        } else {
            (0.28 + (metrics.beat_phase_error_rms_ms / 80.0).clamp(0.0, 1.0) * 0.45).clamp(0.0, 1.0)
        }
    } else {
        0.15
    };
    let vocal_overlap = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let structural_placement =
        (pair_score.timing * 0.35 + pair_score.phrase * 0.35 + pair_score.boundary * 0.30)
            .clamp(0.0, 1.0);
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: pair_score.phrase,
        boundary: pair_score.boundary,
        rhythm: mel_excess_step,
        tempo_stretch: 0.0,
        loudness_path: momentary_smooth,
        loudness_bump_dip: mel_excess_jerk,
        post_step,
        low_clash,
        tonal_step: mel_excess_shock,
        vocal_overlap,
        beat_phase,
        limiter_activity,
        effect_complexity: mid_clash,
    };

    let raw_j = mel_excess_step * weights.mel_excess_step
        + mel_excess_jerk * weights.mel_excess_jerk
        + mel_excess_shock * weights.mel_excess_shock
        + momentary_smooth * weights.momentary_smooth
        + post_step * weights.post_step
        + low_clash * weights.low_clash
        + mid_clash * weights.mid_clash
        + beat_phase * weights.beat_phase
        + vocal_overlap * weights.vocal_overlap
        + structural_placement * weights.structural_placement
        + limiter_activity * weights.limiter_activity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_V4_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}

/// Pure-DSP physically grounded fitness (`dsp_v3_physical`, ZERO ML weights):
/// Designed directly from our v1/v2 reward-hacking diagnosis:
/// 1. Replaces `low_clash_secs / duration` with ABSOLUTE clash seconds (`low_clash_secs`, `mid_clash_secs`)
///    + overlap/stretch duration parsimony so optimizers cannot cheat by stretching to 16 s mud.
/// 2. Adds pure-FFT 24-band rendered Log-Mel trajectory smoothness (`mel_jerk`, `mel_peak_shock`,
///    `mel_detour`) to directly measure timbral continuity & stretch smearing.
/// 3. Uses 400 ms momentary loudness jump/jerk instead of straight-line RMS (respects natural outro fades).
/// 4. Protects beat alignment, vocal separation, and musical boundary placement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeightsV3 {
    pub mel_jerk: f64,
    pub mel_peak_shock: f64,
    pub mel_detour: f64,
    pub momentary_jump: f64,
    pub post_step: f64,
    pub abs_low_clash: f64,
    pub abs_mid_clash: f64,
    pub duration_parsimony: f64,
    pub beat_phase: f64,
    pub vocal_overlap: f64,
    pub structural_placement: f64,
    pub limiter_activity: f64,
}

impl Default for ProxyWeightsV3 {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            mel_jerk: 0.16,
            mel_peak_shock: 0.16,
            mel_detour: 0.14,
            momentary_jump: 0.10,
            post_step: 0.05,
            abs_low_clash: 0.10,
            abs_mid_clash: 0.05,
            duration_parsimony: 0.06,
            beat_phase: 0.07,
            vocal_overlap: 0.05,
            structural_placement: 0.04,
            limiter_activity: 0.02,
        }
    }
}

pub fn evaluate_dsp_fitness_v3(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeightsV3,
) -> ProxyScoreBreakdown {
    // 1. Rendered pure-DSP timbral smoothness (24-band FFT log-mel)
    let mel_jerk = (f64::from(metrics.rendered_mel_jerk) / 0.25).clamp(0.0, 1.0);
    let mel_peak_shock = (f64::from(metrics.rendered_mel_peak_shock) / 0.12).clamp(0.0, 1.0);
    let mel_detour =
        ((f64::from(metrics.rendered_mel_detour) - 1.0).max(0.0) / 14.0).clamp(0.0, 1.0);

    // 2. Momentary loudness smoothness (no straight-line bias against natural outro fades!)
    let momentary_jump = ((f64::from(metrics.momentary_max_jump_db) / 5.0) * 0.7
        + (f64::from(metrics.momentary_jerk_db) / 1.5) * 0.3)
        .clamp(0.0, 1.0);
    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 5.0).clamp(0.0, 1.0);

    // 3. ABSOLUTE superposition mud (never divided by duration!) + overlap parsimony
    let abs_low_clash = (f64::from(metrics.low_clash_secs) / 2.5).clamp(0.0, 1.0);
    let abs_mid_clash = (f64::from(metrics.mid_clash_secs) / 6.0).clamp(0.0, 1.0);
    // Penalize unnecessarily long overlaps (> 8 s) and tempo-stretch overhead.
    let over_dur = ((plan.duration - 8.0).max(0.0) / 12.0).clamp(0.0, 1.0);
    let stretch_load = if (plan.outgoing_rate - 1.0).abs() > 1e-4 {
        (plan.duration / 16.0).clamp(0.0, 1.0) * 0.4
    } else {
        0.0
    };
    let duration_parsimony = (over_dur * 0.7 + stretch_load * 0.3).clamp(0.0, 1.0);

    // 4. Musical alignment & safety
    let beat_phase = if metrics.beat_phase_pairs_checked > 0 {
        (metrics.beat_phase_error_rms_ms / 60.0).clamp(0.0, 1.0)
    } else {
        0.25
    };
    let vocal_overlap = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let structural_placement =
        (pair_score.timing * 0.4 + pair_score.phrase * 0.3 + pair_score.boundary * 0.3)
            .clamp(0.0, 1.0);
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: pair_score.phrase,
        boundary: pair_score.boundary,
        rhythm: mel_detour,
        tempo_stretch: duration_parsimony,
        loudness_path: momentary_jump,
        loudness_bump_dip: mel_jerk,
        post_step,
        low_clash: abs_low_clash,
        tonal_step: mel_peak_shock,
        vocal_overlap,
        beat_phase,
        limiter_activity,
        effect_complexity: abs_mid_clash,
    };

    let raw_j = mel_jerk * weights.mel_jerk
        + mel_peak_shock * weights.mel_peak_shock
        + mel_detour * weights.mel_detour
        + momentary_jump * weights.momentary_jump
        + post_step * weights.post_step
        + abs_low_clash * weights.abs_low_clash
        + abs_mid_clash * weights.abs_mid_clash
        + duration_parsimony * weights.duration_parsimony
        + beat_phase * weights.beat_phase
        + vocal_overlap * weights.vocal_overlap
        + structural_placement * weights.structural_placement
        + limiter_activity * weights.limiter_activity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_V3_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}

/// v2 weights designed after Stage 2 pilot revealed straight-line RMS reward hacking:
/// - Does NOT punish natural outro decays against a straight line; instead penalizes only
///   excessive holes (< -4 dB below min(before, after)) or bumps (> +2 dB above max) + sudden post-fade step.
/// - Strongly protects beat alignment (`beat_phase`) and low-end separation (`low_clash`)
///   so optimizers cannot cheat by abandoning beat-sync or stacking basslines.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeightsV2 {
    pub timing: f64,
    pub phrase: f64,
    pub boundary: f64,
    pub rhythm: f64,
    pub tempo_stretch: f64,
    pub abnormal_hole_bump: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub tonal_step: f64,
    pub vocal_overlap: f64,
    pub beat_phase: f64,
    pub limiter_activity: f64,
    pub effect_complexity: f64,
}

impl Default for ProxyWeightsV2 {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            timing: 0.08,
            phrase: 0.07,
            boundary: 0.08,
            rhythm: 0.06,
            tempo_stretch: 0.04,
            abnormal_hole_bump: 0.11,
            post_step: 0.08,
            low_clash: 0.14,
            tonal_step: 0.05,
            vocal_overlap: 0.11,
            beat_phase: 0.15,
            limiter_activity: 0.02,
            effect_complexity: 0.01,
        }
    }
}

pub fn evaluate_proxy_fitness_v2(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeightsV2,
) -> ProxyScoreBreakdown {
    let duration = plan.duration.max(1.0);

    // Anti-reward-hacking loudness envelope check:
    // Allow natural outro decay up to 3.5 dB below the straight path; only penalize true holes
    // beyond 3.5 dB and bumps beyond 1.5 dB.
    let excess_dip = (f64::from(-metrics.max_dip_db) - 3.5).max(0.0);
    let excess_bump = (f64::from(metrics.max_bump_db) - 1.5).max(0.0);
    let abnormal_hole_bump = ((excess_dip + excess_bump * 1.3) / 8.0).clamp(0.0, 1.0);

    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 5.0).clamp(0.0, 1.0);
    let low_clash = (f64::from(metrics.low_clash_secs) / duration).clamp(0.0, 1.0);
    let tonal_step = (f64::from(metrics.max_band_step_db) / 25.0).clamp(0.0, 1.0);
    let vocal_overlap = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let beat_phase = if metrics.beat_phase_pairs_checked > 0 {
        // Strict beat alignment protection: 40 ms RMS error saturates to 1.0.
        (metrics.beat_phase_error_rms_ms / 40.0).clamp(0.0, 1.0)
    } else {
        0.35
    };
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);
    let active_effects = usize::from(plan.bass_swap.is_some())
        + usize::from(plan.morph.is_some())
        + usize::from(plan.echo.is_some());
    let effect_complexity = active_effects as f64 / 3.0;

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: pair_score.phrase,
        boundary: pair_score.boundary,
        rhythm: pair_score.rhythm,
        tempo_stretch: pair_score.tempo,
        loudness_path: abnormal_hole_bump,
        loudness_bump_dip: abnormal_hole_bump,
        post_step,
        low_clash,
        tonal_step,
        vocal_overlap,
        beat_phase,
        limiter_activity,
        effect_complexity,
    };

    let raw_j = terms.timing * weights.timing
        + terms.phrase * weights.phrase
        + terms.boundary * weights.boundary
        + terms.rhythm * weights.rhythm
        + terms.tempo_stretch * weights.tempo_stretch
        + abnormal_hole_bump * weights.abnormal_hole_bump
        + terms.post_step * weights.post_step
        + terms.low_clash * weights.low_clash
        + terms.tonal_step * weights.tonal_step
        + terms.vocal_overlap * weights.vocal_overlap
        + terms.beat_phase * weights.beat_phase
        + terms.limiter_activity * weights.limiter_activity
        + terms.effect_complexity * weights.effect_complexity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_V2_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyWeights {
    /// Musical placement (timing + phrase + boundary) from compact analysis.
    pub timing: f64,
    pub phrase: f64,
    pub boundary: f64,
    pub rhythm: f64,
    pub tempo_stretch: f64,
    /// Rendered acoustic constructs (each measured ONCE from true rendered audio).
    pub loudness_path: f64,
    pub loudness_bump_dip: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub tonal_step: f64,
    pub vocal_overlap: f64,
    pub beat_phase: f64,
    pub limiter_activity: f64,
    /// Lightweight penalty for unnecessary DSP primitives.
    pub effect_complexity: f64,
}

impl Default for ProxyWeights {
    fn default() -> Self {
        // Sum = 1.00
        Self {
            timing: 0.08,
            phrase: 0.07,
            boundary: 0.08,
            rhythm: 0.05,
            tempo_stretch: 0.04,
            loudness_path: 0.14,
            loudness_bump_dip: 0.12,
            post_step: 0.06,
            low_clash: 0.10,
            tonal_step: 0.05,
            vocal_overlap: 0.11,
            beat_phase: 0.06,
            limiter_activity: 0.02,
            effect_complexity: 0.02,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyScoreBreakdown {
    pub version: String,
    pub j_proxy: f64,
    pub pair_score_total: f64,
    pub safety_passed: bool,
    pub terms: ProxyTerms,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProxyTerms {
    pub timing: f64,
    pub phrase: f64,
    pub boundary: f64,
    pub rhythm: f64,
    pub tempo_stretch: f64,
    pub loudness_path: f64,
    pub loudness_bump_dip: f64,
    pub post_step: f64,
    pub low_clash: f64,
    pub tonal_step: f64,
    pub vocal_overlap: f64,
    pub beat_phase: f64,
    pub limiter_activity: f64,
    pub effect_complexity: f64,
}

/// Evaluate the frozen proxy objective `J_proxy` (lower is better; 1.0 + penalty on safety fail).
pub fn evaluate_proxy_fitness(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    metrics: &RenderMetrics,
    status: &RenderStatus,
    weights: &ProxyWeights,
) -> ProxyScoreBreakdown {
    let duration = plan.duration.max(1.0);

    // Normalized terms in [0, 1] (0 = ideal, 1 = poor):
    let loudness_path = (f64::from(metrics.rms_path_mae_db) / 6.0).clamp(0.0, 1.0);
    let worst_dev = f64::from(metrics.max_dip_db.abs().max(metrics.max_bump_db.abs()));
    let loudness_bump_dip = (worst_dev / 10.0).clamp(0.0, 1.0);
    let post_step = (f64::from(metrics.post_completion_step_db.abs()) / 6.0).clamp(0.0, 1.0);
    let low_clash = (f64::from(metrics.low_clash_secs) / duration).clamp(0.0, 1.0);
    let tonal_step = (f64::from(metrics.max_band_step_db) / 15.0).clamp(0.0, 1.0);
    let vocal_overlap = (metrics.effective_vocal_overlap_secs / 1.0).clamp(0.0, 1.0);
    let beat_phase = if metrics.beat_phase_pairs_checked > 0 {
        (metrics.beat_phase_error_rms_ms / 80.0).clamp(0.0, 1.0)
    } else {
        0.5 // neutral when beat grid is absent
    };
    let limiter_activity = (f64::from(metrics.limiter_max_reduction_db) / 4.0 * 0.7
        + f64::from(metrics.limiter_active_ratio) * 0.3)
        .clamp(0.0, 1.0);

    // Count active optional DSP primitives (0..3) normalized to [0, 1].
    let active_effects = usize::from(plan.bass_swap.is_some())
        + usize::from(plan.morph.is_some())
        + usize::from(plan.echo.is_some());
    let effect_complexity = active_effects as f64 / 3.0;

    let terms = ProxyTerms {
        timing: pair_score.timing,
        phrase: pair_score.phrase,
        boundary: pair_score.boundary,
        rhythm: pair_score.rhythm,
        tempo_stretch: pair_score.tempo,
        loudness_path,
        loudness_bump_dip,
        post_step,
        low_clash,
        tonal_step,
        vocal_overlap,
        beat_phase,
        limiter_activity,
        effect_complexity,
    };

    let raw_j = terms.timing * weights.timing
        + terms.phrase * weights.phrase
        + terms.boundary * weights.boundary
        + terms.rhythm * weights.rhythm
        + terms.tempo_stretch * weights.tempo_stretch
        + terms.loudness_path * weights.loudness_path
        + terms.loudness_bump_dip * weights.loudness_bump_dip
        + terms.post_step * weights.post_step
        + terms.low_clash * weights.low_clash
        + terms.tonal_step * weights.tonal_step
        + terms.vocal_overlap * weights.vocal_overlap
        + terms.beat_phase * weights.beat_phase
        + terms.limiter_activity * weights.limiter_activity
        + terms.effect_complexity * weights.effect_complexity;

    let safety_passed = *status == RenderStatus::Ok && metrics.safety_passed;
    let j_proxy = if safety_passed {
        raw_j.clamp(0.0, 1.0)
    } else {
        // Hard safety gate rejects candidate from winning.
        2.0 + raw_j.clamp(0.0, 1.0)
    };

    ProxyScoreBreakdown {
        version: FITNESS_VERSION.to_string(),
        j_proxy,
        pair_score_total: pair_score.total,
        safety_passed,
        terms,
    }
}
