//! UUZ §2.5 & §3: Non-Neural Knowledge Distillation (NKD) Feature-Domain Surrogate
//! and Pure-CPU Runtime Student (0 MB neural weights, pure Rust arithmetic / small trees).
//!
//! Offline Teacher: high-budget real 48 kHz stereo rendering evaluated by `J_uuz` (strictly
//! disjoint from external Eval v2 / YAMNet judges and strictly trained on artist-disjoint
//! `tuning` split only).
//! Runtime Student: pure-arithmetic ensemble of shallow depth-3 decision trees +
//! optional ridge linear residual (~2 us/candidate, zero ML runtime dependency).

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use uuz_saa::{ForegroundAnalysis, TrackAnalysis, camelot_relation};

use super::continuity::continuity_features;
use super::fitness::{FITNESS_V7_VERSION, V7_BASE_WEIGHTS};
use crate::reimu::mixer::FadeStyle;
use crate::reimu::renderer::{
    ANALYSIS_VERSION, compute_phrase_alignment, compute_texture_opening_score,
    compute_warp_intervention_cost,
};
use crate::yukari::plan::{CrossfadePlan, PairScore, Ride};

pub const NKD_FEATURE_DIM: usize = 20;
pub const V7_FEATURE_NAMES: [&str; 4] = [
    "intro_loss",
    "outro_loss",
    "phrase_cut",
    "energy_discontinuity",
];
pub const V7_FEATURE_DIM: usize = NKD_FEATURE_DIM + V7_FEATURE_NAMES.len();
pub const V7_MODEL_PATH: &str = "models/uuz_nkd_student_v7.json";

pub fn extract_v7_features(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
) -> [f64; V7_FEATURE_DIM] {
    let mut values = [0.0; V7_FEATURE_DIM];
    values[..NKD_FEATURE_DIM].copy_from_slice(&extract_virtual_features(
        plan,
        pair_score,
        outgoing,
        incoming,
        effective_end,
    ));
    values[NKD_FEATURE_DIM..].copy_from_slice(&continuity_features(plan, outgoing, incoming));
    values
}

pub const NKD_FEATURE_NAMES: [&str; NKD_FEATURE_DIM] = [
    "dur_norm",
    "exit_rem_norm",
    "entry_norm",
    "beat_synced",
    "is_plateau",
    "is_beatmix",
    "is_ringout",
    "has_bass_swap",
    "has_echo",
    "warp_cost",
    "camelot_risk",
    "texture_opening",
    "phrase_align",
    "virtual_lead_clash",
    "virtual_vocal_clash",
    "virtual_perc_clash",
    "virtual_bass_clash",
    "virtual_energy_step",
    "virtual_energy_dip",
    "pair_score_total",
];

/// Extract 20-D purely feature-domain virtual-transformation descriptors (`~2 us`, ZERO PCM render).
pub fn extract_virtual_features(
    plan: &CrossfadePlan,
    pair_score: &PairScore,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
    effective_end: f64,
) -> [f64; NKD_FEATURE_DIM] {
    let dur = plan.duration.max(0.5);
    let dur_norm = (dur / 16.0).clamp(0.0, 2.0);
    let exit_rem_norm = ((effective_end - plan.start_time) / 30.0).clamp(0.0, 2.0);
    let entry_norm = (plan.incoming_start / 20.0).clamp(0.0, 2.0);

    let beat_synced = if plan.beat_synced { 1.0 } else { 0.0 };
    let is_plateau = if matches!(plan.style, FadeStyle::PlateauMix { .. }) {
        1.0
    } else {
        0.0
    };
    let is_beatmix = if matches!(plan.style, FadeStyle::BeatMix(_)) {
        1.0
    } else {
        0.0
    };
    let is_ringout = if matches!(plan.style, FadeStyle::RingOut { .. }) {
        1.0
    } else {
        0.0
    };
    let has_bass_swap = if plan.bass_swap.is_some() { 1.0 } else { 0.0 };
    let has_echo = if plan.echo.is_some() { 1.0 } else { 0.0 };

    let warp_cost = f64::from(compute_warp_intervention_cost(plan));
    let camelot = camelot_relation(outgoing.key.as_ref(), incoming.key.as_ref());
    let camelot_risk = camelot.clash_risk() * ((dur - 3.0) / 10.0).clamp(0.0, 1.0);
    let texture_opening = f64::from(compute_texture_opening_score(plan, outgoing, incoming));
    let phrase_align = f64::from(compute_phrase_alignment(plan, outgoing, incoming));

    // Feature-domain virtual overlap trajectory (8 sample points, zero PCM rendering):
    let a_ride = plan.outgoing_ride();
    let b_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
        from: plan.incoming_start,
        to: plan.incoming_start + plan.incoming_span(),
        start: plan.incoming_rate,
        rate: 1.0,
    });

    let energy_at = |track: &TrackAnalysis, t: f64| -> f64 {
        let eps = &track.energy.energy_per_second;
        if eps.is_empty() || t < 0.0 {
            return 0.0;
        }
        let idx = (t.floor() as usize).min(eps.len() - 1);
        f64::from(eps[idx]).clamp(0.0, 1.0)
    };

    const K: usize = 8;
    let mut lead_clash = 0.0;
    let mut vocal_clash = 0.0;
    let mut perc_clash = 0.0;
    let mut bass_clash = 0.0;

    let pre_e = energy_at(outgoing, (plan.start_time - 1.5).max(0.0));
    let post_e = energy_at(incoming, plan.incoming_start + plan.incoming_span() + 1.0);
    let energy_step = (post_e - pre_e).abs().clamp(0.0, 1.0);
    let mut max_dip = 0.0f64;

    let bass_swap_atten = if plan.bass_swap.is_some() { 0.38 } else { 1.0 };

    for i in 0..K {
        let p = (i as f64 + 0.5) / K as f64;
        let tau = p * dur;
        let ta = Ride::source_after(a_ride.as_ref(), plan.start_time, tau);
        let tb = Ride::source_after(b_ride.as_ref(), plan.incoming_start, tau);

        let angle = p * std::f64::consts::FRAC_PI_2;
        let og = angle.cos();
        let ig = angle.sin();

        let ea = energy_at(outgoing, ta);
        let eb = energy_at(incoming, tb);
        let combined_e = (ea * ea * og * og + eb * eb * ig * ig).sqrt();
        let min_end = pre_e.min(post_e);
        if min_end > 0.05 {
            max_dip = max_dip.max((min_end - combined_e).max(0.0));
        }

        if let (Some(fa), Some(fb)) = (outgoing.foreground.as_ref(), incoming.foreground.as_ref()) {
            let la = f64::from(ForegroundAnalysis::value_at(
                &fa.lead_salience,
                fa.window_duration,
                ta,
            ));
            let lb = f64::from(ForegroundAnalysis::value_at(
                &fb.lead_salience,
                fb.window_duration,
                tb,
            ));
            let va = f64::from(ForegroundAnalysis::value_at(
                &fa.vocal_likelihood,
                fa.window_duration,
                ta,
            ));
            let vb = f64::from(ForegroundAnalysis::value_at(
                &fb.vocal_likelihood,
                fb.window_duration,
                tb,
            ));
            let pa = f64::from(ForegroundAnalysis::value_at(
                &fa.percussive_ratio,
                fa.window_duration,
                ta,
            ));
            let pb = f64::from(ForegroundAnalysis::value_at(
                &fb.percussive_ratio,
                fb.window_duration,
                tb,
            ));
            let ba = f64::from(ForegroundAnalysis::value_at(
                &fa.bass_ratio,
                fa.window_duration,
                ta,
            ));
            let bb = f64::from(ForegroundAnalysis::value_at(
                &fb.bass_ratio,
                fb.window_duration,
                tb,
            ));
            lead_clash += (la * og).min(lb * ig);
            vocal_clash += (va * og).min(vb * ig);
            perc_clash += (pa * og).min(pb * ig);
            bass_clash += (ba * og).min(bb * ig) * bass_swap_atten;
        }
    }

    let inv_k = 1.0 / K as f64;
    [
        dur_norm,
        exit_rem_norm,
        entry_norm,
        beat_synced,
        is_plateau,
        is_beatmix,
        is_ringout,
        has_bass_swap,
        has_echo,
        warp_cost,
        camelot_risk,
        texture_opening,
        phrase_align,
        (lead_clash * inv_k).clamp(0.0, 1.0),
        (vocal_clash * inv_k).clamp(0.0, 1.0),
        (perc_clash * inv_k).clamp(0.0, 1.0),
        (bass_clash * inv_k).clamp(0.0, 1.0),
        energy_step,
        max_dip.clamp(0.0, 1.0),
        pair_score.total.clamp(0.0, 1.0),
    ]
}

// ─── Non-Neural Distilled Student Model (Pure Rust Arithmetic Trees + Ridge) ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NkdTreeNode {
    /// Zero-based feature index, or `-1` for a leaf node.
    pub feature: i32,
    pub threshold: f64,
    pub value: f64,
    pub left: usize,
    pub right: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NkdTree {
    pub nodes: Vec<NkdTreeNode>,
}

impl NkdTree {
    #[inline]
    pub fn predict(&self, x: &[f64]) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut idx = 0usize;
        for _ in 0..16 {
            let node = &self.nodes[idx];
            if node.feature < 0 || (node.feature as usize) >= x.len() {
                return node.value;
            }
            idx = if x[node.feature as usize] <= node.threshold {
                node.left
            } else {
                node.right
            };
            if idx >= self.nodes.len() {
                return node.value;
            }
        }
        self.nodes[idx].value
    }
}

/// Pure-CPU Non-Neural Distilled Student (0 neural weights).
/// Combines a shallow GBDT tree ensemble + Ridge linear predictor distilled offline
/// strictly on artist-disjoint `tuning` pairs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NkdStudentModel {
    pub version: String,
    pub train_split: String,
    #[serde(default)]
    pub fitness_version: String,
    #[serde(default)]
    pub analysis_version: String,
    #[serde(default)]
    pub feature_names: Vec<String>,
    #[serde(default = "default_v7_objective_weights")]
    pub objective_weights: [f64; 5],
    #[serde(default)]
    pub training_strategy: String,
    pub base_score: f64,
    pub learning_rate: f64,
    pub trees: Vec<NkdTree>,
    pub linear_bias: f64,
    pub linear_weights: Vec<f64>,
    pub feature_mean: Vec<f64>,
    pub feature_std: Vec<f64>,
    /// Blend weight in `[0, 1]`: `w * tree_pred + (1 - w) * linear_pred`.
    pub blend_tree_weight: f64,
}

fn default_v7_objective_weights() -> [f64; 5] {
    V7_BASE_WEIGHTS
}

impl Default for NkdStudentModel {
    /// Musically informed zero-training fallback prior when no distilled JSON file is present.
    fn default() -> Self {
        let mut w = vec![0.0; NKD_FEATURE_DIM];
        w[3] = -0.05; // beat_synced
        w[7] = -0.03; // has_bass_swap
        w[9] = 0.08; // warp_cost
        w[10] = 0.09; // camelot_risk
        w[11] = -0.10; // texture_opening
        w[12] = -0.06; // phrase_align
        w[13] = 0.14; // virtual_lead_clash
        w[14] = 0.10; // virtual_vocal_clash
        w[15] = 0.08; // virtual_perc_clash
        w[16] = 0.10; // virtual_bass_clash
        w[17] = 0.10; // virtual_energy_step
        w[18] = 0.14; // virtual_energy_dip
        w[19] = 0.12; // pair_score_total
        Self {
            version: "uuz_nkd_prior_v0".to_string(),
            train_split: "none".to_string(),
            fitness_version: String::new(),
            analysis_version: String::new(),
            feature_names: Vec::new(),
            objective_weights: V7_BASE_WEIGHTS,
            training_strategy: String::new(),
            base_score: 0.25,
            learning_rate: 0.1,
            trees: Vec::new(),
            linear_bias: 0.25,
            linear_weights: w,
            feature_mean: vec![0.0; NKD_FEATURE_DIM],
            feature_std: vec![1.0; NKD_FEATURE_DIM],
            blend_tree_weight: 0.0,
        }
    }
}

impl NkdStudentModel {
    /// Explicit paths and v7 runs must never silently switch to a different teacher.
    pub fn for_run(path: Option<&Path>, v7: bool) -> Result<Self> {
        if !v7 && path.is_none() {
            return Ok(Self::load_or_default(Path::new(
                "models/uuz_nkd_student.json",
            )));
        }
        let path = path.unwrap_or_else(|| Path::new(V7_MODEL_PATH));
        // Outside the workspace root, use the same checked-in student from the binary.
        let model = if path == Path::new(V7_MODEL_PATH) && !path.exists() {
            serde_json::from_str(include_str!("../../models/uuz_nkd_student_v7.json"))?
        } else {
            Self::load(path).with_context(|| format!("read NKD model {}", path.display()))?
        };
        let dim = if v7 { V7_FEATURE_DIM } else { NKD_FEATURE_DIM };
        ensure!(
            model.linear_weights.len() == dim
                && model.feature_mean.len() == dim
                && model.feature_std.len() == dim
                && model.feature_std.iter().all(|v| *v > 0.0),
            "expected {dim} NKD features and positive scales"
        );
        if v7 {
            let weights = model.objective_weights;
            ensure!(
                model.fitness_version == FITNESS_V7_VERSION
                    && model.analysis_version == ANALYSIS_VERSION
                    && model.train_split == "tuning"
                    && model
                        .feature_names
                        .iter()
                        .map(String::as_str)
                        .eq(NKD_FEATURE_NAMES.into_iter().chain(V7_FEATURE_NAMES)),
                "v7 requires a matching tuning-only student for {ANALYSIS_VERSION} with ordered features"
            );
            ensure!(
                weights.iter().all(|w| w.is_finite() && *w >= 0.0)
                    && (weights.iter().sum::<f64>() - 1.0).abs() <= 1e-9
                    && (model.training_strategy != "additive_ridge"
                        || (model.linear_weights[NKD_FEATURE_DIM..]
                            .iter()
                            .zip(&weights[1..])
                            .all(|(learned, exact)| (learned - exact).abs() <= 1e-12)
                            && model.feature_mean[NKD_FEATURE_DIM..]
                                .iter()
                                .all(|mean| mean.abs() <= 1e-12)
                            && model.feature_std[NKD_FEATURE_DIM..]
                                .iter()
                                .all(|std| (*std - 1.0).abs() <= 1e-12))),
                "v7 analytical weights must match exact continuity feature coefficients"
            );
        }
        Ok(model)
    }

    pub fn load_or_default(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .filter(|m| m.linear_weights.len() == NKD_FEATURE_DIM)
            .unwrap_or_default()
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&s)?)
    }

    #[inline]
    pub fn predict(&self, x: &[f64]) -> f64 {
        let mut lin = self.linear_bias;
        for (i, &value) in x.iter().take(self.linear_weights.len()).enumerate() {
            let m = self.feature_mean.get(i).copied().unwrap_or(0.0);
            let s = self.feature_std.get(i).copied().unwrap_or(1.0).max(1e-6);
            lin += self.linear_weights[i] * ((value - m) / s);
        }
        if self.trees.is_empty() || self.blend_tree_weight <= 1e-6 {
            return lin;
        }
        let mut tree_sum = self.base_score;
        for tree in &self.trees {
            tree_sum += self.learning_rate * tree.predict(x);
        }
        let wt = self.blend_tree_weight.clamp(0.0, 1.0);
        wt * tree_sum + (1.0 - wt) * lin
    }
}

/// One row of the offline Teacher-Student NKD distillation dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NkdDatasetRow {
    #[serde(default)]
    pub analysis_version: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub fitness_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_weights: Option<[f64; 5]>,
    pub pair_id: String,
    pub stratum: String,
    pub split: String,
    pub canonical_key: String,
    pub features: Vec<f64>,
    pub teacher_j_uuz: f64,
    pub safety_passed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn students_cannot_be_swapped_between_render_objectives() {
        let v6 = Path::new("models/uuz_nkd_student.json");
        let v7 = Path::new(V7_MODEL_PATH);
        assert!(NkdStudentModel::for_run(Some(v6), true).is_err());
        assert!(NkdStudentModel::for_run(Some(v7), false).is_err());
        let model = NkdStudentModel::for_run(None, true).unwrap();
        let mut x = [0.0; V7_FEATURE_DIM];
        let base = model.predict(&x);
        x[NKD_FEATURE_DIM] = 1.0;
        assert!(model.predict(&x) > base);
    }
}
