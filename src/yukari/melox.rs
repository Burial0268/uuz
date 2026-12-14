//! MeloX-inspired feature-grid exhaustive AutoMix planner (`MeloXGrid`), adapted faithfully from
//! `youshen2/MeloX` (`AutoMixTransitionPlanner.swift`, `AutoMixTransitionScorer.swift`,
//! `AutoMixTransitionOverlapScorer.swift`, `AutoMixTransitionSignalMetrics.swift`,
//! `AutoMixTempoEnvelope.swift`, `AutoMixEqualizerEnvelope.swift`) onto SPlayer's
//! `TrackAnalysis` & `CrossfadePlan`.
//!
//! Represents the industrial paradigm of **exhaustive feature-proxy grid search** over
//! `(outgoing_beats x incoming_beats)` at a fixed bar count (`transition_bars = 4`) with
//! zero real audio rendering feedback during selection (~1 ms CPU, 1 render).

use uuz_saa::TrackAnalysis;

use super::emotion::EmotionalArc;
use super::plan::{
    CrossfadePlan, DEFAULT_OVERLAP_HEADROOM_DB, build_time_based_plan, incoming_gain,
};
use crate::reimu::mixer::{BassSwap, FadeStyle};
use crate::reimu::types::{AutoMixConfig, CrossfadeCurve};
use crate::sakuya::beat_plan::PLACE_STABILITY;
use crate::sakuya::tempo::RATE_RANGE;

/// MeloX `AutoMixTempoEnvelope.contentDuration` exact analytical smoothstep integral:
/// `wall * (start * p + (end - start) * (p^3 - p^4 / 2))`.
fn smoothstep_content_duration(wall: f64, start_rate: f64, end_rate: f64, raw_p: f64) -> f64 {
    let p = raw_p.clamp(0.0, 1.0);
    let s = start_rate.max(0.01);
    let e = end_rate.max(0.01);
    let integral = p.powi(3) - p.powi(4) * 0.5;
    wall.max(0.0) * (s * p + (e - s) * integral)
}

/// MeloX `AutoMixFadeEnvelope.gains(..., curve: .equalPower)` (smoothstep-eased cos/sin).
fn melox_equal_power_gains(raw_p: f64) -> (f64, f64) {
    let p = raw_p.clamp(0.0, 1.0);
    let smoothed = p * p * (3.0 - 2.0 * p);
    let angle = smoothed * std::f64::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

#[derive(Clone, Copy)]
struct BeatCand {
    time: f64,
    index: usize,
}

struct TrackFeatureView<'a> {
    track: &'a TrackAnalysis,
    max_energy: f64,
}

impl<'a> TrackFeatureView<'a> {
    fn new(track: &'a TrackAnalysis) -> Self {
        let max_energy = track
            .energy
            .energy_per_second
            .iter()
            .copied()
            .fold(1e-6_f32, f32::max) as f64;
        Self { track, max_energy }
    }

    fn energy_at(&self, t: f64) -> f64 {
        let eps = &self.track.energy.energy_per_second;
        if eps.is_empty() || t < 0.0 {
            return 0.0;
        }
        let idx = (t.floor() as usize).min(eps.len() - 1);
        (f64::from(eps[idx]) / self.max_energy).clamp(0.0, 1.0)
    }

    fn loudness_db_at(&self, t: f64) -> f64 {
        let e = self.energy_at(t);
        if e <= 1e-6 {
            -90.0
        } else {
            f64::from(self.track.volume.estimated_lufs) + 20.0 * e.log10().clamp(-40.0, 6.0)
        }
    }

    fn mean_energy(&self, start: f64, dur: f64) -> f64 {
        let n = ((dur / 0.1).round() as usize).max(1);
        let mut sum = 0.0;
        for i in 0..=n {
            let t = start + (i as f64) * dur / (n as f64);
            sum += self.energy_at(t);
        }
        sum / (n + 1) as f64
    }

    /// Low/mid/high normalized spectral ratios matching MeloX `AutoMixSpectralProfile`.
    fn spectral_profile_at(&self, t: f64, is_outgoing: bool) -> (f64, f64, f64) {
        let dur = f64::from(self.track.duration).max(1.0);
        let bands = if is_outgoing {
            self.track
                .outro
                .as_ref()
                .map(|o| (&o.multiband_energy, (dur - 30.0).max(0.0), 30.0_f64))
        } else {
            self.track
                .intro
                .as_ref()
                .and_then(|i| i.multiband_energy.as_ref())
                .map(|mb| (mb, 0.0_f64, 30.0_f64))
        };
        if let Some((mb, win_start, win_len)) = bands {
            let len = mb.low.len().min(mb.mid.len()).min(mb.high.len());
            if len > 0 {
                let frac = ((t - win_start) / win_len).clamp(0.0, 0.9999);
                let idx = (frac * len as f64) as usize;
                let lo = f64::from(mb.low[idx]).max(0.0);
                let mi = f64::from(mb.mid[idx]).max(0.0);
                let hi = f64::from(mb.high[idx]).max(0.0);
                let tot = (lo + mi + hi).max(1e-6);
                return (lo / tot, mi / tot, hi / tot);
            }
        }
        // Fallback to track spectral fingerprint split into 3 coarse bands.
        let fp = &self.track.fingerprint.bands;
        if fp.len() >= 3 {
            let n = fp.len();
            let lo: f64 = fp[..n / 3].iter().map(|&v| f64::from(v).max(0.0)).sum();
            let mi: f64 = fp[n / 3..(2 * n) / 3]
                .iter()
                .map(|&v| f64::from(v).max(0.0))
                .sum();
            let hi: f64 = fp[(2 * n) / 3..]
                .iter()
                .map(|&v| f64::from(v).max(0.0))
                .sum();
            let tot = (lo + mi + hi).max(1e-6);
            return (lo / tot, mi / tot, hi / tot);
        }
        (0.33, 0.34, 0.33)
    }

    /// Boundary novelty approximation from section edges + local energy contrast (MeloX `boundaryStrength`).
    fn boundary_strength(&self, time: f64) -> f64 {
        let mut novelty = 0.0_f64;
        if let Some(secs) = self.track.sections.as_ref() {
            for s in &secs.sections {
                for edge in [f64::from(s.start), f64::from(s.end)] {
                    let dist = (edge - time).abs();
                    if dist <= 0.8 {
                        let score = (1.0 - dist / 0.8) * f64::from(s.confidence).clamp(0.4, 1.0);
                        novelty = novelty.max(score);
                    }
                }
            }
        }
        let before = self.mean_energy((time - 1.5).max(0.0), 1.5);
        let after = self.mean_energy(time, 1.5);
        (novelty * 0.75 + (after - before).abs() * 0.25).min(1.0)
    }

    fn outgoing_contour_penalty(&self, time: f64) -> f64 {
        let before = self.mean_energy((time - 2.0).max(0.0), 2.0);
        let after = self.mean_energy(time, 2.0);
        (after - before).clamp(0.0, 1.0)
    }

    fn incoming_contour_penalty(&self, time: f64) -> f64 {
        let opening = self.mean_energy(time, 1.5);
        let following = self.mean_energy(time + 2.0, 1.5);
        (opening - following).clamp(0.0, 1.0)
    }
}

fn phrase_penalty(beat_index: usize) -> f64 {
    let rem = beat_index % 16;
    rem.min(16 - rem) as f64 / 8.0
}

#[allow(clippy::too_many_arguments)]
fn overlap_penalty(
    out_start: f64,
    in_start: f64,
    dur: f64,
    out_end_rate: f64,
    in_start_rate: f64,
    out_view: &TrackFeatureView<'_>,
    in_view: &TrackFeatureView<'_>,
) -> f64 {
    const SAMPLES: usize = 16;
    let out_ref = out_view.mean_energy(out_start, 1.0);
    let in_end_time = in_start + smoothstep_content_duration(dur, in_start_rate, 1.0, 1.0);
    let in_ref = in_view.mean_energy((in_end_time - 1.0).max(in_start), 1.0);

    let mut continuity = 0.0;
    let mut low_crowd = 0.0;
    let mut mid_crowd = 0.0;
    let mut spec_mismatch = 0.0;
    let mut loud_mismatch = 0.0;

    for i in 0..=SAMPLES {
        let p = i as f64 / SAMPLES as f64;
        let t_out = out_start + smoothstep_content_duration(dur, 1.0, out_end_rate, p);
        let t_in = in_start + smoothstep_content_duration(dur, in_start_rate, 1.0, p);
        let (og, ig) = melox_equal_power_gains(p);
        let oe = out_view.energy_at(t_out);
        let ie = in_view.energy_at(t_in);

        // MeloX linear energy ramp expectation (note: mirrors the linear-RMS assumption analyzed in Discovery 1).
        let combined = oe * og + ie * ig;
        let expected = out_ref + (in_ref - out_ref) * p;
        continuity += (combined - expected).abs().min(1.0);

        let (ol, om, oh) = out_view.spectral_profile_at(t_out, true);
        let (il, im, ih) = in_view.spectral_profile_at(t_in, false);
        let overlap_gain = og.min(ig);

        low_crowd += (ol * og).min(il * ig);
        let out_mid_pres = (om - 0.3).max(0.0) * oe;
        let in_mid_pres = (im - 0.3).max(0.0) * ie;
        mid_crowd += (out_mid_pres * og).min(in_mid_pres * ig);
        spec_mismatch += ((ol - il).abs() + (om - im).abs() + (oh - ih).abs()) * overlap_gain;

        let lo_db = out_view.loudness_db_at(t_out);
        let li_db = in_view.loudness_db_at(t_in);
        if lo_db.is_finite() && li_db.is_finite() {
            loud_mismatch += ((lo_db - li_db).abs() / 18.0).min(1.0) * overlap_gain;
        }
    }

    let div = (SAMPLES + 1) as f64;
    (continuity / div * 0.36
        + low_crowd / div * 0.22
        + mid_crowd / div * 0.17
        + spec_mismatch / div * 0.10
        + loud_mismatch / div * 0.15)
        .min(1.0)
}

/// Plan a transition using MeloX's exhaustive feature-proxy beat-grid search (`transition_bars = 4`,
/// bidirectional smoothstep tempo envelope, 8-term `AutoMixTransitionScorer`, and `0.24..0.76` bass swap).
pub fn plan_melox_grid(
    config: &AutoMixConfig,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> CrossfadePlan {
    let out_dur = f64::from(outgoing.duration);
    let in_dur = f64::from(incoming.duration);
    let effective_end = (out_dur - f64::from(outgoing.energy.trailing_silence).max(0.0)).max(1.0);

    let Some(a_grid) = outgoing
        .bpm
        .as_ref()
        .and_then(|b| b.tail.as_ref())
        .filter(|g| g.period > 0.0 && g.stability >= PLACE_STABILITY && !g.beats.is_empty())
    else {
        return build_time_based_plan(config, out_dur);
    };
    let Some(b_grid) = incoming
        .bpm
        .as_ref()
        .and_then(|b| b.head.as_ref())
        .filter(|g| g.period > 0.0 && g.stability >= PLACE_STABILITY && !g.beats.is_empty())
    else {
        return build_time_based_plan(config, out_dur);
    };

    let out_bpm = 60.0 / f64::from(a_grid.period);
    let in_bpm = 60.0 / f64::from(b_grid.period);

    // MeloX tempoRates: fold incoming BPM to nearest of {bpm/2, bpm, bpm*2}; match if within +/-8%.
    let aligned_in_bpm = [in_bpm * 0.5, in_bpm, in_bpm * 2.0]
        .into_iter()
        .min_by(|x, y| (x - out_bpm).abs().total_cmp(&(y - out_bpm).abs()))
        .unwrap_or(in_bpm);

    let raw_in_start_rate = out_bpm / aligned_in_bpm;
    let max_adj = (*RATE_RANGE.end() - 1.0) * 100.0; // 8%
    let (out_end_rate, in_start_rate, beat_synced) =
        if config.bpm_match && (raw_in_start_rate - 1.0).abs() * 100.0 <= max_adj {
            let oe = (aligned_in_bpm / out_bpm).clamp(*RATE_RANGE.start(), *RATE_RANGE.end());
            let is = raw_in_start_rate.clamp(*RATE_RANGE.start(), *RATE_RANGE.end());
            (oe, is, true)
        } else {
            (1.0, 1.0, false)
        };

    // MeloX default transitionBars = 4 (16 beats), tailCutBars = 0 on sounding end.
    const TRANSITION_BARS: f64 = 4.0;
    let out_spb = 60.0 / out_bpm;
    let in_spb = 60.0 / aligned_in_bpm;
    let requested_dur = (TRANSITION_BARS * 4.0) * 0.5 * (out_spb + in_spb);
    let avg_out_rate = 0.5 * (1.0 + out_end_rate);
    let avg_in_rate = 0.5 * (in_start_rate + 1.0);
    let max_dur = ((effective_end - 0.5) / avg_out_rate.max(0.01))
        .max(0.0)
        .min(((in_dur - 0.5) / avg_in_rate.max(0.01)).max(0.0))
        .min(32.0);
    let dur = requested_dur.clamp(3.0, max_dur.max(3.0));
    if dur < 1.0 || dur > max_dur {
        return build_time_based_plan(config, out_dur);
    }

    let out_content_dur = smoothstep_content_duration(dur, 1.0, out_end_rate, 1.0);
    let in_content_dur = smoothstep_content_duration(dur, in_start_rate, 1.0, 1.0);
    let latest_out = effective_end - out_content_dur;
    let latest_in = (in_dur * 0.25)
        .min(48.0)
        .min(in_dur - in_content_dur - 0.25);
    if latest_out <= 0.0 || latest_in < 0.0 {
        return build_time_based_plan(config, out_dur);
    }

    let earliest_out = (out_dur * 0.52)
        .max(latest_out - (dur * 2.0).max(24.0))
        .max(f64::from(*a_grid.beats.first().unwrap_or(&0.0)));

    let mut out_cands: Vec<BeatCand> = a_grid
        .beats
        .iter()
        .enumerate()
        .map(|(i, &t)| BeatCand {
            time: f64::from(t),
            index: i,
        })
        .filter(|c| c.time >= earliest_out && c.time <= latest_out + 0.08)
        .collect();
    if out_cands.is_empty() {
        out_cands = a_grid
            .beats
            .iter()
            .enumerate()
            .map(|(i, &t)| BeatCand {
                time: f64::from(t),
                index: i,
            })
            .filter(|c| c.time <= latest_out + 0.08)
            .rev()
            .take(48)
            .collect();
        out_cands.reverse();
    }
    if out_cands.len() > 48 {
        let step = (out_cands.len() / 48).max(1);
        out_cands = out_cands.into_iter().step_by(step).take(48).collect();
    }

    let mut in_cands: Vec<BeatCand> = b_grid
        .beats
        .iter()
        .enumerate()
        .map(|(i, &t)| BeatCand {
            time: f64::from(t),
            index: i,
        })
        .filter(|c| c.time >= 0.0 && c.time <= latest_in + 0.08)
        .collect();
    if in_cands.is_empty() {
        in_cands.push(BeatCand {
            time: 0.0,
            index: 0,
        });
    }
    if in_cands.len() > 48 {
        let step = (in_cands.len() / 48).max(1);
        in_cands = in_cands.into_iter().step_by(step).take(48).collect();
    }
    if out_cands.is_empty() {
        return build_time_based_plan(config, out_dur);
    }

    let out_view = TrackFeatureView::new(outgoing);
    let in_view = TrackFeatureView::new(incoming);
    let tempo_penalty = ((in_start_rate - 1.0).abs() / 0.08).min(1.0);

    let mut best: Option<(f64, f64, f64)> = None;
    for oc in &out_cands {
        let out_boundary = out_view.boundary_strength(oc.time);
        let out_contour = out_view.outgoing_contour_penalty(oc.time);
        let quiet_out = (0.12 - out_view.mean_energy(oc.time, 1.5)).max(0.0) / 0.12;
        let timing = ((oc.time - latest_out).abs() / (dur * 1.75).max(12.0)).min(1.0);
        let out_phrase = phrase_penalty(oc.index);

        for ic in &in_cands {
            let phrase = 0.5 * (out_phrase + phrase_penalty(ic.index));
            let boundary = 1.0 - 0.5 * (out_boundary + in_view.boundary_strength(ic.time));
            let contour = 0.5 * (out_contour + in_view.incoming_contour_penalty(ic.time));
            let quiet_in = (0.20 - in_view.mean_energy(ic.time, 1.5)).max(0.0) / 0.20;
            let overlap = overlap_penalty(
                oc.time,
                ic.time,
                dur,
                out_end_rate,
                in_start_rate,
                &out_view,
                &in_view,
            );
            // Exact MeloX AutoMixTransitionScorer weights (sum = 1.00):
            let total = timing * 0.25
                + phrase * 0.08
                + boundary * 0.19
                + contour * 0.13
                + quiet_in * 0.09
                + quiet_out * 0.05
                + overlap * 0.17
                + tempo_penalty * 0.04;

            if best.is_none_or(|(bs, _, _)| total < bs) {
                best = Some((total, oc.time, ic.time));
            }
        }
    }

    let Some((_, raw_out_start, raw_in_start)) = best else {
        return build_time_based_plan(config, out_dur);
    };

    // Guard exact source bounds against SPlayer's linear-ride accounting.
    let out_start = raw_out_start.clamp(0.0, (effective_end - out_content_dur).max(0.0));
    let in_start = raw_in_start.clamp(0.0, (in_dur - in_content_dur - 0.25).max(0.0));
    let inc_gain = incoming_gain(config, 1.0, Some(outgoing), Some(incoming));

    CrossfadePlan {
        start_time: out_start,
        duration: dur,
        incoming_gain_adjustment: inc_gain,
        overlap_headroom_db: DEFAULT_OVERLAP_HEADROOM_DB,
        curve: CrossfadeCurve::EqualPower,
        in_shape: 1.0,
        out_shape: 1.0,
        arc: EmotionalArc::Neutral,
        section_cue: None,
        outgoing_rate: out_end_rate,
        tempo_ramp: ((out_end_rate - 1.0).abs() > 1e-6)
            .then_some((out_start, (out_start + out_content_dur).min(out_dur))),
        incoming_rate: in_start_rate,
        beat_synced,
        // MeloX AutoMixEqualizerEnvelope: smoothstep((p - 0.24) / 0.52) -> low -12 dB bass swap.
        bass_swap: Some(BassSwap {
            start: 0.24,
            end: 0.76,
        }),
        morph: None,
        echo: None,
        style: FadeStyle::Blend,
        incoming_start: in_start,
    }
}
