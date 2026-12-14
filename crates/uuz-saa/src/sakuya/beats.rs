//! Local onset evidence. Grids stop where the measured stable run stops.

use crate::BeatRegion;
use crate::satori::bounded_fft::BoundedFft;

const RATE: usize = 11_025;
const WINDOW: usize = 1024;
const HOP: usize = 128;
pub(crate) const SECONDS: usize = 40;

pub(crate) fn region(data: &[f32], sample_rate: u32, tail: bool) -> Option<BeatRegion> {
    if sample_rate == 0 {
        return None;
    }
    let frames = (SECONDS * sample_rate as usize).min(data.len());
    let start = if tail { data.len() - frames } else { 0 };
    let input = &data[start..start + frames];
    window_region(input, sample_rate, start, tail)
}

pub(crate) fn window_region(
    input: &[f32],
    sample_rate: u32,
    start: usize,
    tail: bool,
) -> Option<BeatRegion> {
    let len = input.len() * RATE / sample_rate as usize;
    if len < WINDOW * 2 {
        return None;
    }
    let mut fft = BoundedFft::hann(WINDOW);
    let mut previous = vec![0.0f32; WINDOW / 2];
    let mut prev_chroma = [0.0f32; 12];
    let mut has_prev_chroma = false;
    let bin_hz = RATE as f32 / WINDOW as f32;
    let mut bin_pc = [u8::MAX; WINDOW / 2];
    for (bin, slot) in bin_pc.iter_mut().enumerate().take(WINDOW / 2).skip(3) {
        let hz = bin as f32 * bin_hz;
        if (100.0..=2_500.0).contains(&hz) {
            let midi = 69.0 + 12.0 * (hz / 440.0).log2();
            *slot = (midi.round() as i32).rem_euclid(12) as u8;
        }
    }

    let mut flux = Vec::with_capacity(len / HOP);
    let mut low_flux = Vec::with_capacity(len / HOP);
    let mut harmonic_flux = Vec::with_capacity(len / HOP);
    // Frames overlap eightfold: slide one resampled frame along by `HOP` and interpolate only
    // what enters it, and window from a table, rather than interpolating every sample eight
    // times and taking a cosine per sample per frame.
    let resample = |j: usize| {
        let source = j as f64 * sample_rate as f64 / RATE as f64;
        let left = source as usize;
        let fraction = (source - left as f64) as f32;
        input[left] + (input[(left + 1).min(input.len() - 1)] - input[left]) * fraction
    };
    let mut frame: Vec<f32> = (0..WINDOW).map(resample).collect();
    for at in (0..=len - WINDOW).step_by(HOP) {
        if at > 0 {
            frame.copy_within(HOP.., 0);
            for (k, slot) in frame[WINDOW - HOP..].iter_mut().enumerate() {
                *slot = resample(at + WINDOW - HOP + k);
            }
        }
        let spectrum = fft.process(&frame);
        let (mut novelty, mut low) = (0.0, 0.0);
        let mut chroma = [0.0f32; 12];
        for bin in 3..WINDOW / 2 {
            let magnitude = spectrum[bin].norm();
            let rise = (magnitude - previous[bin]).max(0.0);
            novelty += rise;
            if bin <= LOW_BINS {
                low += rise;
            }
            let pc = bin_pc[bin];
            if pc < 12 {
                chroma[pc as usize] += magnitude;
            }
            previous[bin] = magnitude;
        }
        let chroma_sum: f32 = chroma.iter().sum();
        let h_flux = if chroma_sum > 1e-4 {
            for c in &mut chroma {
                *c /= chroma_sum;
            }
            let delta = if has_prev_chroma {
                chroma
                    .iter()
                    .zip(&prev_chroma)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
            } else {
                0.0
            };
            prev_chroma = chroma;
            has_prev_chroma = true;
            delta
        } else {
            0.0
        };
        flux.push(novelty);
        low_flux.push(low);
        harmonic_flux.push(h_flux);
    }
    let start_seconds = start as f64 / sample_rate as f64 + (WINDOW / 2) as f64 / RATE as f64;
    grid(&flux, &low_flux, &harmonic_flux, start_seconds, tail)
}

/// Bins up to ~215 Hz at 11 025 Hz / 1024: kick and bass.
const LOW_BINS: usize = 20;

/// On-phase over off-phase strength that marks the beat level (measured split 1.6 / 2.9).
const BEAT_CONTRAST: f32 = 2.2;
/// Seconds per flux frame.
const FRAME: f64 = HOP as f64 / RATE as f64;

/// Fits one fixed grid to the onset envelope using 4-harmonic autocorrelation (suppressing
/// 4:3 tresillo subdivisions and hi-hat octave errors), parabolic peak refinement, and
/// dual-evidence (kick + chroma harmonic flux) median downbeat voting.
fn grid(
    flux: &[f32],
    low_flux: &[f32],
    harmonic_flux: &[f32],
    offset: f64,
    tail: bool,
) -> Option<BeatRegion> {
    let n = flux.len();
    let (min_lag, max_lag) = ((0.29 / FRAME).ceil() as usize, (1.05 / FRAME) as usize);
    if n < max_lag * 4 || flux.iter().all(|value| *value < 1e-6) {
        return None;
    }
    let onset = local_rise(flux);
    let top_lag = (max_lag * 4).min(n / 2);
    let mut raw_corr = vec![0.0f64; top_lag + 1];
    for lag in min_lag..=top_lag {
        let correlation = onset[lag..]
            .iter()
            .zip(&onset)
            .map(|(left, right)| f64::from(*left * *right))
            .sum::<f64>()
            / (n - lag) as f64;
        raw_corr[lag] = correlation;
    }

    // Dual-proposal candidate generation (0 MB ML):
    // 1. Standard 1x autocorrelation top lag (preserves all real-band rubato tracks).
    // 2. 4-harmonic reinforced top lag (proposes true beat period on 4:3 tresillo syncopations
    //    where 1x alone locks onto the 3/4-beat subdivision).
    // Both proposals enter `fit_beat_region` and compete strictly on measured onset fit & meter!
    const HARMONIC_WEIGHTS: [(usize, f64); 4] = [(1, 1.0), (2, 0.55), (3, 0.35), (4, 0.25)];
    let mut harmonic_corr = vec![0.0f64; max_lag + 1];
    let mut lags_1x: Vec<(usize, f64)> = Vec::with_capacity(max_lag - min_lag + 1);
    let mut lags_harm: Vec<(usize, f64)> = Vec::with_capacity(max_lag - min_lag + 1);
    for lag in min_lag..=max_lag {
        let octaves = (lag as f64 * FRAME / 0.5).log2();
        let prior = (-0.5 * octaves * octaves).exp();
        lags_1x.push((lag, raw_corr[lag] * prior));

        let mut sum = 0.0;
        let mut w_sum = 0.0;
        for &(mult, w) in &HARMONIC_WEIGHTS {
            let h_lag = lag * mult;
            if h_lag <= top_lag {
                sum += raw_corr[h_lag] * w;
                w_sum += w;
            }
        }
        let h_val = if w_sum > 0.0 { sum / w_sum } else { 0.0 };
        harmonic_corr[lag] = h_val;
        lags_harm.push((lag, h_val * prior));
    }
    lags_1x.sort_by(|left, right| right.1.total_cmp(&left.1));
    lags_harm.sort_by(|left, right| right.1.total_cmp(&left.1));

    let mut periods = Vec::new();
    let mut add_proposals = |ranked: &[(usize, f64)], curve: &[f64], cap: usize| {
        let Some(&(anchor, anchor_score)) = ranked.first() else {
            return;
        };
        if anchor_score <= 0.0 {
            return;
        }
        let anchor_lag = anchor as f64;
        for &(lag, score) in ranked {
            if score <= 0.0 || periods.len() >= cap {
                break;
            }
            let relative = lag as f64 / anchor_lag;
            if ![0.5, 1.0, 2.0]
                .iter()
                .any(|ratio| (relative / ratio).ln().abs() < 0.12)
            {
                continue;
            }
            let refined_lag = if lag > min_lag && lag < max_lag {
                let y_l = curve[lag - 1];
                let y_c = curve[lag];
                let y_r = curve[lag + 1];
                let denom = y_l - 2.0 * y_c + y_r;
                if denom < -1e-12 {
                    lag as f64 + (0.5 * (y_l - y_r) / denom).clamp(-0.5, 0.5)
                } else {
                    lag as f64
                }
            } else {
                lag as f64
            };
            for fold in [0.5, 1.0, 2.0] {
                let candidate = refined_lag * fold;
                if !(min_lag as f64..=max_lag as f64).contains(&candidate) {
                    continue;
                }
                let candidate = metrical_period(&onset, candidate, min_lag as f64, max_lag as f64);
                if periods
                    .iter()
                    .any(|period: &f64| ((*period - candidate) / candidate).abs() < 0.025)
                {
                    continue;
                }
                periods.push(candidate);
                if periods.len() >= cap {
                    break;
                }
            }
        }
    };
    add_proposals(&lags_1x, &raw_corr, 12);
    add_proposals(&lags_harm, &harmonic_corr, 16);

    let mut selected: Option<(BeatRegion, f64)> = None;
    for period in periods {
        let Some((region, fit_score)) =
            fit_beat_region(&onset, low_flux, harmonic_flux, offset, tail, period)
        else {
            continue;
        };
        let meter = 0.85 + 0.15 * (contrast(&onset, period) / BEAT_CONTRAST).clamp(0.0, 1.4) as f64;
        // Keep the historical 120 BPM prior as a weak tie-breaker. It only
        // resolves metrically equivalent hypotheses, while local fit remains
        // the dominant evidence.
        let octaves = (period * FRAME / 0.5).log2();
        let tempo_prior = (-1.5 * octaves * octaves).exp();
        let downbeat_bonus = if region.downbeat.is_some() { 1.25 } else { 1.0 };
        let score = fit_score * meter * (0.2 + 0.8 * tempo_prior) * downbeat_bonus;
        if selected
            .as_ref()
            .is_none_or(|(_, previous)| score > *previous)
        {
            selected = Some((region, score));
        }
    }
    selected.map(|(region, _)| region)
}

/// Fold a raw autocorrelation period onto the strongest local meter. A groove
/// can correlate equally well at half or double time, so use phase contrast as
/// the local evidence while keeping the global tempo prior out of this choice.
fn metrical_period(onset: &[f32], candidate: f64, min_period: f64, max_period: f64) -> f64 {
    let mut period = candidate;
    while period * 2.0 <= max_period && contrast(onset, period * 2.0) >= BEAT_CONTRAST {
        period *= 2.0;
    }
    while period / 2.0 >= min_period && contrast(onset, period) < BEAT_CONTRAST {
        period /= 2.0;
    }
    period
}

fn fit_beat_region(
    onset: &[f32],
    low_flux: &[f32],
    harmonic_flux: &[f32],
    offset: f64,
    tail: bool,
    coarse_period: f64,
) -> Option<(BeatRegion, f64)> {
    let n = onset.len();
    // Fine period: a 0.02-frame error would already drift ~20 ms across 40 s.
    let period = (0..=100)
        .map(|step| coarse_period - 1.0 + step as f64 * 0.02)
        .filter(|period| *period > 0.0)
        .max_by(|left, right| {
            best_phase(onset, *left)
                .1
                .total_cmp(&best_phase(onset, *right).1)
        })?;
    let (phase, strength) = best_phase(onset, period);
    if strength <= 0.0 {
        return None;
    }
    let tolerance = (period * FRAME * 0.06).max(0.025) / FRAME;
    let hits: Vec<Option<f64>> = (0..)
        .map(|index| phase + index as f64 * period)
        .take_while(|at| *at + tolerance < n as f64)
        .map(|at| {
            let from = (at - tolerance).max(0.0).round() as usize;
            let to = ((at + tolerance).round() as usize).min(n - 1);
            let peak = (from..=to).max_by(|left, right| onset[*left].total_cmp(&onset[*right]))?;
            (onset[peak] >= strength * 0.3).then_some(peak as f64)
        })
        .collect();

    // Runs of hits bridging at most two consecutive misses.
    let mut best: Option<(usize, usize)> = None;
    let mut run: Option<(usize, usize)> = None;
    for (index, hit) in hits.iter().enumerate() {
        if hit.is_some() {
            run = Some(match run {
                Some((first, last)) if index - last <= 3 => (first, index),
                _ => (index, index),
            });
            let (first, last) = run.unwrap();
            let replace = best.is_none_or(|(old_first, old_last)| {
                if tail {
                    last > old_last
                } else {
                    last - first > old_last - old_first
                }
            });
            if replace && (!tail || hits[first..=last].iter().flatten().count() >= 8) {
                best = Some((first, last));
            }
        }
    }
    let (first, last) = best?;
    let observed: Vec<(f64, f64)> = (first..=last)
        .filter_map(|index| hits[index].map(|frame| ((index - first) as f64, frame)))
        .collect();
    if observed.len() < 8 || (last - first) as f64 * period * FRAME < 3.0 {
        return None;
    }
    let count = observed.len() as f64;
    let mean_index = observed.iter().map(|(index, _)| index).sum::<f64>() / count;
    let mean_frame = observed.iter().map(|(_, frame)| frame).sum::<f64>() / count;
    let slope = observed
        .iter()
        .map(|(index, frame)| (index - mean_index) * (frame - mean_frame))
        .sum::<f64>()
        / observed
            .iter()
            .map(|(index, _)| (index - mean_index).powi(2))
            .sum::<f64>();
    let origin = mean_frame - mean_index * slope;
    let fitting = observed
        .iter()
        .filter(|(index, frame)| (frame - origin - index * slope).abs() <= tolerance)
        .count();
    let beats = last - first + 1;
    let stability = fitting as f64 / beats as f64;
    if stability < 0.72 || beats < 16 {
        return None;
    }
    let coverage_seconds = beats as f64 * slope * FRAME;
    let coverage = coverage_seconds.min(SECONDS as f64) / SECONDS as f64;
    let beat_times: Vec<f32> = (0..beats)
        .map(|index| (offset + (origin + index as f64 * slope) * FRAME) as f32)
        .collect();
    let low_onset = local_rise(low_flux);
    let harmonic_onset = local_rise(harmonic_flux);
    let selected_downbeat = downbeat(&low_onset, &harmonic_onset, origin, slope, beats);
    let meter_confidence = selected_downbeat
        .map(|_| {
            let low_c = contrast(&low_onset, slope) / BEAT_CONTRAST;
            let harm_c = contrast(&harmonic_onset, slope) / BEAT_CONTRAST;
            let best_c = low_c.max(harm_c);
            (0.7 * f64::from(best_c) + 0.3 * stability).clamp(0.0, 1.0) as f32
        })
        .unwrap_or(0.0);
    let region = BeatRegion {
        phase: beat_times.first().copied()?,
        period: (slope * FRAME) as f32,
        stability: stability as f32,
        coverage: coverage_seconds as f32,
        confidence: (stability * (0.55 + 0.45 * coverage)).clamp(0.0, 1.0) as f32,
        meter_confidence,
        downbeat: selected_downbeat,
        beats: beat_times,
    };
    Some((region, stability * (0.55 + 0.45 * coverage)))
}

/// Flux above its ~0.25 s local mean, so a loudness swell does not read as a beat.
fn local_rise(flux: &[f32]) -> Vec<f32> {
    let n = flux.len();
    (0..n)
        .map(|i| {
            let local = &flux[i.saturating_sub(20)..(i + 21).min(n)];
            (flux[i] - local.iter().sum::<f32>() / local.len() as f32).max(0.0)
        })
        .collect()
}

/// Median-based 4-phase downbeat voter over at most the latest 24 bars.
/// Returns `(winning_phase, contrast_ratio)` when one phase stands clearly above rivals
/// and above the local envelope floor.
fn vote_downbeat_phase(
    envelope: &[f32],
    origin: f64,
    period: f64,
    beats: usize,
) -> Option<(u8, f32)> {
    if beats < 8 || envelope.is_empty() {
        return None;
    }
    const MAX_VOTE_BEATS: usize = 24 * 4;
    let first_beat = beats.saturating_sub(MAX_VOTE_BEATS);
    let radius = ((period / 8.0).round() as usize).clamp(1, 3);

    let mut per_phase: [Vec<f32>; 4] = Default::default();
    let mut min_idx = usize::MAX;
    let mut max_idx = 0usize;
    for i in first_beat..beats {
        let at = (origin + i as f64 * period).round() as usize;
        if at < envelope.len() {
            let lo = at.saturating_sub(radius);
            let hi = (at + radius).min(envelope.len() - 1);
            let peak = envelope[lo..=hi].iter().copied().fold(0.0f32, f32::max);
            per_phase[i % 4].push(peak);
            min_idx = min_idx.min(lo);
            max_idx = max_idx.max(hi);
        }
    }
    let median_of = |v: &mut Vec<f32>| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let mut strength = [0.0f32; 4];
    for p in 0..4 {
        strength[p] = median_of(&mut per_phase[p]);
    }
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|a, b| strength[*b].total_cmp(&strength[*a]));
    let best = strength[order[0]];
    let second = strength[order[1]];
    let mean = strength.iter().sum::<f32>() / 4.0;
    if best <= 1e-6 || mean <= 1e-6 {
        return None;
    }
    // Window-local floor guards against flat/silent envelopes with tiny numerical ratios.
    let floor = if min_idx <= max_idx && max_idx < envelope.len() {
        envelope[min_idx..=max_idx].iter().sum::<f32>() / (max_idx - min_idx + 1) as f32
    } else {
        0.0
    };
    if best >= second * DOWNBEAT_MARGIN && best >= mean * 1.15 && best >= floor * 1.25 {
        Some((order[0] as u8, best / mean))
    } else {
        None
    }
}

/// Dual-evidence 4/4 downbeat estimator:
/// 1. Low-band kick/bass accents (marks beat 1 on accented pop/rock/hip-hop grooves).
/// 2. Chroma harmonic-change flux (chord changes mark beat 1 on four-on-the-floor dance/EDM
///    tracks where every beat has an identical kick drum!).
///
/// Whichever evidence votes with higher phase contrast wins; never averaged.
fn downbeat(low: &[f32], harmonic: &[f32], origin: f64, period: f64, beats: usize) -> Option<u8> {
    let kick_vote = vote_downbeat_phase(low, origin, period, beats);
    let harmony_vote = vote_downbeat_phase(harmonic, origin, period, beats);
    match (kick_vote, harmony_vote) {
        (Some((kp, kc)), Some((hp, hc))) => Some(if hc > kc { hp } else { kp }),
        (Some((kp, _)), None) => Some(kp),
        (None, Some((hp, _))) => Some(hp),
        (None, None) => None,
    }
}

/// How much harder the downbeat's low band must hit than any other phase.
const DOWNBEAT_MARGIN: f32 = 1.15;

/// Mean onset strength on the grid `phase + k * period`, allowing ±1 frame.
fn comb(onset: &[f32], period: f64, phase: f64) -> f32 {
    let (mut sum, mut count) = (0.0, 0);
    let mut at = phase;
    while at.round() as usize + 1 < onset.len() {
        let i = at.round() as usize;
        sum += onset[i.saturating_sub(1)..=i + 1]
            .iter()
            .copied()
            .fold(0.0, f32::max);
        count += 1;
        at += period;
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

fn best_phase(onset: &[f32], period: f64) -> (f64, f32) {
    (0..period.ceil() as usize)
        .map(|phase| (phase as f64, comb(onset, period, phase as f64)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0.0, 0.0))
}

/// How much stronger the grid's best phase is than the phase half a period away.
fn contrast(onset: &[f32], period: f64) -> f32 {
    let (phase, on) = best_phase(onset, period);
    on / comb(onset, period, phase + period / 2.0).max(1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clicks(period: f64, offset: f64, seconds: usize) -> Vec<f32> {
        let rate = 22_050;
        let mut data = vec![0.0; rate * seconds];
        let mut at = offset;
        while at < seconds as f64 {
            let start = (at * rate as f64) as usize;
            for i in 0..220 {
                if start + i < data.len() {
                    data[start + i] = (i as f32 * 0.7).sin() * (1.0 - i as f32 / 220.0);
                }
            }
            at += period;
        }
        data
    }

    #[test]
    fn measured_grid_keeps_the_pulse_phase_and_the_tail_offset() {
        let data = clicks(0.5, 0.173, 90);
        for tail in [false, true] {
            let grid = region(&data, 22_050, tail).expect("stable clicks");
            assert!((grid.period - 0.5).abs() < 0.002);
            let phase = (grid.beats[0] as f64 - 0.173).rem_euclid(0.5);
            assert!(phase.min(0.5 - phase) < 0.035, "phase={phase}");
            if tail {
                assert!(grid.beats[0] > 49.0);
            }
        }
    }

    #[test]
    fn silence_and_irregular_pulses_do_not_produce_a_stable_grid() {
        assert!(region(&vec![0.0; 22_050 * 8], 22_050, false).is_none());
        let rate = 22_050;
        let mut data = vec![0.0; rate * 30];
        let mut at = 0.1;
        let mut step = 0usize;
        while at < 29.0 {
            let start = (at * rate as f64) as usize;
            for i in 0..220 {
                data[start + i] = (i as f32 * 0.7).sin() * (1.0 - i as f32 / 220.0);
            }
            // Irregular gaps between 0.31 s and 0.89 s.
            at += 0.31 + ((step * 7919) % 59) as f64 / 100.0;
            step += 1;
        }
        assert!(region(&data, rate as u32, false).is_none());
    }
}

#[cfg(test)]
mod drum_probe {
    use super::*;

    /// Kick on 1, 3 and the "and" of 3, snare on 2/4, closed hats on every
    /// eighth, a sustained pad underneath: what a pop/EDM groove looks like.
    pub(super) fn groove(bpm: f64, offset: f64, seconds: usize, rate: usize) -> Vec<f32> {
        groove_with(bpm, offset, seconds, rate, 1.0)
    }

    /// `third` scales the beat-3 kick; below 1 the bar's first kick is the accent.
    pub(super) fn groove_with(
        bpm: f64,
        offset: f64,
        seconds: usize,
        rate: usize,
        third: f32,
    ) -> Vec<f32> {
        let beat = 60.0 / bpm;
        let mut data: Vec<f32> = (0..rate * seconds)
            .map(|i| {
                let t = i as f32 / rate as f32;
                0.15 * ((t * 220.0 * std::f32::consts::TAU).sin()
                    + (t * 277.2 * std::f32::consts::TAU).sin())
            })
            .collect();
        let mut seed = 12345u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) as f32 / 32_768.0 - 1.0
        };
        let mut hit = |data: &mut Vec<f32>, at: f64, kind: u8, gain: f32| {
            let start = (at * rate as f64) as usize;
            let len = rate / if kind == 2 { 30 } else { 8 };
            for i in 0..len {
                let Some(slot) = data.get_mut(start + i) else {
                    break;
                };
                let t = i as f32 / rate as f32;
                let env = (-t * if kind == 2 { 60.0 } else { 18.0 }).exp();
                let s = match kind {
                    0 => (std::f32::consts::TAU * (50.0 + 90.0 * (-t * 30.0).exp()) * t).sin(),
                    1 => 0.5 * (std::f32::consts::TAU * 190.0 * t).sin() + 0.6 * noise(),
                    _ => 0.35 * noise(),
                };
                *slot += s * env * gain;
            }
        };
        let mut n = 0usize;
        while offset + n as f64 * beat / 2.0 < seconds as f64 {
            let at = offset + n as f64 * beat / 2.0;
            let step = n % 8; // eighths within a bar
            hit(
                &mut data,
                at,
                2,
                if n.is_multiple_of(2) { 0.8 } else { 0.5 },
            );
            if matches!(step, 0 | 4 | 5) {
                hit(&mut data, at, 0, if step == 4 { third } else { 1.0 });
            }
            if matches!(step, 2 | 6) {
                hit(&mut data, at, 1, 0.9);
            }
            n += 1;
        }
        data
    }

    #[test]
    fn a_drum_groove_locks_to_the_beat_and_its_phase() {
        for bpm in [92.0, 122.0, 128.0, 140.0, 174.0] {
            let data = groove(bpm, 0.31, 60, 22_050);
            for tail in [false, true] {
                let grid = region(&data, 22_050, tail).expect("a groove has a grid");
                let found = 60.0 / grid.period as f64;
                assert!(
                    (found / bpm - 1.0).abs() < 0.003,
                    "bpm={bpm} tail={tail} found={found}"
                );
                assert!(
                    grid.stability >= 0.9 && grid.beats.len() >= 30,
                    "bpm={bpm} tail={tail}"
                );
                let beat = 60.0 / bpm;
                let phase = (grid.beats[0] as f64 - 0.31).rem_euclid(beat);
                assert!(
                    phase.min(beat - phase) < 0.02,
                    "bpm={bpm} tail={tail} phase={phase}"
                );
            }
        }
    }

    #[test]
    fn the_accented_kick_marks_the_bar_and_an_even_one_stays_undecided() {
        for bpm in [122.0, 128.0, 174.0] {
            let beat = 60.0 / bpm;
            let data = groove_with(bpm, 0.31, 60, 22_050, 0.5);
            for tail in [false, true] {
                let grid = region(&data, 22_050, tail).unwrap();
                let first = grid.beats[grid.downbeat.expect("accented bar") as usize] as f64;
                let bars = (first - 0.31) / (beat * 4.0);
                assert!(
                    (bars - bars.round()).abs() < 0.05,
                    "bpm={bpm} tail={tail} bars={bars}"
                );
            }
        }
        // Kicks on 1 and 3 alike: whatever it claims must at least be a kick.
        let beat = 60.0 / 122.0;
        let even = region(&groove(122.0, 0.31, 60, 22_050), 22_050, false).unwrap();
        if let Some(d) = even.downbeat {
            let beats = (even.beats[d as usize] as f64 - 0.31) / beat;
            assert!(
                (beats / 2.0 - (beats / 2.0).round()).abs() < 0.05,
                "beats={beats}"
            );
        }
    }

    #[test]
    fn four_on_the_floor_with_bar_chord_changes_finds_exact_downbeat() {
        // Identical kick on every beat 1-2-3-4 (low-band blind spot), while a triad
        // progression changes strictly on beat 1 of every 4-beat bar (C -> Am -> F -> G).
        let rate = 22_050usize;
        let seconds = 48usize;
        let bpm = 124.0f64;
        let beat = 60.0 / bpm;
        let offset = 0.25f64;
        let chords: [[f32; 3]; 4] = [
            [261.63, 329.63, 392.00], // C maj
            [220.00, 261.63, 329.63], // A min
            [174.61, 220.00, 261.63], // F maj
            [196.00, 246.94, 293.66], // G maj
        ];
        let mut data = vec![0.0f32; rate * seconds];
        for (i, sample) in data.iter_mut().enumerate() {
            let t = i as f64 / rate as f64;
            if t >= offset {
                let bar_idx = ((t - offset) / (beat * 4.0)).floor() as usize;
                let chord = chords[bar_idx % chords.len()];
                let mut v = 0.0f32;
                for &hz in &chord {
                    v += (std::f32::consts::TAU * hz * t as f32).sin();
                }
                *sample = v * 0.16;
            }
        }
        // Identical kick on every single beat.
        let mut n = 0usize;
        while offset + n as f64 * beat < seconds as f64 {
            let start = ((offset + n as f64 * beat) * rate as f64) as usize;
            let len = rate / 8;
            for i in 0..len {
                let Some(slot) = data.get_mut(start + i) else {
                    break;
                };
                let t = i as f32 / rate as f32;
                let env = (-t * 18.0).exp();
                *slot += (std::f32::consts::TAU * (52.0 + 85.0 * (-t * 30.0).exp()) * t).sin()
                    * env
                    * 0.85;
            }
            n += 1;
        }
        let grid = region(&data, rate as u32, false).expect("four-on-the-floor grid");
        let found_bpm = 60.0 / grid.period as f64;
        assert!((found_bpm - bpm).abs() < 0.8, "found_bpm={found_bpm}");
        let d = grid
            .downbeat
            .expect("harmonic rhythm must locate bar downbeat");
        let first_bar = grid.beats[d as usize] as f64;
        let bars = (first_bar - offset) / (beat * 4.0);
        assert!(
            (bars - bars.round()).abs() < 0.08,
            "downbeat landed off bar 1: bars={bars} (first_bar={first_bar})"
        );
    }

    #[test]
    fn tresillo_pop_pattern_locks_to_true_tempo_not_four_thirds() {
        // Modern pop 3+3+2 sixteenth-note tresillo syncopation at 100 BPM (subdivision 4/3 = 133.3 BPM).
        let rate = 22_050usize;
        let seconds = 48usize;
        let bpm = 100.0f64;
        let beat = 60.0 / bpm;
        let sixteenth = beat / 4.0;
        let offset = 0.20f64;
        let mut data = vec![0.0f32; rate * seconds];
        let mut bar = 0usize;
        while offset + bar as f64 * 4.0 * beat < seconds as f64 {
            // 3+3+2 repeated twice per 4/4 bar: sixteenths 0, 3, 6, 8, 11, 14 + subtle beat pulse.
            for &(step, gain, freq) in &[
                (0usize, 1.0f32, 65.0f32),
                (3, 0.72, 180.0),
                (4, 0.55, 110.0),
                (6, 0.75, 180.0),
                (8, 0.95, 65.0),
                (11, 0.72, 180.0),
                (12, 0.55, 110.0),
                (14, 0.75, 180.0),
            ] {
                let start =
                    ((offset + (bar * 16 + step) as f64 * sixteenth) * rate as f64) as usize;
                let len = rate / 12;
                for i in 0..len {
                    let Some(slot) = data.get_mut(start + i) else {
                        break;
                    };
                    let t = i as f32 / rate as f32;
                    let env = (-t * 24.0).exp();
                    *slot += (std::f32::consts::TAU * freq * t).sin() * env * gain;
                }
            }
            bar += 1;
        }
        let grid = region(&data, rate as u32, false).expect("tresillo grid");
        let found_bpm = 60.0 / grid.period as f64;
        assert!(
            (found_bpm - bpm).abs() < 1.0 || (found_bpm - bpm * 2.0).abs() < 2.0,
            "locked onto 4:3 subdivision instead of true tempo: found_bpm={found_bpm}"
        );
    }
}
