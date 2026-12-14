//! Stereo Mid/Side + HPSS (Harmonic-Percussive Source Separation) Foreground & Lead
//! Instrument Analysis (0 MB ML, pure DSP).
//!
//! Solves a core weakness of mono-only energy heuristics in dense multi-instrument mixes:
//!   1. Preserves stereo Mid (`(L+R)/2`) vs Side (`(L-R)/2`) panning cues: lead vocals and
//!      solo lead instruments sit predominantly center-panned (Mid), whereas rhythm guitars,
//!      synth pads, and orchestral beds are panned wide (Side).
//!   2. Applies lightweight log-band median-filter HPSS (time-axis median -> harmonic `H`,
//!      frequency-axis median -> percussive `P`) to strip transient drums out of melodic bands.
//!   3. Combines harmonic tonality (1 - spectral flatness), center focus, and 3-6 Hz syllable
//!      envelope modulation to separate foreground lead/vocals from background texture beds.

use serde::{Deserialize, Serialize};

use super::bounded_fft::BoundedFft;

const RATE: usize = 11_025;
const WINDOW: usize = 1024;
const HOP: usize = 512; // ~46.4 ms (~21.53 fps)
const N_BANDS: usize = 48;
const HPSS_TIME_RADIUS: usize = 6; // 13 frames (~0.60 s)
const HPSS_FREQ_RADIUS: usize = 4; // 9 log bands
pub const FOREGROUND_WINDOW_SECS: f32 = 0.25;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ForegroundAnalysis {
    pub window_duration: f32,
    pub is_stereo: bool,
    /// Per-window `[0, 1]` foreground lead instrument / vocal salience.
    pub lead_salience: Vec<f32>,
    /// Per-window `[0, 1]` syllable-modulated centered harmonic vocal likelihood.
    pub vocal_likelihood: Vec<f32>,
    /// Per-window `[0, 1]` HPSS percussive energy share (drums / transients).
    pub percussive_ratio: Vec<f32>,
    /// Per-window `[0, 1]` HPSS harmonic energy share (tonal / sustained instruments).
    pub harmonic_ratio: Vec<f32>,
    /// Per-window `[0, 1]` stereo width `E_side / (E_mid + E_side)`.
    pub stereo_width: Vec<f32>,
    /// Per-window `[0, 1]` low-end bass energy share (`< 220 Hz`).
    pub bass_ratio: Vec<f32>,
}

impl ForegroundAnalysis {
    pub fn value_at(series: &[f32], window_duration: f32, t_sec: f64) -> f32 {
        if series.is_empty() || window_duration <= 0.0 || t_sec < 0.0 {
            return 0.0;
        }
        let idx = ((t_sec as f32 / window_duration).floor() as usize).min(series.len() - 1);
        series[idx]
    }
}

fn median_in_place(buf: &mut [f32]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let mid = buf.len() / 2;
    let (_, m, _) = buf.select_nth_unstable_by(mid, f32::total_cmp);
    *m
}

/// Analyze stereo interleaved (or mono, `channels == 1`) PCM for Mid/Side foreground salience
/// and HPSS harmonic/percussive texture decomposition (0 MB ML).
pub fn analyze_foreground_pcm(
    interleaved: &[f32],
    sample_rate: u32,
    channels: usize,
    duration: f32,
) -> Option<ForegroundAnalysis> {
    if sample_rate == 0 || channels == 0 || interleaved.is_empty() || duration < 1.0 {
        return None;
    }
    let src_frames = interleaved.len() / channels;
    let dst_len = (src_frames as u64 * RATE as u64 / u64::from(sample_rate)) as usize;
    if dst_len < WINDOW * 2 {
        return None;
    }
    let is_stereo = channels >= 2;

    // Resample to 11,025 Hz Mid & Side streams in one linear pass.
    let mut mid_pcm = Vec::with_capacity(dst_len);
    let mut side_pcm = Vec::with_capacity(if is_stereo { dst_len } else { 0 });
    let step = sample_rate as f64 / RATE as f64;
    for j in 0..dst_len {
        let pos = j as f64 * step;
        let i0 = (pos as usize).min(src_frames.saturating_sub(1));
        let i1 = (i0 + 1).min(src_frames.saturating_sub(1));
        let frac = (pos - i0 as f64) as f32;
        if is_stereo {
            let l0 = interleaved[i0 * channels];
            let r0 = interleaved[i0 * channels + 1];
            let l1 = interleaved[i1 * channels];
            let r1 = interleaved[i1 * channels + 1];
            let l = l0 + (l1 - l0) * frac;
            let r = r0 + (r1 - r0) * frac;
            mid_pcm.push(0.5 * (l + r));
            side_pcm.push(0.5 * (l - r));
        } else {
            let m0 = interleaved[i0 * channels];
            let m1 = interleaved[i1 * channels];
            mid_pcm.push(m0 + (m1 - m0) * frac);
        }
    }

    // Build 48 log-spaced frequency band edges from 50 Hz to 5200 Hz.
    let bin_hz = RATE as f32 / WINDOW as f32;
    let f_min = 50.0f32;
    let f_max = 5_200.0f32.min(RATE as f32 * 0.47);
    let mut band_bins = [(0usize, 0usize); N_BANDS];
    let mut melody_band_lo = N_BANDS;
    let mut melody_band_hi = 0usize;
    let mut bass_band_hi = 0usize;
    for (b, slot) in band_bins.iter_mut().enumerate().take(N_BANDS) {
        let f0 = f_min * (f_max / f_min).powf(b as f32 / N_BANDS as f32);
        let f1 = f_min * (f_max / f_min).powf((b + 1) as f32 / N_BANDS as f32);
        let k0 = ((f0 / bin_hz).floor() as usize).clamp(1, WINDOW / 2 - 1);
        let k1 = ((f1 / bin_hz).ceil() as usize).clamp(k0 + 1, WINDOW / 2);
        *slot = (k0, k1);
        let fc = (f0 * f1).sqrt();
        if fc <= 220.0 {
            bass_band_hi = b + 1;
        }
        if (260.0..=3_400.0).contains(&fc) {
            melody_band_lo = melody_band_lo.min(b);
            melody_band_hi = melody_band_hi.max(b + 1);
        }
    }
    melody_band_lo = melody_band_lo.min(N_BANDS - 1);
    melody_band_hi = melody_band_hi.max(melody_band_lo + 1).min(N_BANDS);
    bass_band_hi = bass_band_hi.clamp(1, N_BANDS);

    let n_frames = (dst_len - WINDOW) / HOP + 1;
    let mut fft = BoundedFft::hann(WINDOW);
    let mut total_spec = vec![[0.0f32; N_BANDS]; n_frames];
    let mut mid_mel_e = vec![0.0f32; n_frames];
    let mut side_mel_e = vec![0.0f32; n_frames];
    let mut mid_tot_e = vec![0.0f32; n_frames];
    let mut side_tot_e = vec![0.0f32; n_frames];
    let mut frame_rms = vec![0.0f32; n_frames];

    for f in 0..n_frames {
        let off = f * HOP;
        let m_slice = &mid_pcm[off..off + WINDOW];
        let mut sum_sq = 0.0f32;
        for &s in m_slice {
            sum_sq += s * s;
        }
        let m_spec = fft.process(m_slice);
        let mut m_bands = [0.0f32; N_BANDS];
        for (b, &(k0, k1)) in band_bins.iter().enumerate() {
            let e: f32 = m_spec[k0..k1].iter().map(|c| c.norm_sqr()).sum();
            m_bands[b] = e / (k1 - k0) as f32;
        }

        let mut s_bands = [0.0f32; N_BANDS];
        if is_stereo {
            let s_slice = &side_pcm[off..off + WINDOW];
            for &s in s_slice {
                sum_sq += s * s;
            }
            let s_spec = fft.process(s_slice);
            for (b, &(k0, k1)) in band_bins.iter().enumerate() {
                let e: f32 = s_spec[k0..k1].iter().map(|c| c.norm_sqr()).sum();
                s_bands[b] = e / (k1 - k0) as f32;
            }
        }
        frame_rms[f] = (sum_sq / WINDOW as f32).sqrt();

        let mut mt = 0.0f32;
        let mut st = 0.0f32;
        let mut mm = 0.0f32;
        let mut sm = 0.0f32;
        for b in 0..N_BANDS {
            let mb = m_bands[b];
            let sb = s_bands[b];
            total_spec[f][b] = (mb + sb).sqrt();
            mt += mb;
            st += sb;
            if b >= melody_band_lo && b < melody_band_hi {
                mm += mb;
                sm += sb;
            }
        }
        mid_tot_e[f] = mt;
        side_tot_e[f] = st;
        mid_mel_e[f] = mm;
        side_mel_e[f] = sm;
    }

    // Lightweight 1D median-filter HPSS over 48 log bands.
    let mut harm_spec = vec![[0.0f32; N_BANDS]; n_frames];
    let mut perc_spec = vec![[0.0f32; N_BANDS]; n_frames];
    let mut scratch = Vec::with_capacity(HPSS_TIME_RADIUS * 2 + 1);
    for b in 0..N_BANDS {
        for (f, harm_frame) in harm_spec.iter_mut().enumerate().take(n_frames) {
            let lo = f.saturating_sub(HPSS_TIME_RADIUS);
            let hi = (f + HPSS_TIME_RADIUS + 1).min(n_frames);
            scratch.clear();
            for frame in &total_spec[lo..hi] {
                scratch.push(frame[b]);
            }
            harm_frame[b] = median_in_place(&mut scratch);
        }
    }
    for (total_frame, perc_frame) in total_spec.iter().zip(perc_spec.iter_mut()) {
        for (b, perc_slot) in perc_frame.iter_mut().enumerate().take(N_BANDS) {
            let lo = b.saturating_sub(HPSS_FREQ_RADIUS);
            let hi = (b + HPSS_FREQ_RADIUS + 1).min(N_BANDS);
            scratch.clear();
            scratch.extend_from_slice(&total_frame[lo..hi]);
            *perc_slot = median_in_place(&mut scratch);
        }
    }

    // Per-frame foreground features + centered melodic envelope for 3-6 Hz vocal modulation.
    let mut f_lead = vec![0.0f32; n_frames];
    let mut f_perc = vec![0.0f32; n_frames];
    let mut f_harm = vec![0.0f32; n_frames];
    let mut f_width = vec![0.0f32; n_frames];
    let mut f_bass = vec![0.0f32; n_frames];
    let mut vocal_env = vec![0.0f32; n_frames];

    for f in 0..n_frames {
        if frame_rms[f] < 0.003 {
            continue;
        }
        let mut e_h = 0.0f32;
        let mut e_p = 0.0f32;
        let mut e_bass = 0.0f32;
        let mut e_all = 0.0f32;
        let mut mel_h_vals = [0.0f32; N_BANDS];
        let mut mel_cnt = 0usize;
        let mut mel_h_sum = 0.0f32;
        let mut mel_h_max = 0.0f32;
        let mut mel_log_sum = 0.0f32;
        let mut mel_h_e = 0.0f32;
        let mut mel_p_e = 0.0f32;

        for b in 0..N_BANDS {
            let h2 = harm_spec[f][b] * harm_spec[f][b];
            let p2 = perc_spec[f][b] * perc_spec[f][b];
            let denom = h2 + p2 + 1e-12;
            let mag2 = total_spec[f][b] * total_spec[f][b];
            let h_part = mag2 * (h2 / denom);
            let p_part = mag2 * (p2 / denom);
            e_h += h_part;
            e_p += p_part;
            e_all += mag2;
            if b < bass_band_hi {
                e_bass += mag2;
            }
            if b >= melody_band_lo && b < melody_band_hi {
                let mh = h_part.sqrt();
                mel_h_vals[mel_cnt] = mh;
                mel_cnt += 1;
                mel_h_sum += mh;
                mel_h_max = mel_h_max.max(mh);
                mel_log_sum += (mh + 1e-7).ln();
                mel_h_e += h_part;
                mel_p_e += p_part;
            }
        }

        let hp_tot = (e_h + e_p).max(1e-12);
        let h_ratio = (e_h / hp_tot).clamp(0.0, 1.0);
        let p_ratio = (e_p / hp_tot).clamp(0.0, 1.0);
        let bass_r = (e_bass / e_all.max(1e-12)).clamp(0.0, 1.0);
        let width = if is_stereo {
            (side_tot_e[f] / (mid_tot_e[f] + side_tot_e[f] + 1e-12)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mel_center = if is_stereo {
            (mid_mel_e[f] / (mid_mel_e[f] + side_mel_e[f] + 1e-12)).clamp(0.0, 1.0)
        } else {
            0.70
        };

        // Spectral tonality (1 - Wiener spectral flatness) + peakiness of harmonic melody bands:
        // Lead vocals/solo instruments concentrate harmonic energy in sparse pitched partials;
        // dense rhythm guitars/pads fill the melody band evenly (flatness -> 1).
        let (tonality, crest_score) = if mel_cnt > 0 && mel_h_sum > 1e-6 {
            let arith = mel_h_sum / mel_cnt as f32;
            let geom = (mel_log_sum / mel_cnt as f32).exp();
            let flatness = (geom / arith.max(1e-9)).clamp(0.0, 1.0);
            let crest = ((mel_h_max / arith.max(1e-9) - 1.5) / 5.0).clamp(0.0, 1.0);
            (1.0 - flatness, crest)
        } else {
            (0.0, 0.0)
        };

        let mel_h_ratio = (mel_h_e / (mel_h_e + mel_p_e + 1e-12)).clamp(0.0, 1.0);
        let mel_share = ((mel_h_e + mel_p_e) / e_all.max(1e-12)).clamp(0.0, 1.0);
        // Center focus penalizes wide side-panned rhythm beds while keeping centered leads high.
        let center_focus = if is_stereo {
            ((mel_center - 0.35) / 0.55).clamp(0.0, 1.0)
        } else {
            0.75
        };

        let lead = (mel_h_ratio
            * (0.55 * tonality + 0.45 * crest_score)
            * (0.25 + 0.75 * center_focus)
            * (mel_share / 0.35).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);

        f_lead[f] = lead;
        f_perc[f] = p_ratio;
        f_harm[f] = h_ratio;
        f_width[f] = width;
        f_bass[f] = bass_r;
        vocal_env[f] = mel_h_e.sqrt() * center_focus;
    }

    // 3-6 Hz syllable modulation detector on centered harmonic melodic envelope (~21.5 fps).
    // At fs_env = 21.53 Hz, 4 Hz has period ~5.4 frames; half-period ~2.7 frames (~3 frames).
    // Comparing local oscillation at lag 2..4 vs smooth DC distinguishes singing syllables
    // from steady sustained pads or static chords!
    let mut f_vocal = vec![0.0f32; n_frames];
    for f in 0..n_frames {
        if f_lead[f] < 0.08 {
            continue;
        }
        let lo = f.saturating_sub(8);
        let hi = (f + 9).min(n_frames);
        let win = &vocal_env[lo..hi];
        if win.len() < 7 {
            continue;
        }
        let mean = win.iter().sum::<f32>() / win.len() as f32;
        if mean <= 1e-6 {
            continue;
        }
        // Syllabic modulation energy (~3-6 Hz): RMS of 3-frame differences normalized by mean.
        let mut mod_sq = 0.0f32;
        let mut cnt = 0usize;
        for i in 3..win.len() {
            let d = win[i] - win[i - 3];
            mod_sq += d * d;
            cnt += 1;
        }
        let mod_ratio = ((mod_sq / cnt.max(1) as f32).sqrt() / mean).clamp(0.0, 1.5);
        // Singing typically shows moderate-to-strong syllable modulation (0.25..1.0);
        // steady pads show ~0.0, percussive hits already stripped by mel_h_ratio.
        let mod_score = ((mod_ratio - 0.12) / 0.55).clamp(0.0, 1.0);
        f_vocal[f] = (f_lead[f] * (0.45 + 0.55 * mod_score)).clamp(0.0, 1.0);
    }

    // Aggregate into uniform 0.25 s windows (aligned with `vocal_activity`).
    let win_count = (duration / FOREGROUND_WINDOW_SECS).ceil().max(1.0) as usize;
    let mut lead_salience = vec![0.0f32; win_count];
    let mut vocal_likelihood = vec![0.0f32; win_count];
    let mut percussive_ratio = vec![0.0f32; win_count];
    let mut harmonic_ratio = vec![0.0f32; win_count];
    let mut stereo_width = vec![0.0f32; win_count];
    let mut bass_ratio = vec![0.0f32; win_count];
    let mut counts = vec![0usize; win_count];
    let mut energy_weights = vec![0.0f32; win_count];

    let frame_dt = HOP as f32 / RATE as f32;
    let frame_offset = (WINDOW as f32 * 0.5) / RATE as f32;
    for f in 0..n_frames {
        let t = frame_offset + f as f32 * frame_dt;
        let w = (t / FOREGROUND_WINDOW_SECS).floor() as usize;
        if w < win_count {
            lead_salience[w] += f_lead[f];
            vocal_likelihood[w] += f_vocal[f];
            counts[w] += 1;
            // Energy-weight spectral ratios so silent gaps between drum hits do not dilute ratios.
            let ew = frame_rms[f];
            if ew >= 0.003 {
                percussive_ratio[w] += f_perc[f] * ew;
                harmonic_ratio[w] += f_harm[f] * ew;
                stereo_width[w] += f_width[f] * ew;
                bass_ratio[w] += f_bass[f] * ew;
                energy_weights[w] += ew;
            }
        }
    }
    for w in 0..win_count {
        if counts[w] > 0 {
            let inv = 1.0 / counts[w] as f32;
            lead_salience[w] *= inv;
            vocal_likelihood[w] *= inv;
        }
        if energy_weights[w] > 1e-6 {
            let inv_e = 1.0 / energy_weights[w];
            percussive_ratio[w] *= inv_e;
            harmonic_ratio[w] *= inv_e;
            stereo_width[w] *= inv_e;
            bass_ratio[w] *= inv_e;
        }
    }

    Some(ForegroundAnalysis {
        window_duration: FOREGROUND_WINDOW_SECS,
        is_stereo,
        lead_salience,
        vocal_likelihood,
        percussive_ratio,
        harmonic_ratio,
        stereo_width,
        bass_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_mid_side_and_hpss_separate_centered_lead_from_wide_bed_and_drums() {
        let sr = 44_100u32;
        let secs = 6usize;
        let frames = sr as usize * secs;

        // 1. Center-panned harmonic lead melody (L == R, 440 Hz + 880 Hz + 1320 Hz with 4 Hz vibrato/syllable)
        let mut centered_lead = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let env = 0.55 + 0.45 * (std::f32::consts::TAU * 4.0 * t).sin();
            let s = 0.35
                * env
                * ((std::f32::consts::TAU * 440.0 * t).sin()
                    + 0.5 * (std::f32::consts::TAU * 880.0 * t).sin()
                    + 0.25 * (std::f32::consts::TAU * 1320.0 * t).sin());
            centered_lead.push(s);
            centered_lead.push(s);
        }

        // 2. Wide side-panned dense chord/noise bed (L = +x, R = -x -> pure Side, dense multi-tone)
        let mut wide_bed = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let mut s = 0.0f32;
            for k in 0..16 {
                let hz = 320.0 + k as f32 * 165.0;
                s += (std::f32::consts::TAU * hz * t).sin();
            }
            s *= 0.04;
            wide_bed.push(s);
            wide_bed.push(-s);
        }

        // 3. Percussive broadband drum clicks (every 0.5 s)
        let mut drums = vec![0.0f32; frames * 2];
        let mut seed = 42u32;
        for beat in 0..(secs * 2) {
            let start = beat * (sr as usize / 2);
            for i in 0..(sr as usize / 25) {
                if start + i >= frames {
                    break;
                }
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = (seed >> 16) as f32 / 32_768.0 - 1.0;
                let t = i as f32 / sr as f32;
                let s = 0.7 * noise * (-t * 60.0).exp();
                drums[(start + i) * 2] = s;
                drums[(start + i) * 2 + 1] = s;
            }
        }

        let fg_lead = analyze_foreground_pcm(&centered_lead, sr, 2, secs as f32).unwrap();
        let fg_bed = analyze_foreground_pcm(&wide_bed, sr, 2, secs as f32).unwrap();
        let fg_drum = analyze_foreground_pcm(&drums, sr, 2, secs as f32).unwrap();

        let mean = |v: &[f32]| {
            v[4..v.len().saturating_sub(4)].iter().sum::<f32>()
                / (v.len().saturating_sub(8)).max(1) as f32
        };

        let lead_l = mean(&fg_lead.lead_salience);
        let bed_l = mean(&fg_bed.lead_salience);
        let drum_l = mean(&fg_drum.lead_salience);
        let drum_p = mean(&fg_drum.percussive_ratio);
        let lead_p = mean(&fg_lead.percussive_ratio);
        let bed_w = mean(&fg_bed.stereo_width);
        let lead_w = mean(&fg_lead.stereo_width);

        assert!(
            lead_l > bed_l + 0.25 && lead_l > drum_l + 0.25,
            "centered lead ({lead_l:.3}) must strongly exceed wide bed ({bed_l:.3}) and drums ({drum_l:.3})"
        );
        assert!(
            drum_p > lead_p + 0.30,
            "HPSS percussive ratio on drums ({drum_p:.3}) must exceed harmonic lead ({lead_p:.3})"
        );
        assert!(
            bed_w > 0.85 && lead_w < 0.05,
            "stereo width must separate wide bed ({bed_w:.3}) from centered lead ({lead_w:.3})"
        );
    }
}
