//! Deterministic 12-pair stratified pilot corpus synthesizer + real-audio JSON manifest loader.
//!
//! Each synthetic track is generated as realistic multi-band musical PCM (accented 4/4 kick/snare/hat
//! groove, sub-bassline, harmonic chord pads, vocal-formant lead melody, distinct intro/outro shapes,
//! and real sample-rate/channel variations) so `uuz-saa` detects genuine beat grids,
//! downbeats, sections, vocal risk windows, multiband energy, and outro classes without bundling any
//! copyrighted audio.

use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::reimu::renderer::{OutputFormat, PreparedPairSources};
use crate::reimu::resample::decode_audio_file;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairManifestEntry {
    pub pair_id: String,
    pub stratum: String,
    pub artist_family: String,
    pub split: String,
    pub track_a_path: PathBuf,
    pub track_b_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_a_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_b_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub version: String,
    pub pairs: Vec<PairManifestEntry>,
}

pub fn load_manifest_pairs(
    manifest_path: &Path,
    format: OutputFormat,
) -> Result<Vec<PreparedPairSources>> {
    let text = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("read manifest {}", manifest_path.display()))?;
    let manifest: CorpusManifest = serde_json::from_str(&text)
        .with_context(|| format!("parse manifest {}", manifest_path.display()))?;
    let mut pairs = Vec::with_capacity(manifest.pairs.len());
    for chunk in manifest.pairs.chunks(4) {
        let batch: Vec<Result<PreparedPairSources>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|entry| {
                    scope.spawn(move || {
                        let a = decode_audio_file(&entry.track_a_path)?;
                        let b = decode_audio_file(&entry.track_b_path)?;
                        if let Some(expected) = &entry.track_a_sha256 {
                            anyhow::ensure!(
                                expected.eq_ignore_ascii_case(&a.sha256_hex),
                                "track A SHA-256 mismatch for pair {}",
                                entry.pair_id
                            );
                        }
                        if let Some(expected) = &entry.track_b_sha256 {
                            anyhow::ensure!(
                                expected.eq_ignore_ascii_case(&b.sha256_hex),
                                "track B SHA-256 mismatch for pair {}",
                                entry.pair_id
                            );
                        }
                        PreparedPairSources::from_raw_pcm(
                            &entry.pair_id,
                            &entry.stratum,
                            &a.samples,
                            a.sample_rate,
                            a.channels,
                            Some(a.sha256_hex),
                            &b.samples,
                            b.sample_rate,
                            b.channels,
                            Some(b.sha256_hex),
                            format,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in batch {
            pairs.push(res?);
        }
    }
    Ok(pairs)
}

// ─── Synthetic Stratified 12-Pair Pilot Corpus ───────────────────────

#[derive(Clone, Copy)]
enum OutroShape {
    Steady,
    FadeOut(f32),   // fade over last N seconds
    HardCut,        // loud to content end, then 2s silence
    SharpDrop(f32), // loud until `tail` seconds before end, then quiet ring-out tail
}

#[derive(Clone, Copy)]
struct SynthTrackSpec {
    duration_s: f32,
    sample_rate: u32,
    channels: usize,
    bpm: Option<f32>,
    /// Jitter on beat timing (fraction of beat period) to test unsteady grids.
    beat_jitter: f32,
    /// Leading quiet intro duration before full groove starts.
    quiet_intro_s: f32,
    /// Vocal active spans `(start_s, end_s)`.
    vocal_spans: &'static [(f32, f32)],
    outro: OutroShape,
    base_freq: f32,
    bass_gain: f32,
    brightness: f32,
    gain_db: f32,
    seed: u32,
}

fn synth_track(spec: SynthTrackSpec) -> Vec<f32> {
    let sr = spec.sample_rate;
    let total_frames = (spec.duration_s * sr as f32).round() as usize;
    let mut pcm = vec![0.0f32; total_frames * spec.channels];
    let master_gain = 10.0f32.powf(spec.gain_db / 20.0);

    // Precompute beat timestamps (with deterministic jitter if requested).
    let mut beats: Vec<(f32, usize)> = Vec::new();
    if let Some(bpm) = spec.bpm {
        let period = 60.0 / bpm;
        let mut t = spec.quiet_intro_s.max(0.0);
        let mut idx = 0usize;
        let mut rng = spec
            .seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        let content_end = match spec.outro {
            OutroShape::HardCut => spec.duration_s - 2.0,
            OutroShape::SharpDrop(tail) => spec.duration_s - tail,
            _ => spec.duration_s,
        };
        while t < content_end {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            let jitter = u * spec.beat_jitter * period;
            beats.push(((t + jitter).max(0.0), idx));
            t += period;
            idx += 1;
        }
    }

    // 1. Add drum hits (accented downbeat kick + off-beat snare/hat) directly into pcm.
    let mut noise_state = spec.seed.max(1);
    let mut next_noise = || -> f32 {
        noise_state ^= noise_state << 13;
        noise_state ^= noise_state >> 17;
        noise_state ^= noise_state << 5;
        (noise_state as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    for &(beat_t, beat_idx) in &beats {
        let start_f = (beat_t * sr as f32).round() as usize;
        let is_downbeat = beat_idx % 4 == 0;
        let is_snare = beat_idx % 4 == 2;

        // Kick (stronger + deeper on beat 0 so downbeat detector locks 4/4 reliably!)
        let kick_len = (0.14 * sr as f32) as usize;
        let kick_amp = if is_downbeat { 0.72 } else { 0.42 };
        let kick_f0 = if is_downbeat { 125.0 } else { 150.0 };
        for i in 0..kick_len {
            let f = start_f + i;
            if f >= total_frames {
                break;
            }
            let dt = i as f32 / sr as f32;
            let env = (-dt * 28.0).exp();
            let freq = 48.0 + (kick_f0 - 48.0) * (-dt * 42.0).exp();
            let s = (TAU * freq * dt).sin() * env * kick_amp;
            for c in 0..spec.channels {
                pcm[f * spec.channels + c] += s;
            }
        }

        // Snare / clap on beats 2 & 4 (with noise burst + mid punch)
        if is_snare {
            let sn_len = (0.09 * sr as f32) as usize;
            for i in 0..sn_len {
                let f = start_f + i;
                if f >= total_frames {
                    break;
                }
                let dt = i as f32 / sr as f32;
                let env = (-dt * 45.0).exp();
                let body = (TAU * 210.0 * dt).sin() * 0.25;
                let snap = next_noise() * 0.28 * spec.brightness;
                let s = (body + snap) * env;
                for c in 0..spec.channels {
                    pcm[f * spec.channels + c] += s;
                }
            }
        }

        // Hi-hat tick on every beat
        let hat_len = (0.03 * sr as f32) as usize;
        for i in 0..hat_len {
            let f = start_f + i;
            if f >= total_frames {
                break;
            }
            let dt = i as f32 / sr as f32;
            let env = (-dt * 120.0).exp();
            let n = next_noise();
            let s = n * env * 0.14 * spec.brightness;
            for c in 0..spec.channels {
                pcm[f * spec.channels + c] += s;
            }
        }
    }

    // 2. Continuous musical layers: bassline, chords (varying by section), vocal formants, and envelope.
    let dur = spec.duration_s;
    let f0 = spec.base_freq;
    for frame in 0..total_frames {
        let t = frame as f32 / sr as f32;

        // Intro / section / outro gain envelope
        let intro_env = if spec.quiet_intro_s > 0.0 && t < spec.quiet_intro_s {
            0.16 + 0.10 * (t / spec.quiet_intro_s)
        } else {
            1.0
        };
        let outro_env = match spec.outro {
            OutroShape::Steady => 1.0,
            OutroShape::FadeOut(len) => {
                if t > dur - len {
                    ((dur - t) / len).clamp(0.0, 1.0).powf(1.3)
                } else {
                    1.0
                }
            }
            OutroShape::HardCut => {
                if t >= dur - 2.0 {
                    0.0
                } else {
                    1.0
                }
            }
            OutroShape::SharpDrop(tail) => {
                if t >= dur - tail {
                    let dt = t - (dur - tail);
                    0.22 * (-dt * 1.1).exp()
                } else {
                    1.0
                }
            }
        };

        // Section energy contour (intro -> verse -> loud chorus -> outro)
        let section_mod = if t < 12.0 {
            0.78
        } else if t < dur - 20.0 {
            1.05
        } else {
            0.85
        };

        let env = intro_env * outro_env * section_mod;

        // Bassline (changes note every bar if BPM present, otherwise slow drone)
        let bass_f = match spec.bpm {
            Some(bpm) => {
                let bar_idx = ((t * bpm / 60.0) / 4.0).floor() as usize;
                let mult = [1.0f32, 1.122, 1.26, 0.891][bar_idx % 4];
                (f0 * 0.5) * mult
            }
            None => f0 * 0.5,
        };
        let bass = (TAU * bass_f * t).sin() * 0.22 * spec.bass_gain
            + (TAU * bass_f * 2.0 * t).sin() * 0.08 * spec.bass_gain;

        // Harmonic chord pad (root + 5th + octave, slight stereo detune)
        let chord_l = (TAU * f0 * t).sin() * 0.09
            + (TAU * f0 * 1.498 * t).sin() * 0.07
            + (TAU * f0 * 2.0 * t).sin() * 0.05 * spec.brightness;
        let chord_r = (TAU * (f0 * 1.003) * t).sin() * 0.09
            + (TAU * (f0 * 1.501) * t).sin() * 0.07
            + (TAU * (f0 * 2.004) * t).sin() * 0.05 * spec.brightness;

        // Harmonic vocal-formant melody (400-2800 Hz with vibrato, triggers VocalActivityAnalysis!)
        let vocal_on = spec.vocal_spans.iter().any(|&(s, e)| t >= s && t < e);
        let vocal = if vocal_on {
            let vib = 1.0 + 0.015 * (TAU * 5.5 * t).sin();
            let vf = 330.0 * vib * (1.0 + 0.12 * (TAU * 0.35 * t).sin());
            let mut v = 0.0f32;
            // Rich harmonic stack in vocal band (330..2640 Hz)
            for h in 1..=7 {
                let w = match h {
                    2 | 3 => 0.13,
                    4 | 5 => 0.10,
                    _ => 0.05,
                };
                v += (TAU * vf * h as f32 * t).sin() * w;
            }
            v
        } else {
            0.0
        };

        let idx = frame * spec.channels;
        if spec.channels == 1 {
            let mix = (pcm[idx] + bass + 0.5 * (chord_l + chord_r) + vocal) * env * master_gain;
            pcm[idx] = (mix * 0.65).tanh();
        } else {
            let l = (pcm[idx] + bass + chord_l + vocal) * env * master_gain;
            let r = (pcm[idx + 1] + bass + chord_r + vocal) * env * master_gain;
            pcm[idx] = (l * 0.65).tanh();
            pcm[idx + 1] = (r * 0.65).tanh();
        }
    }

    pcm
}

/// Build the 12-pair stratified pilot corpus covering every scenario in the research plan.
pub fn build_pilot_corpus(format: OutputFormat) -> Result<Vec<PreparedPairSources>> {
    let specs: Vec<(&str, &str, SynthTrackSpec, SynthTrackSpec)> = vec![
        // 01. Clean BeatMix, close tempo (122 -> 125 BPM)
        (
            "pair_01_beatmix_close",
            "beatmix_close_tempo",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(122.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(12.0, 44.0)],
                outro: OutroShape::Steady,
                base_freq: 130.81,
                bass_gain: 1.0,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 101,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(125.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(20.0, 52.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 1.0,
                brightness: 1.1,
                gain_db: -2.5,
                seed: 102,
            },
        ),
        // 02. Wide tempo glide BeatMix (120 -> 128 BPM, ~6.7% stretch)
        (
            "pair_02_beatmix_wide_glide",
            "beatmix_wide_glide",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(120.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(8.0, 42.0)],
                outro: OutroShape::Steady,
                base_freq: 110.0,
                bass_gain: 1.25,
                brightness: 0.9,
                gain_db: -1.5,
                seed: 201,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(128.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(18.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 123.47,
                bass_gain: 1.25,
                brightness: 1.2,
                gain_db: -1.5,
                seed: 202,
            },
        ),
        // 03. Half-time / double-time fold (174 -> 90 BPM)
        (
            "pair_03_halftime_fold",
            "beatmix_halftime_fold",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(174.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 44.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 1.1,
                brightness: 1.3,
                gain_db: -2.0,
                seed: 301,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(90.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(20.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 1.0,
                brightness: 0.9,
                gain_db: -3.0,
                seed: 302,
            },
        ),
        // 04. Tight vocal clash constraints (A sings late, B enters singing early)
        (
            "pair_04_vocal_tight",
            "vocal_dense",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(124.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 57.5)],
                outro: OutroShape::Steady,
                base_freq: 130.81,
                bass_gain: 0.9,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 401,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(124.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(4.5, 48.0)],
                outro: OutroShape::Steady,
                base_freq: 164.81,
                bass_gain: 0.9,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 402,
            },
        ),
        // 05. Long instrumental intro skip (B vocals start at 26s)
        (
            "pair_05_long_intro",
            "long_intro",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(126.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(12.0, 44.0)],
                outro: OutroShape::Steady,
                base_freq: 110.0,
                bass_gain: 1.0,
                brightness: 1.1,
                gain_db: -2.0,
                seed: 501,
            },
            SynthTrackSpec {
                duration_s: 72.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(126.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(28.0, 60.0)],
                outro: OutroShape::Steady,
                base_freq: 130.81,
                bass_gain: 1.0,
                brightness: 0.85,
                gain_db: -2.0,
                seed: 502,
            },
        ),
        // 06. Gradual fade-out decay on A
        (
            "pair_06_fadeout_decay",
            "fadeout_outro",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(118.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 44.0)],
                outro: OutroShape::FadeOut(12.0),
                base_freq: 123.47,
                bass_gain: 1.0,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 601,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(120.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(16.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 138.59,
                bass_gain: 1.0,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 602,
            },
        ),
        // 07. Tempo gap beyond +/- 8% (128 -> 100 BPM -> Blend across tempo gap)
        (
            "pair_07_tempo_gap",
            "tempo_gap_blend",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(128.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 44.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 1.1,
                brightness: 1.2,
                gain_db: -2.0,
                seed: 701,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(100.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(18.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 110.0,
                bass_gain: 1.1,
                brightness: 0.8,
                gain_db: -2.0,
                seed: 702,
            },
        ),
        // 08. Unsteady / jittered grid (tests stability gating between PLACE & MIX)
        (
            "pair_08_unsteady_grid",
            "unsteady_grid",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(120.0),
                beat_jitter: 0.14,
                quiet_intro_s: 0.0,
                vocal_spans: &[(12.0, 46.0)],
                outro: OutroShape::Steady,
                base_freq: 130.81,
                bass_gain: 0.9,
                brightness: 1.0,
                gain_db: -2.5,
                seed: 801,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(122.0),
                beat_jitter: 0.14,
                quiet_intro_s: 0.0,
                vocal_spans: &[(16.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 0.9,
                brightness: 1.0,
                gain_db: -2.5,
                seed: 802,
            },
        ),
        // 09. RingOut: A drops with short 2.5s tail + B has 2.2s quiet lead-in before full arrival
        (
            "pair_09_ringout_arrival",
            "ringout_drop_arrival",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: None,
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 48.0)],
                outro: OutroShape::SharpDrop(2.5),
                base_freq: 123.47,
                bass_gain: 1.1,
                brightness: 0.9,
                gain_db: -1.5,
                seed: 901,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(132.0),
                beat_jitter: 0.0,
                quiet_intro_s: 2.2,
                vocal_spans: &[(16.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 164.81,
                bass_gain: 1.2,
                brightness: 1.2,
                gain_db: -1.5,
                seed: 902,
            },
        ),
        // 10. Hard ending + tempo gap (abrupt outro / echo candidate)
        (
            "pair_10_hard_ending",
            "hard_outro",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(130.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 44.0)],
                outro: OutroShape::HardCut,
                base_freq: 138.59,
                bass_gain: 1.0,
                brightness: 1.3,
                gain_db: -1.5,
                seed: 1001,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(104.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(18.0, 50.0)],
                outro: OutroShape::Steady,
                base_freq: 110.0,
                bass_gain: 1.0,
                brightness: 0.9,
                gain_db: -2.0,
                seed: 1002,
            },
        ),
        // 11. Gridless ambient fallback (no beat grids on either side!)
        (
            "pair_11_gridless_ambient",
            "gridless_fallback",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: None,
                beat_jitter: 0.0,
                quiet_intro_s: 3.0,
                vocal_spans: &[],
                outro: OutroShape::FadeOut(8.0),
                base_freq: 110.0,
                bass_gain: 0.6,
                brightness: 0.6,
                gain_db: -4.0,
                seed: 1101,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: None,
                beat_jitter: 0.0,
                quiet_intro_s: 2.0,
                vocal_spans: &[],
                outro: OutroShape::FadeOut(6.0),
                base_freq: 146.83,
                bass_gain: 0.6,
                brightness: 0.7,
                gain_db: -3.5,
                seed: 1102,
            },
        ),
        // 12. Mixed input format: 44.1 kHz Mono A -> 48 kHz Stereo B (verifies resampler & upmix!)
        (
            "pair_12_mixed_format_44k_mono",
            "mixed_format_beatmix",
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 44_100,
                channels: 1,
                bpm: Some(124.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(10.0, 42.0)],
                outro: OutroShape::Steady,
                base_freq: 130.81,
                bass_gain: 1.1,
                brightness: 1.0,
                gain_db: -2.0,
                seed: 1201,
            },
            SynthTrackSpec {
                duration_s: 64.0,
                sample_rate: 48_000,
                channels: 2,
                bpm: Some(126.0),
                beat_jitter: 0.0,
                quiet_intro_s: 0.0,
                vocal_spans: &[(18.0, 52.0)],
                outro: OutroShape::Steady,
                base_freq: 146.83,
                bass_gain: 1.1,
                brightness: 1.0,
                gain_db: -2.5,
                seed: 1202,
            },
        ),
    ];

    let mut pairs = Vec::with_capacity(specs.len());
    for (id, stratum, a_spec, b_spec) in specs {
        let a_pcm = synth_track(a_spec);
        let b_pcm = synth_track(b_spec);
        let prepared = PreparedPairSources::from_raw_pcm(
            id,
            stratum,
            &a_pcm,
            a_spec.sample_rate,
            a_spec.channels,
            None,
            &b_pcm,
            b_spec.sample_rate,
            b_spec.channels,
            None,
            format,
        )?;
        pairs.push(prepared);
    }
    Ok(pairs)
}
