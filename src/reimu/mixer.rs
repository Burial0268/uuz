//! Offline block mixer ported faithfully from SPlayer `audio-backend/src/player/mixer.rs`.
//! Implements exact `FadeStyle`, `BassSwap`, `BandMorph`, `EchoOut`, `fade_gains`, `fade_filters`,
//! overlap safety limiter, and echo tail lifecycle without any device/thread coupling.

use serde::{Deserialize, Serialize};

use super::effects::{BiquadCoeffs, BiquadState, LimiterRuntime};
use super::types::{CrossfadeCurve, LimiterConfig};

pub const MIX_BLOCK_FRAMES: usize = 512;
pub const CROSSFADE_RAMP_FRAMES: usize = 64;
pub const BASS_SWAP_HZ: f32 = 180.0;
pub const BASS_SWAP_KILL_DB: f32 = -12.0;
pub const MORPH_LOW_HZ: f32 = 300.0;
pub const MORPH_MID_HZ: f32 = 1_100.0;
pub const MORPH_MID_Q: f32 = 0.7;
pub const MORPH_HIGH_HZ: f32 = 4_000.0;
pub const ECHO_MAX_DELAY: f32 = 0.55;
const ECHO_FLOOR: f32 = 1e-4;
const BASS_SWAP_MAX_CHANNELS: usize = 8;
pub const OVERLAP_LIMIT_DB: f32 = -0.26;
pub const OVERLAP_LIMIT_RELEASE_MS: f32 = 120.0;
const FADE_EDGE: f32 = 0.06;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EchoOut {
    pub delay: f32,
    pub feedback: f32,
    pub cutoff_hz: f32,
    pub wet: f32,
    pub start: f32,
    pub attack: f32,
    pub duration: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BandMorph {
    pub db: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FadeStyle {
    Blend,
    Handoff(f32),
    BeatMix(f32),
    RingOut {
        handoff: f32,
        landed: f32,
    },
    /// Folia-inspired plateau mix (`together` in [0.0, 0.7]): holds both decks at equal power
    /// `cos(pi/4)` during the middle plateau so `BassSwap` executes as a true DJ mix rather
    /// than a continuous volume fade, with zero extra headroom cost (`cos^2 + sin^2 == 1`).
    PlateauMix {
        handoff: f32,
        together: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BassSwap {
    pub start: f32,
    pub end: f32,
}

impl BassSwap {
    pub const MIDDLE: Self = Self {
        start: 0.4,
        end: 0.6,
    };

    pub fn shelf_db(self, progress: f32) -> (f32, f32) {
        let x = ((progress - self.start) / (self.end - self.start).max(1e-6)).clamp(0.0, 1.0);
        let s = smootherstep(x);
        (BASS_SWAP_KILL_DB * s, BASS_SWAP_KILL_DB * (1.0 - s))
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CrossfadeParams {
    pub curve: CrossfadeCurve,
    pub incoming_gain: f32,
    pub outgoing_gain: f32,
    pub overlap_headroom_db: f32,
    pub in_shape: f32,
    pub out_shape: f32,
    pub bass_swap: Option<BassSwap>,
    pub morph: Option<BandMorph>,
    pub echo: Option<EchoOut>,
    pub style: FadeStyle,
}

impl Default for CrossfadeParams {
    fn default() -> Self {
        Self {
            curve: CrossfadeCurve::EqualPower,
            incoming_gain: 1.0,
            outgoing_gain: 1.0,
            overlap_headroom_db: -0.8,
            in_shape: 1.0,
            out_shape: 1.0,
            bass_swap: None,
            morph: None,
            echo: None,
            style: FadeStyle::Blend,
        }
    }
}

pub fn eased_progress(t: f32) -> f32 {
    use std::f32::consts::PI;
    let t = t.clamp(0.0, 1.0);
    if t > 0.5 {
        return 1.0 - eased_progress(1.0 - t);
    }
    let speed = 1.0 / (1.0 - FADE_EDGE);
    if t < FADE_EDGE {
        speed * (0.5 * t - FADE_EDGE / (2.0 * PI) * (PI * t / FADE_EDGE).sin())
    } else {
        speed * (t - 0.5 * FADE_EDGE)
    }
}

pub fn smootherstep(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn soft_power_cap(x: f32) -> f32 {
    if x <= 1.0 {
        x
    } else {
        1.0 + 0.1 * (1.0 - (-(x - 1.0) / 0.1).exp())
    }
}

pub fn fade_gains(progress: f32, params: CrossfadeParams) -> (f32, f32) {
    use std::f32::consts::FRAC_PI_2;
    let t = progress.clamp(0.0, 1.0);
    let release = |handoff: f32| {
        let h = handoff.clamp(0.05, 0.95);
        let r = ((t - h) / (1.0 - h)).max(0.0);
        (h, r, (eased_progress(1.0 - r) * FRAC_PI_2).sin())
    };
    let rise = |share: f32| (eased_progress(share) * FRAC_PI_2).sin();
    let (out_vol, in_vol) = match params.style {
        FadeStyle::Blend => return balanced_crossfade_gains(t, params),
        FadeStyle::Handoff(handoff) => {
            let (h, r, out) = release(handoff);
            let inc = if t < h {
                0.6 * rise(t / h)
            } else {
                0.6 + 0.4 * rise(r)
            };
            (out, inc)
        }
        FadeStyle::BeatMix(handoff) => {
            let (h, _, out) = release(handoff);
            (out, rise(t / h))
        }
        FadeStyle::RingOut { handoff, landed } => {
            let (_, _, out) = release(handoff);
            let inc = rise((t / landed.clamp(0.05, 1.0)).min(1.0));
            return (
                out.max(0.0) * params.outgoing_gain.clamp(0.0, 2.0),
                inc.max(0.0) * params.incoming_gain.clamp(0.0, 2.0),
            );
        }
        FadeStyle::PlateauMix { handoff, together } => {
            use std::f32::consts::FRAC_PI_4;
            let width = together.clamp(0.0, 0.7);
            if width <= 1e-4 {
                return balanced_crossfade_gains(t, params);
            }
            let p0 =
                (handoff.clamp(0.15, 0.85) - width * 0.5).clamp(0.05, (0.95 - width).max(0.05));
            let p1 = (p0 + width).min(0.95);
            let angle = if t < p0 {
                FRAC_PI_4 * eased_progress(t / p0.max(1e-6))
            } else if t <= p1 {
                FRAC_PI_4
            } else {
                FRAC_PI_4 + FRAC_PI_4 * eased_progress((t - p1) / (1.0 - p1).max(1e-6))
            };
            (angle.cos(), angle.sin())
        }
    };
    balance(t, out_vol, in_vol, params)
}

fn balanced_crossfade_gains(progress: f32, params: CrossfadeParams) -> (f32, f32) {
    let t = progress.clamp(0.0, 1.0);
    let (out_vol, in_vol) = crossfade_values(t, &params);
    balance(t, out_vol, in_vol, params)
}

fn balance(t: f32, out_vol: f32, in_vol: f32, params: CrossfadeParams) -> (f32, f32) {
    let outgoing_target = params.outgoing_gain.clamp(0.0, 2.0);
    let incoming_target = params.incoming_gain.clamp(0.0, 2.0);
    let mut out_gain = out_vol.max(0.0) * outgoing_target;
    let mut in_gain = in_vol.max(0.0) * incoming_target;

    let current_power = out_gain * out_gain + in_gain * in_gain;
    if current_power > 1e-8 {
        let w = eased_progress(t);
        let target_power =
            outgoing_target * outgoing_target * (1.0 - w) + incoming_target * incoming_target * w;
        let power_scale = (target_power.max(0.0) / current_power).sqrt();
        let overlap_shape = (t * std::f32::consts::PI).sin().powi(2);
        let headroom_scale = 10f32.powf((params.overlap_headroom_db * overlap_shape) / 20.0);
        let scale = soft_power_cap(power_scale) * headroom_scale;
        out_gain *= scale;
        in_gain *= scale;
    }
    (out_gain, in_gain)
}

fn crossfade_values(progress: f32, params: &CrossfadeParams) -> (f32, f32) {
    use std::f32::consts::FRAC_PI_2;
    let t = progress.clamp(0.0, 1.0);
    let (rest, done) = match params.curve {
        CrossfadeCurve::Linear | CrossfadeCurve::EqualPower => {
            (eased_progress(1.0 - t), eased_progress(t))
        }
        CrossfadeCurve::SCurve => (smootherstep(1.0 - t), smootherstep(t)),
    };
    let (mut out_vol, mut in_vol) = match params.curve {
        CrossfadeCurve::Linear => (rest, done),
        CrossfadeCurve::EqualPower | CrossfadeCurve::SCurve => {
            ((rest * FRAC_PI_2).sin(), (done * FRAC_PI_2).sin())
        }
    };
    if params.in_shape == 1.0 && params.out_shape == 1.0 {
        return (out_vol, in_vol);
    }
    if params.out_shape != 1.0 {
        out_vol = out_vol.max(0.0).powf(params.out_shape);
    }
    if params.in_shape != 1.0 {
        in_vol = in_vol.max(0.0).powf(params.in_shape);
    }
    if params.curve != CrossfadeCurve::Linear {
        let power = out_vol * out_vol + in_vol * in_vol;
        if power > 1e-8 {
            let scale = power.sqrt().recip();
            out_vol *= scale;
            in_vol *= scale;
        }
    }
    (out_vol, in_vol)
}

#[derive(Clone, Copy)]
struct EchoRuntime {
    channels: usize,
    feedback: f32,
    lpf: BiquadCoeffs,
    lpf_state: [BiquadState; BASS_SWAP_MAX_CHANNELS],
    len: usize,
    pos: usize,
    gain: f32,
    attack_step: f32,
    decay_ratio: f32,
    rise_from: usize,
    rise_to: usize,
    frames: usize,
    elapsed: usize,
}

impl EchoRuntime {
    fn new(echo: EchoOut, rate: u32, channels: usize, line: &mut [f32]) -> Option<Self> {
        let rate_f = rate as f32;
        let delay_frames = (echo.delay.clamp(0.01, ECHO_MAX_DELAY) * rate_f) as usize;
        let len = delay_frames * channels;
        if channels == 0 || channels > BASS_SWAP_MAX_CHANNELS || len == 0 || len > line.len() {
            return None;
        }
        line[..len].fill(0.0);
        let rise_from = (echo.start.max(0.0) * rate_f) as usize;
        let attack_frames = ((echo.attack * rate_f) as usize).max(1);
        let frames =
            rise_from + ((echo.duration.max(0.05) * rate_f) as usize).max(attack_frames + 1);
        let wet = echo.wet.max(ECHO_FLOOR);
        Some(Self {
            channels,
            feedback: echo.feedback.clamp(0.0, 0.9),
            lpf: BiquadCoeffs::low_pass(rate_f, echo.cutoff_hz.clamp(200.0, rate_f * 0.45), 0.7),
            lpf_state: Default::default(),
            len,
            pos: 0,
            gain: 0.0,
            attack_step: wet / attack_frames as f32,
            decay_ratio: (ECHO_FLOOR / wet)
                .powf(1.0 / (frames - rise_from - attack_frames).max(1) as f32),
            rise_from,
            rise_to: rise_from + attack_frames,
            frames,
            elapsed: 0,
        })
    }

    #[inline(always)]
    fn tap(&mut self, line: &mut [f32], channel: usize, input: f32) -> f32 {
        let i = self.pos + channel;
        let delayed = line[i];
        line[i] = input + delayed * self.feedback;
        let out = self.lpf_state[channel].process(self.lpf, delayed) * self.gain;
        if channel + 1 == self.channels {
            self.pos += self.channels;
            if self.pos >= self.len {
                self.pos = 0;
            }
            self.elapsed += 1;
            if self.elapsed > self.rise_to {
                self.gain *= self.decay_ratio;
            } else if self.elapsed > self.rise_from {
                self.gain += self.attack_step;
            }
        }
        out
    }

    fn done(&self) -> bool {
        self.elapsed >= self.frames
    }
}

fn segment_filters(
    params: CrossfadeParams,
    progress: f32,
    rate: f32,
) -> (usize, [BiquadCoeffs; 3], [BiquadCoeffs; 3]) {
    let swap_shelves = |swap: BassSwap| {
        let (out_db, in_db) = swap.shelf_db(progress);
        let shelf = |db: f32| {
            if db == 0.0 {
                BiquadCoeffs::IDENTITY
            } else {
                BiquadCoeffs::low_shelf(rate, BASS_SWAP_HZ, 0.707, db)
            }
        };
        (shelf(out_db), shelf(in_db))
    };
    let morph = params.morph.map_or([0.0; 3], |m| m.db);
    let active = [
        params.bass_swap.is_some() || morph[0] != 0.0,
        morph[1] != 0.0,
        morph[2] != 0.0,
    ];
    let lean = (eased_progress(progress), eased_progress(1.0 - progress));
    let band = |db: f32, design: &dyn Fn(f32) -> BiquadCoeffs| {
        let side = |d: f32| {
            if d == 0.0 {
                BiquadCoeffs::IDENTITY
            } else {
                design(d)
            }
        };
        (side(db * lean.0), side(-db * lean.1))
    };
    let low = match params.bass_swap {
        Some(swap) => swap_shelves(swap),
        None => band(morph[0], &|db| {
            BiquadCoeffs::low_shelf(rate, MORPH_LOW_HZ, 0.707, db)
        }),
    };
    let mid = band(morph[1], &|db| {
        BiquadCoeffs::peaking(rate, MORPH_MID_HZ, MORPH_MID_Q, db)
    });
    let high = band(morph[2], &|db| {
        BiquadCoeffs::high_shelf(rate, MORPH_HIGH_HZ, 0.707, db)
    });

    let (mut out_c, mut in_c) = ([BiquadCoeffs::IDENTITY; 3], [BiquadCoeffs::IDENTITY; 3]);
    let mut stages = 0;
    for (stage, on) in [low, mid, high].into_iter().zip(active) {
        if on {
            (out_c[stages], in_c[stages]) = stage;
            stages += 1;
        }
    }
    (stages, out_c, in_c)
}

pub struct OfflineMixResult {
    pub pcm: Vec<f32>,
    /// The fade window of each deck before the limiter, if requested. A includes its echo.
    pub a_only: Vec<f32>,
    pub b_only: Vec<f32>,
    pub rendered_frames: usize,
    pub outgoing_frames_consumed: usize,
    pub incoming_frames_consumed: usize,
    pub limiter_max_reduction_db: f32,
    pub limiter_active_ratio: f32,
}

/// Deterministic offline equivalent of SPlayer's `MixerWorker::mix_block` over a lead-in,
/// crossfade, and post-fade tail, matching 64-frame gain/filter segments, echo-out + echo tail,
/// and overlap limiter release semantics.
#[allow(clippy::too_many_arguments)]
pub fn render_offline_mix(
    outgoing_pcm: &[f32],
    incoming_pcm: &[f32],
    sample_rate: u32,
    channels: usize,
    lead_frames: usize,
    fade_frames: usize,
    tail_frames: usize,
    params: CrossfadeParams,
    isolate_fade: bool,
) -> OfflineMixResult {
    let total_frames = lead_frames + fade_frames + tail_frames;
    let mut out = Vec::with_capacity(total_frames * channels);
    let (mut a_only, mut b_only) = (Vec::new(), Vec::new());
    let mut a_pos = 0usize; // in frames
    let mut b_pos = 0usize; // in frames
    let a_total = outgoing_pcm.len() / channels;
    let b_total = incoming_pcm.len() / channels;

    // 1. Lead-in: A only at outgoing_gain.
    let lead = lead_frames.min(a_total);
    for f in 0..lead {
        let idx = f * channels;
        for c in 0..channels {
            out.push(outgoing_pcm[idx + c] * params.outgoing_gain);
        }
    }
    a_pos += lead;
    // If A ran short during lead-in, stop cleanly (do not zero-pad silently).
    if lead < lead_frames {
        return OfflineMixResult {
            rendered_frames: out.len() / channels,
            pcm: out,
            a_only,
            b_only,
            outgoing_frames_consumed: a_pos,
            incoming_frames_consumed: b_pos,
            limiter_max_reduction_db: 0.0,
            limiter_active_ratio: 0.0,
        };
    }

    // 2. Crossfade state.
    let mut echo_line = if params.echo.is_some() {
        let max_frames = (ECHO_MAX_DELAY * sample_rate as f32).ceil() as usize + 1;
        vec![0.0f32; max_frames * channels]
    } else {
        Vec::new()
    };
    let mut echo = params
        .echo
        .and_then(|e| EchoRuntime::new(e, sample_rate, channels, &mut echo_line));

    let mut limiter = LimiterRuntime::new(
        LimiterConfig {
            enabled: true,
            threshold_db: OVERLAP_LIMIT_DB,
            ceiling_db: OVERLAP_LIMIT_DB,
            release_ms: OVERLAP_LIMIT_RELEASE_MS,
        },
        sample_rate as f32,
    );

    let mut filter_state = [[[BiquadState::default(); 3]; BASS_SWAP_MAX_CHANNELS]; 2];
    let mut elapsed_frames = 0usize;
    let fade_total = fade_frames.max(1);
    let mut seg_a = vec![0.0f32; CROSSFADE_RAMP_FRAMES * channels];
    let mut seg_b = seg_a.clone();

    while elapsed_frames < fade_frames {
        let seg = (fade_frames - elapsed_frames).min(CROSSFADE_RAMP_FRAMES);
        let p0 = elapsed_frames as f32 / fade_total as f32;
        let p1 = (elapsed_frames + seg) as f32 / fade_total as f32;
        let (out_g0, in_g0) = fade_gains(p0, params);
        let (out_g1, in_g1) = fade_gains(p1, params);
        let out_step = (out_g1 - out_g0) / seg as f32;
        let in_step = (in_g1 - in_g0) / seg as f32;

        let mid_p = 0.5 * (p0 + p1);
        let (stages, out_coeffs, in_coeffs) = segment_filters(params, mid_p, sample_rate as f32);

        // A deck that has run out continues as silence, so that its filters ring out.
        let mut load = |deck: &mut Vec<f32>, pcm: &[f32], pos: &mut usize, side: usize| {
            let frames = seg.min(pcm.len() / channels - *pos);
            deck.clear();
            deck.extend_from_slice(&pcm[*pos * channels..(*pos + frames) * channels]);
            deck.resize(seg * channels, 0.0);
            *pos += frames;
            let coeffs = [&out_coeffs, &in_coeffs][side];
            for (s, coeffs) in coeffs[..stages].iter().enumerate() {
                if coeffs.is_identity() {
                    continue;
                }
                for c in 0..channels.min(BASS_SWAP_MAX_CHANNELS) {
                    let state = &mut filter_state[side][c][s];
                    for sample in deck.iter_mut().skip(c).step_by(channels) {
                        *sample = state.process(*coeffs, *sample);
                    }
                }
            }
        };
        load(&mut seg_a, outgoing_pcm, &mut a_pos, 0);
        load(&mut seg_b, incoming_pcm, &mut b_pos, 1);

        let seg_start = out.len();
        for (f, (a, b)) in seg_a
            .chunks_exact_mut(channels)
            .zip(seg_b.chunks_exact_mut(channels))
            .enumerate()
        {
            let og = out_g0 + out_step * f as f32;
            let ig = in_g0 + in_step * f as f32;
            for (c, (a, b)) in a.iter_mut().zip(b).enumerate() {
                *a *= og;
                *b *= ig;
                let wet = match echo {
                    Some(ref mut e) => e.tap(&mut echo_line, c, *a),
                    None => 0.0,
                };
                out.push(*a + *b + wet);
                *a += wet;
            }
        }
        if isolate_fade {
            a_only.extend_from_slice(&seg_a);
            b_only.extend_from_slice(&seg_b);
        }
        if echo.as_ref().is_some_and(EchoRuntime::done) {
            echo = None;
        }
        limiter.process_interleaved(&mut out[seg_start..], channels);
        elapsed_frames += seg;
    }

    // 3. Post-fade tail: B at incoming_gain + echo tail + overlap limiter release.
    let mut tail_done = 0usize;
    while tail_done < tail_frames && b_pos < b_total {
        let seg = (tail_frames - tail_done)
            .min(MIX_BLOCK_FRAMES)
            .min(b_total - b_pos);
        let seg_start = out.len();
        for _ in 0..seg {
            let idx = b_pos * channels;
            for c in 0..channels {
                let wet = if let Some(ref mut e) = echo {
                    e.tap(&mut echo_line, c, 0.0)
                } else {
                    0.0
                };
                out.push(incoming_pcm[idx + c] * params.incoming_gain + wet);
            }
            b_pos += 1;
        }
        if echo.as_ref().is_some_and(EchoRuntime::done) {
            echo = None;
        }
        limiter.release_interleaved(&mut out[seg_start..], channels);
        if limiter.gain >= 0.9999 {
            // Keep stats recorded; just stop scaling once recovered.
            limiter.gain = 1.0;
        }
        tail_done += seg;
    }

    OfflineMixResult {
        rendered_frames: out.len() / channels,
        pcm: out,
        a_only,
        b_only,
        outgoing_frames_consumed: a_pos,
        incoming_frames_consumed: b_pos,
        limiter_max_reduction_db: limiter.max_reduction_db(),
        limiter_active_ratio: limiter.active_ratio(),
    }
}
