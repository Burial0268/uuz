//! Polyphase Kaiser-windowed sinc resampler + channel mix matrix + Symphonia file decoder,
//! ported faithfully from SPlayer `audio-backend/src/decoder/{resample,convert}.rs`.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const REFERENCE_SAMPLE_RATE: u32 = 48_000;
pub const REFERENCE_CHANNELS: usize = 2;

const TAPS: usize = 32;
const HALF: usize = TAPS / 2;
const PHASES: usize = 256;
const ROLLOFF: f64 = 0.92;
const KAISER_BETA: f64 = 8.6;
const PRIME_FRAMES: usize = TAPS - HALF + 1;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = x / 2.0;
    for k in 1..=40 {
        let ratio = half_x / k as f64;
        term *= ratio * ratio;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let pi_x = std::f64::consts::PI * x;
        pi_x.sin() / pi_x
    }
}

fn build_table(input_rate: u32, output_rate: u32) -> Vec<f32> {
    let ratio = output_rate as f64 / input_rate as f64;
    let cutoff = 0.5 * ratio.min(1.0) * ROLLOFF;
    let denominator = bessel_i0(KAISER_BETA);

    let mut table = vec![0.0f32; (PHASES + 1) * TAPS];
    for phase in 0..=PHASES {
        let frac = phase as f64 / PHASES as f64;
        let row = &mut table[phase * TAPS..(phase + 1) * TAPS];
        let mut sum = 0.0f64;

        for (tap, slot) in row.iter_mut().enumerate() {
            let distance = frac + (HALF - 1) as f64 - tap as f64;
            let normalized = distance / HALF as f64;
            let window = if normalized.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0(KAISER_BETA * (1.0 - normalized * normalized).sqrt()) / denominator
            };

            let coefficient = window * 2.0 * cutoff * sinc(2.0 * cutoff * distance);
            sum += coefficient;
            *slot = coefficient as f32;
        }

        if sum.abs() > 1e-12 {
            let scale = (1.0 / sum) as f32;
            for slot in row.iter_mut() {
                *slot *= scale;
            }
        }
    }
    table
}

pub struct PolyphaseResampler {
    table: Vec<f32>,
    history: Vec<f32>,
    channels: usize,
    write_frame: usize,
    frac: f64,
    step: f64,
    primed: bool,
    flush_frames_remaining: usize,
    source_ended: bool,
}

impl PolyphaseResampler {
    pub fn new(channels: usize, input_rate: u32, output_rate: u32) -> Self {
        let channels = channels.max(1);
        Self {
            table: build_table(input_rate.max(1), output_rate.max(1)),
            history: vec![0.0; 2 * TAPS * channels],
            channels,
            write_frame: 0,
            frac: 0.0,
            step: input_rate.max(1) as f64 / output_rate.max(1) as f64,
            primed: false,
            flush_frames_remaining: HALF,
            source_ended: false,
        }
    }

    #[inline]
    fn push_frame(&mut self, frame: &[f32]) {
        let c = self.channels;
        let near = self.write_frame * c;
        let far = (self.write_frame + TAPS) * c;
        self.history[near..near + c].copy_from_slice(&frame[..c]);
        self.history[far..far + c].copy_from_slice(&frame[..c]);
        self.write_frame = (self.write_frame + 1) % TAPS;
    }

    #[inline]
    fn push_silence(&mut self) {
        let c = self.channels;
        let near = self.write_frame * c;
        let far = (self.write_frame + TAPS) * c;
        self.history[near..near + c].fill(0.0);
        self.history[far..far + c].fill(0.0);
        self.write_frame = (self.write_frame + 1) % TAPS;
    }

    #[inline]
    fn advance_input(
        &mut self,
        read: &mut impl FnMut(&mut [f32]) -> bool,
        scratch: &mut [f32],
    ) -> bool {
        if !self.source_ended {
            if read(scratch) {
                self.push_frame(scratch);
                return true;
            }
            self.source_ended = true;
        }
        if self.flush_frames_remaining == 0 {
            return false;
        }
        self.flush_frames_remaining -= 1;
        self.push_silence();
        true
    }

    pub fn next_frame(
        &mut self,
        output: &mut [f32],
        read: &mut impl FnMut(&mut [f32]) -> bool,
        scratch: &mut [f32],
    ) -> Option<()> {
        if !self.primed {
            for _ in 0..PRIME_FRAMES {
                if !self.advance_input(read, scratch) {
                    return None;
                }
            }
            self.primed = true;
        }

        while self.frac >= 1.0 {
            if !self.advance_input(read, scratch) {
                return None;
            }
            self.frac -= 1.0;
        }

        let phase_scaled = self.frac * PHASES as f64;
        let phase = phase_scaled as usize;
        let blend = (phase_scaled - phase as f64) as f32;
        let low = &self.table[phase * TAPS..phase * TAPS + TAPS];
        let high = &self.table[(phase + 1) * TAPS..(phase + 1) * TAPS + TAPS];

        let channels = self.channels;
        let window_start = self.write_frame * channels;
        let window = &self.history[window_start..window_start + TAPS * channels];

        if channels == 2 {
            let mut left = 0.0f32;
            let mut right = 0.0f32;
            for tap in 0..TAPS {
                let coefficient = low[tap] + (high[tap] - low[tap]) * blend;
                left += window[tap * 2] * coefficient;
                right += window[tap * 2 + 1] * coefficient;
            }
            output[0] = left;
            output[1] = right;
        } else {
            output.fill(0.0);
            for tap in 0..TAPS {
                let coefficient = low[tap] + (high[tap] - low[tap]) * blend;
                let frame = &window[tap * channels..tap * channels + channels];
                for (slot, &sample) in output.iter_mut().zip(frame) {
                    *slot += sample * coefficient;
                }
            }
        }

        self.frac += self.step;
        Some(())
    }
}

pub fn build_mix_matrix(input_channels: usize, output_channels: usize) -> Vec<Vec<(usize, f32)>> {
    if output_channels == 1 {
        let gain = 1.0 / input_channels as f32;
        return vec![(0..input_channels).map(|ch| (ch, gain)).collect()];
    }
    if input_channels == 1 {
        return (0..output_channels).map(|_| vec![(0, 1.0)]).collect();
    }
    if output_channels == 2 {
        let mut rows = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        if input_channels > 2 {
            let gain = 0.5 / (input_channels - 2) as f32;
            for ch in 2..input_channels {
                rows[0].push((ch, gain));
                rows[1].push((ch, gain));
            }
        }
        return rows;
    }
    let mut rows = Vec::with_capacity(output_channels);
    for out in 0..output_channels {
        if out < input_channels {
            rows.push(vec![(out, 1.0)]);
        } else {
            rows.push(Vec::new());
        }
    }
    if input_channels > output_channels {
        let extra = input_channels - output_channels;
        let gain = 0.5 / extra as f32;
        for ch in output_channels..input_channels {
            rows[ch % output_channels].push((ch, gain));
        }
    }
    rows
}

/// Convert arbitrary interleaved f32 PCM into target sample rate and channel count using
/// SPlayer's exact polyphase resampler and channel mix matrix.
pub fn convert_pcm_format(
    input: &[f32],
    in_rate: u32,
    in_channels: usize,
    out_rate: u32,
    out_channels: usize,
) -> Result<Vec<f32>> {
    if in_rate == 0 || in_channels == 0 || out_rate == 0 || out_channels == 0 {
        bail!("invalid audio format parameters");
    }
    if input.len() < in_channels {
        bail!("insufficient source PCM frames");
    }
    let usable = input.len() - (input.len() % in_channels);
    let input = &input[..usable];

    let resampled: std::borrow::Cow<'_, [f32]> = if in_rate == out_rate {
        std::borrow::Cow::Borrowed(input)
    } else {
        let mut resampler = PolyphaseResampler::new(in_channels, in_rate, out_rate);
        let mut cursor = 0usize;
        let mut read = |frame: &mut [f32]| {
            if cursor + in_channels > input.len() {
                return false;
            }
            frame.copy_from_slice(&input[cursor..cursor + in_channels]);
            cursor += in_channels;
            true
        };
        let expected_frames =
            ((input.len() / in_channels) as f64 * out_rate as f64 / in_rate as f64).ceil() as usize
                + TAPS;
        let mut out = Vec::with_capacity(expected_frames * in_channels);
        let mut frame = vec![0.0f32; in_channels];
        let mut scratch = vec![0.0f32; in_channels];
        while resampler
            .next_frame(&mut frame, &mut read, &mut scratch)
            .is_some()
        {
            out.extend_from_slice(&frame);
        }
        std::borrow::Cow::Owned(out)
    };

    if in_channels == out_channels {
        return Ok(resampled.into_owned());
    }

    let matrix = build_mix_matrix(in_channels, out_channels);
    let frames = resampled.len() / in_channels;
    let mut converted = Vec::with_capacity(frames * out_channels);
    let mut out_frame = vec![0.0f32; out_channels];
    for frame in resampled.chunks_exact(in_channels) {
        for (slot, row) in out_frame.iter_mut().zip(&matrix) {
            let mut sum = 0.0f32;
            for &(ch, gain) in row {
                sum += frame[ch] * gain;
            }
            *slot = sum;
        }
        converted.extend_from_slice(&out_frame);
    }
    Ok(converted)
}

/// Mix interleaved PCM down to mono for `uuz-saa`.
pub fn to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() * inv)
        .collect()
}

pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: usize,
    pub sha256_hex: String,
}

pub fn sha256_f32_hex(samples: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for s in samples {
        hasher.update(s.to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Decode an audio file (WAV/FLAC/MP3/AAC/OGG/PCM) using Symphonia.
/// Returns original interleaved f32 PCM, native rate, native channels, and file content SHA-256.
pub fn decode_audio_file(path: &Path) -> Result<DecodedAudio> {
    let bytes =
        std::fs::read(path).with_context(|| format!("read audio file {}", path.display()))?;
    let sha256_hex = sha256_bytes_hex(&bytes);

    let file = File::open(path).with_context(|| format!("open audio file {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .with_context(|| format!("probe audio format {}", path.display()))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("no supported audio track found")?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .context("create symphonia decoder")?;

    let mut samples = Vec::new();
    let mut sample_rate = codec_params.sample_rate.unwrap_or(0);
    let mut channels = codec_params.channels.map(|c| c.count()).unwrap_or(0);
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(err).context("read audio packet"),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                channels = spec.channels.count();
                let frames = decoded.capacity() as u64;
                let buf = match sample_buf.as_mut() {
                    Some(b) if b.capacity() >= frames as usize * channels => b,
                    _ => {
                        sample_buf = Some(SampleBuffer::<f32>::new(frames, spec));
                        sample_buf.as_mut().unwrap()
                    }
                };
                buf.copy_interleaved_ref(decoded);
                samples.extend_from_slice(buf.samples());
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => return Err(err).context("decode audio packet"),
        }
    }

    if samples.is_empty() || sample_rate == 0 || channels == 0 {
        bail!("decoded audio is empty: {}", path.display());
    }

    Ok(DecodedAudio {
        samples,
        sample_rate,
        channels,
        sha256_hex,
    })
}
