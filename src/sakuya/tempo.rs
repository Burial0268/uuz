//! Finite AutoMix stretching ported faithfully from SPlayer `audio-backend/src/decoder/tempo.rs`.

use signalsmith_stretch::Stretch;

pub const RATE_RANGE: std::ops::RangeInclusive<f64> = (1.0 / 1.08)..=1.08;

pub fn ease(progress: f64) -> f64 {
    let x = progress.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

pub fn glide_time(from: f64, to: f64, x0: f64, x1: f64) -> f64 {
    const N: usize = 16;
    if x1 <= x0 {
        return 0.0;
    }
    let h = (x1 - x0) / N as f64;
    let sum: f64 = (0..=N)
        .map(|i| {
            let weight = match i {
                0 | N => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight / (from + (to - from) * ease(x0 + i as f64 * h))
        })
        .sum();
    sum * h / 3.0
}

const RETIRE_SEARCH: usize = 256;
const PEAK_KNEE: f32 = 0.841_395;
const PEAK_CEILING: f32 = 0.970_510;

fn tame_peaks(samples: &mut [f32]) {
    const SPAN: f32 = PEAK_CEILING - PEAK_KNEE;
    for sample in samples {
        let magnitude = sample.abs();
        if magnitude > PEAK_KNEE {
            *sample =
                (PEAK_KNEE + SPAN * ((magnitude - PEAK_KNEE) / SPAN).tanh()).copysign(*sample);
        }
    }
}

pub struct AutoMixStretch {
    stretch: Stretch,
    channels: usize,
    pub rate: f64,
    from: f64,
    target: f64,
    ramp_frames: f64,
    history: Vec<f32>,
    retires: bool,
    emitted_frames: u64,
    priming: Vec<f32>,
    primed: bool,
    preroll: usize,
    scratch: Vec<f32>,
    zeros: Vec<f32>,
    tail: Vec<f32>,
    frame_fraction: f64,
    source_fraction: f64,
    pending_source: u64,
}

impl AutoMixStretch {
    pub fn new(channels: u16, sample_rate: u32, rate: f64) -> Self {
        Self::build(channels, sample_rate, rate, rate, false)
    }

    pub fn entry(channels: u16, sample_rate: u32, from: f64, frames: usize) -> Self {
        let mut stretch = Self::build(channels, sample_rate, from, 1.0, true);
        stretch.ramp_frames = frames as f64;
        stretch
    }

    fn build(channels: u16, sample_rate: u32, from: f64, target: f64, retires: bool) -> Self {
        assert!(RATE_RANGE.contains(&from) && RATE_RANGE.contains(&target));
        let stretch = Stretch::preset_default(u32::from(channels), sample_rate);
        let channels = channels as usize;
        let input_latency = stretch.input_latency();
        let output_latency = stretch.output_latency();
        let slowest = from.min(target).min(1.0);
        let capacity = ((input_latency + 512) as f64 / slowest).ceil() as usize + output_latency;
        let held = if retires {
            (2 * (input_latency + output_latency) + 2048) * channels
        } else {
            0
        };
        Self {
            stretch,
            channels,
            rate: from,
            from,
            target,
            ramp_frames: 0.0,
            history: Vec::with_capacity(held),
            retires,
            emitted_frames: 0,
            priming: Vec::with_capacity((input_latency + 512) * channels),
            primed: false,
            preroll: output_latency,
            scratch: Vec::with_capacity(capacity * channels),
            zeros: vec![0.0; input_latency * channels],
            tail: Vec::with_capacity(capacity * channels),
            frame_fraction: 0.0,
            source_fraction: 0.0,
            pending_source: 0,
        }
    }

    pub fn ramping(mut self, frames: usize) -> Self {
        if frames > 0 {
            self.rate = 1.0;
            self.from = 1.0;
            self.ramp_frames = frames as f64;
        }
        self
    }

    pub fn settled(&self) -> bool {
        self.retires && self.primed && self.emitted_frames as f64 >= self.ramp_frames
    }

    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> u64 {
        if self.ramp_frames > 0.0 {
            let progress = self.emitted_frames as f64 / self.ramp_frames;
            self.rate = if progress >= 1.0 {
                self.target
            } else {
                self.from + (self.target - self.from) * ease(progress)
            };
        }
        if self.retires {
            self.history.extend_from_slice(input);
            let keep = self.history.capacity() / 2;
            if self.history.len() > keep {
                self.history.drain(..self.history.len() - keep);
            }
        }
        self.pending_source += input.len() as u64;
        let input = if self.primed {
            input
        } else {
            self.priming.extend_from_slice(input);
            let latency = self.stretch.input_latency() * self.channels;
            if self.priming.len() < latency {
                return 0;
            }
            self.stretch.seek(&self.priming[..latency], self.rate);
            self.primed = true;
            &self.priming[latency..]
        };
        let exact = input.len() as f64 / self.channels as f64 / self.rate + self.frame_fraction;
        let frames = exact.floor() as usize;
        self.frame_fraction = exact - frames as f64;
        self.scratch.resize(frames * self.channels, 0.0);
        if frames > 0 {
            self.stretch.process(input, &mut self.scratch);
        }
        self.priming.clear();
        let discard = self.preroll.min(frames);
        self.preroll -= discard;
        tame_peaks(&mut self.scratch[discard * self.channels..]);
        output.extend_from_slice(&self.scratch[discard * self.channels..]);
        let source_frames = (frames - discard) as f64 * self.rate + self.source_fraction;
        let consumed =
            (source_frames.floor() as u64 * self.channels as u64).min(self.pending_source);
        self.source_fraction = source_frames - source_frames.floor();
        self.pending_source -= consumed;
        self.emitted_frames += consumed / self.channels as u64;
        consumed
    }

    pub fn retire(&mut self, input: &[f32], output: &mut Vec<f32>) -> u64 {
        debug_assert!(self.settled());
        self.history.extend_from_slice(input);
        self.pending_source += input.len() as u64;
        let pending = self.pending_source as usize;
        debug_assert!(pending <= self.history.len());
        let c = self.channels;
        let frames = input.len() / c;
        self.scratch.resize(input.len(), 0.0);
        if frames > 0 {
            self.stretch.process(input, &mut self.scratch);
        }
        tame_peaks(&mut self.scratch);
        let (start, len) = (self.history.len() - pending, self.scratch.len());
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum::<f64>()
        };
        let power = dot(&self.scratch, &self.scratch);
        let likeness = |at: usize| {
            let raw = &self.history[at..at + len];
            dot(&self.scratch, raw) / (power * dot(raw, raw)).sqrt().max(1e-12)
        };
        let (mut join, mut best) = (start, likeness(start));
        let latest = (start + RETIRE_SEARCH * c).min(self.history.len() - len);
        for at in (start.saturating_sub(RETIRE_SEARCH * c)..=latest).step_by(c) {
            let score = likeness(at);
            if score > best {
                (join, best) = (at, score);
            }
        }
        let alike = best.clamp(0.0, 1.0) as f32;
        let raw = &self.history[join..];
        for (i, (stretched, raw)) in self.scratch.iter().zip(raw).enumerate() {
            let w = (i / c) as f32 / frames as f32;
            let keep = ((1.0 - w).powi(2) + w * w + 2.0 * alike * w * (1.0 - w))
                .sqrt()
                .recip();
            output.push((stretched * (1.0 - w) + raw * w) * keep);
        }
        output.extend_from_slice(&raw[len..]);
        self.pending_source = 0;
        self.history.clear();
        pending as u64
    }

    pub fn flush(&mut self, output: &mut Vec<f32>) -> u64 {
        let pending = self.pending_source;
        if !self.primed {
            output.extend_from_slice(&self.priming);
            self.priming.clear();
            self.pending_source = 0;
            return pending;
        }
        if pending == 0 {
            return 0;
        }
        let frames = (self.stretch.input_latency() as f64 / self.rate).ceil() as usize;
        self.scratch.resize(frames * self.channels, 0.0);
        self.stretch.process(&self.zeros, &mut self.scratch);
        self.tail.clear();
        self.tail.extend_from_slice(&self.scratch);
        let offset = self.tail.len();
        self.tail
            .resize(offset + self.stretch.output_latency() * self.channels, 0.0);
        self.stretch.flush(&mut self.tail[offset..]);
        let discard = self.preroll.min(self.tail.len() / self.channels) * self.channels;
        let wanted =
            (pending as f64 / self.channels as f64 / self.rate).round() as usize * self.channels;
        let end = (discard + wanted).min(self.tail.len());
        tame_peaks(&mut self.tail[discard..end]);
        output.extend_from_slice(&self.tail[discard..end]);
        self.pending_source = 0;
        pending
    }
}
