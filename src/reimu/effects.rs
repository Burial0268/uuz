//! Biquad filter & overlap safety limiter ported faithfully from SPlayer `audio-backend/src/effects/mod.rs`.

use super::types::LimiterConfig;

const MIN_GAIN_DB: f32 = -48.0;

#[inline]
pub fn db_to_gain(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

#[derive(Clone, Copy, Debug)]
pub struct LimiterRuntime {
    threshold_gain: f32,
    ceiling_gain: f32,
    release_coeff: f32,
    pub gain: f32,
    pub min_gain_seen: f32,
    pub active_frames: usize,
    pub total_frames: usize,
}

impl LimiterRuntime {
    pub fn new(config: LimiterConfig, sample_rate: f32) -> Self {
        let ceiling_db = config.ceiling_db.clamp(MIN_GAIN_DB, 0.0);
        let threshold_db = config.threshold_db.clamp(MIN_GAIN_DB, ceiling_db);
        let release_ms = config.release_ms.clamp(5.0, 2_000.0);
        let release_samples = (release_ms * 0.001 * sample_rate.max(1.0)).max(1.0);
        let release_coeff = 1.0 - (-1.0 / release_samples).exp();

        Self {
            threshold_gain: db_to_gain(threshold_db),
            ceiling_gain: db_to_gain(ceiling_db),
            release_coeff,
            gain: 1.0,
            min_gain_seen: 1.0,
            active_frames: 0,
            total_frames: 0,
        }
    }

    #[inline]
    pub fn process_interleaved(&mut self, samples: &mut [f32], channels: usize) {
        for frame in samples.chunks_exact_mut(channels) {
            let mut peak = 0.0f32;
            for sample in frame.iter() {
                peak = peak.max(sample.abs());
            }

            let target_gain = if peak > self.threshold_gain && peak > 0.0 {
                (self.ceiling_gain / peak).min(1.0)
            } else {
                1.0
            };

            if target_gain < self.gain {
                self.gain = target_gain;
            } else {
                self.gain += (1.0 - self.gain) * self.release_coeff;
            }

            self.total_frames += 1;
            if self.gain < 0.999 {
                self.active_frames += 1;
                self.min_gain_seen = self.min_gain_seen.min(self.gain);
            }

            if self.gain != 1.0 {
                for sample in frame {
                    *sample *= self.gain;
                }
            }
        }
    }

    #[inline]
    pub fn release_interleaved(&mut self, samples: &mut [f32], channels: usize) {
        for frame in samples.chunks_exact_mut(channels) {
            self.gain += (1.0 - self.gain) * self.release_coeff;
            for sample in frame {
                *sample *= self.gain;
            }
        }
    }

    pub fn max_reduction_db(&self) -> f32 {
        if self.min_gain_seen >= 1.0 {
            0.0
        } else {
            -20.0 * self.min_gain_seen.max(1e-6).log10()
        }
    }

    pub fn active_ratio(&self) -> f32 {
        if self.total_frames == 0 {
            0.0
        } else {
            self.active_frames as f32 / self.total_frames as f32
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeffs {
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    pub fn is_identity(&self) -> bool {
        self.b0 == 1.0 && self.b1 == 0.0 && self.b2 == 0.0 && self.a1 == 0.0 && self.a2 == 0.0
    }

    pub fn peaking(sample_rate: f32, frequency: f32, q: f32, gain_db: f32) -> Self {
        let a = db_to_gain(gain_db).sqrt();
        let omega = std::f32::consts::TAU * frequency / sample_rate;
        let (sin, cos) = omega.sin_cos();
        let alpha = sin / (2.0 * q);

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos;
        let a2 = 1.0 - alpha / a;

        Self::normalize(b0, b1, b2, a0, a1, a2)
    }

    pub fn low_shelf(sample_rate: f32, frequency: f32, q: f32, gain_db: f32) -> Self {
        let a = db_to_gain(gain_db).sqrt();
        let omega = std::f32::consts::TAU * frequency / sample_rate;
        let (sin, cos) = omega.sin_cos();
        let beta = a.sqrt() / q;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos + beta * sin);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos - beta * sin);
        let a0 = (a + 1.0) + (a - 1.0) * cos + beta * sin;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos);
        let a2 = (a + 1.0) + (a - 1.0) * cos - beta * sin;

        Self::normalize(b0, b1, b2, a0, a1, a2)
    }

    pub fn high_shelf(sample_rate: f32, frequency: f32, q: f32, gain_db: f32) -> Self {
        let a = db_to_gain(gain_db).sqrt();
        let omega = std::f32::consts::TAU * frequency / sample_rate;
        let (sin, cos) = omega.sin_cos();
        let beta = a.sqrt() / q;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos + beta * sin);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos - beta * sin);
        let a0 = (a + 1.0) - (a - 1.0) * cos + beta * sin;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos);
        let a2 = (a + 1.0) - (a - 1.0) * cos - beta * sin;

        Self::normalize(b0, b1, b2, a0, a1, a2)
    }

    pub fn low_pass(sample_rate: f32, frequency: f32, q: f32) -> Self {
        let omega = std::f32::consts::TAU * frequency / sample_rate;
        let (sin, cos) = omega.sin_cos();
        let alpha = sin / (2.0 * q);
        let b0 = (1.0 - cos) / 2.0;
        Self::normalize(b0, 1.0 - cos, b0, 1.0 + alpha, -2.0 * cos, 1.0 - alpha)
    }

    fn normalize(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        let inv_a0 = if a0.abs() > f32::EPSILON {
            1.0 / a0
        } else {
            1.0
        };
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct BiquadState {
    z1: f32,
    z2: f32,
}

impl BiquadState {
    #[inline]
    pub fn process(&mut self, coeffs: BiquadCoeffs, input: f32) -> f32 {
        let output = coeffs.b0 * input + self.z1;
        self.z1 = coeffs.b1 * input - coeffs.a1 * output + self.z2;
        self.z2 = coeffs.b2 * input - coeffs.a2 * output;
        output
    }
}
