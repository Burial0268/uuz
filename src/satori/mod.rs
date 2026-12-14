//! `satori` — Audio Feature Extraction (0 MB ML, pure DSP).

pub use uuz_saa::satori::*;
pub use uuz_saa::{
    EnergyAnalysis, SpectralFingerprint, TrackAnalysis, VocalActivityAnalysis, VolumeAnalysis,
    analyze_mono_samples, analyze_pcm_interleaved,
};
