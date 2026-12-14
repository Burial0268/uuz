//! `satori` — Audio Feature Extraction (0 MB ML, pure DSP).
//!
//! Loudness/energy/spectral fingerprint (`analysis`), stereo Mid/Side + HPSS foreground
//! salience (`foreground`), Krumhansl-Kessler 24-key & Camelot compatibility (`harmony`),
//! vocal risk (`vocal`), bounded FFT (`bounded_fft`), and bounded-memory streaming (`streaming`).

pub(crate) mod analysis;
pub(crate) mod bounded_fft;
pub mod foreground;
pub mod harmony;
pub mod streaming;
pub(crate) mod vocal;

pub use foreground::{FOREGROUND_WINDOW_SECS, ForegroundAnalysis, analyze_foreground_pcm};
pub use harmony::{CamelotRelation, KeyAnalysis, KeyEstimate, camelot_relation};
pub use streaming::{MonoPcm, analyze_pcm};
