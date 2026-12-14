//! `sakuya` — Beat, Tempo, Downbeat & Rhythm Analysis (0 MB ML, pure DSP).
//!
//! Dual-proposal 1x + 4-harmonic autocorrelation tempo detection, parabolic peak refinement,
//! Kick + Chroma dual-evidence median downbeat voting (`beats`), and 12-slot beat-phase
//! rhythm signatures (`rhythm`).

pub(crate) mod beats;
pub mod rhythm;
