//! `sanae` — Structural Analysis & Cue Point Detection (0 MB ML, pure DSP).
//!
//! Multi-scale Foote novelty song segmentation (`sections`), bar-synchronous orchestration
//! step and texture-opening analysis (`bar_structure`), and intro/outro/mix-point structure
//! analysis (`structure`).

pub mod bar_structure;
pub mod sections;
pub(crate) mod structure;

pub use bar_structure::{BarDescriptor, BarPhraseCue, BarStructureAnalysis, analyze_bar_structure};
