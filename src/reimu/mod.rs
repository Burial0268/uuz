//! `reimu` — Real-time / Offline Audio Mixing & Rendering Engine.

pub mod effects;
pub mod mixer;
pub mod renderer;
pub mod resample;
pub mod types;

pub use mixer::{
    BandMorph, BassSwap, CrossfadeParams, EchoOut, FadeStyle, OVERLAP_LIMIT_DB, OfflineMixResult,
    fade_gains, render_offline_mix,
};
pub use renderer::{
    ANALYSIS_VERSION, ContextPolicy, FullMixRender, METRICS_VERSION, OutputFormat,
    PreparedPairSources, RENDERER_VERSION, RenderMetrics, RenderStatus, RenderedCandidate,
    StretchCache, compute_phrase_alignment, compute_rendered_groove_alignment,
    compute_rendered_harmonic_clash, compute_rendered_lead_clash, compute_texture_opening_score,
    compute_warp_intervention_cost, render_candidate, render_candidate_with, render_full_mix,
    write_wav_16bit,
};
pub use types::{AutoMixConfig, CrossfadeCurve, LimiterConfig};
