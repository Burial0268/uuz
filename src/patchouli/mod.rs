//! `patchouli` — Feature Cache, Content-Addressed Render Cache, Corpus & Benchmark Database.

pub mod cache;
pub mod corpus;
pub mod report;
pub mod resources;

pub use cache::{AnalysisCache, CachedRenderEntry, RenderCache, RenderCacheKey};
pub use corpus::{CorpusManifest, PairManifestEntry, build_pilot_corpus, load_manifest_pairs};
pub use report::{
    CompactGaAblationReport, SimpleArmClip, SimpleComparisonReport, SimpleMethodSummary,
    run_compact_ga_ablation, run_simple_comparison, run_stage0_and_stage1, run_stage2_benchmark,
};
