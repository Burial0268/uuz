//! `alice` — Hybrid Evolutionary Optimizer, Fitness Objectives & Non-Neural Knowledge Distillation.

pub mod compact;
pub mod fitness;
pub mod nkd;
pub mod search;

pub use compact::{
    CompactEval, CompactFitnessMode, CompactRunResult, SimpleMethod, build_compact_space,
    run_simple_method,
};
pub use fitness::{
    FITNESS_V2_VERSION, FITNESS_V3_VERSION, FITNESS_V4_VERSION, FITNESS_V5_VERSION,
    FITNESS_V6_VERSION, FITNESS_VERSION, ProxyScoreBreakdown, ProxyWeights, ProxyWeightsV2,
    ProxyWeightsV3, ProxyWeightsV4, ProxyWeightsV5, ProxyWeightsV6, evaluate_dsp_fitness_v3,
    evaluate_dsp_fitness_v4, evaluate_dsp_fitness_v5, evaluate_proxy_fitness,
    evaluate_proxy_fitness_v2, evaluate_uuz_fitness_v6,
};
pub use nkd::{
    NKD_FEATURE_DIM, NKD_FEATURE_NAMES, NkdDatasetRow, NkdStudentModel, extract_virtual_features,
};
pub use search::{
    DeterministicRng, EvaluatedCandidate, GaParams, SearchMethod, SearchRunReport,
    run_search_method,
};
