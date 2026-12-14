//! `yukari` — Transition Boundary & Strategy Selection.

pub mod emotion;
pub mod folia;
pub mod genome;
pub mod melox;
pub mod plan;

pub use emotion::EmotionalArc;
pub use folia::{fold_ratio, plan_folia_simple, plan_folia_splayer_hybrid};
pub use genome::{
    CanonicalKey, CueTable, DecodedCandidate, PairPlanningContext, RecipeKind, RejectReason,
    SearchSpaceCensus, TempoChoice, TransitionGenome, canonicalize_plan, decode_and_validate,
    enumerate_search_space,
};
pub use melox::plan_melox_grid;
pub use plan::{
    CrossfadePlan, PairScore, Ride, build_time_based_plan, plan_for_pair,
    plan_for_pair_with_diagnostics, score_plan_any_grid,
};
