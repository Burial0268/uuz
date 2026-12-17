//! `marisa` — Complete UUZ AutoMix Framework Orchestrator.
//!
//! Connects all seven core subsystems into a unified, resource-efficient, 0 MB ML pipeline:
//! `satori` (feature extraction) + `sanae` (structure & cues) + `sakuya` (beat & tempo)
//! + `yukari` (transition boundary selection) + `alice` (HEO & NKD optimization)
//! + `reimu` (audio mixing & rendering engine) + `patchouli` (analysis & render cache).

use std::path::Path;

use anyhow::Result;

use crate::alice::{
    CompactFitnessMode, CompactRunResult, NkdStudentModel, ProxyWeightsV2, ProxyWeightsV3,
    ProxyWeightsV4, ProxyWeightsV5, ProxyWeightsV6, SimpleMethod, build_compact_space,
    run_simple_method,
};
use crate::patchouli::{AnalysisCache, RenderCache};
use crate::reimu::resample::{decode_audio_file, sha256_f32_hex};
use crate::reimu::{
    AutoMixConfig, ContextPolicy, OutputFormat, PreparedPairSources, RenderedCandidate,
    render_candidate,
};
use crate::satori::{TrackAnalysis, analyze_pcm_interleaved};
use crate::yukari::{CrossfadePlan, PairPlanningContext};

/// End-to-end UUZ AutoMix Framework facade.
pub struct MarisaFramework {
    pub config: AutoMixConfig,
    pub format: OutputFormat,
    pub fitness_mode: CompactFitnessMode,
    pub nkd_student: NkdStudentModel,
    pub analysis_cache: AnalysisCache,
    pub render_cache: RenderCache,
}

impl Default for MarisaFramework {
    fn default() -> Self {
        Self {
            config: AutoMixConfig::default(),
            format: OutputFormat::default(),
            fitness_mode: CompactFitnessMode::UuzV6,
            nkd_student: NkdStudentModel::load_or_default(Path::new("models/uuz_nkd_student.json")),
            analysis_cache: AnalysisCache::default(),
            render_cache: RenderCache::default(),
        }
    }
}

impl MarisaFramework {
    /// Select a compatible objective and student together, preserving both caches.
    pub fn try_with_fitness(
        mut self,
        mode: CompactFitnessMode,
        model_path: Option<&Path>,
    ) -> Result<Self> {
        self.nkd_student = NkdStudentModel::for_run(model_path, mode == CompactFitnessMode::UuzV7)?;
        self.fitness_mode = mode;
        Ok(self)
    }

    /// Legacy 20-feature loader with a fallback prior. Use `try_with_fitness` for v7.
    pub fn with_nkd_student(mut self, model_path: &Path) -> Self {
        self.nkd_student = NkdStudentModel::load_or_default(model_path);
        self
    }

    /// Analyze interleaved PCM with content-addressed `patchouli::AnalysisCache` reuse.
    pub fn analyze_pcm(
        &mut self,
        interleaved: &[f32],
        sample_rate: u32,
        channels: usize,
        source_sha256: Option<&str>,
    ) -> TrackAnalysis {
        let hash = source_sha256
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| sha256_f32_hex(interleaved));
        if let Some(cached) = self.analysis_cache.get(&hash) {
            return cached.clone();
        }
        let duration = (interleaved.len() / channels.max(1)) as f32 / sample_rate.max(1) as f32;
        let analysis = analyze_pcm_interleaved(interleaved, sample_rate, channels, duration, true);
        self.analysis_cache.insert(hash, analysis.clone());
        analysis
    }

    /// Decode and analyze an audio file from disk, caching its structural profile.
    pub fn analyze_file(&mut self, path: &Path) -> Result<TrackAnalysis> {
        let dec = decode_audio_file(path)?;
        Ok(self.analyze_pcm(
            &dec.samples,
            dec.sample_rate,
            dec.channels,
            Some(&dec.sha256_hex),
        ))
    }

    /// Plan an optimal transition between two prepared tracks under render budget `budget_b`.
    pub fn plan_pair(
        &mut self,
        pair: &PreparedPairSources,
        method: SimpleMethod,
        budget_b: usize,
        seed: u64,
    ) -> CompactRunResult {
        let ctx = PairPlanningContext::build(&self.config, &pair.analysis_a, &pair.analysis_b);
        let (compact_space, build_ms) = build_compact_space(&ctx);
        let w2 = ProxyWeightsV2::default();
        let w3 = ProxyWeightsV3::default();
        let w4 = ProxyWeightsV4::default();
        let w5 = ProxyWeightsV5::default();
        let w6 = ProxyWeightsV6::default();
        let policy = ContextPolicy {
            keep_pcm: false,
            render_isolated_decks: true,
            hash_pcm: false,
            ..ContextPolicy::default()
        };
        run_simple_method(
            method,
            pair,
            &ctx,
            &compact_space,
            build_ms,
            budget_b,
            seed,
            self.fitness_mode,
            &w2,
            &w3,
            &w4,
            &w5,
            &w6,
            &self.nkd_student,
            policy,
            &mut self.render_cache,
        )
    }

    /// Render a finalized `CrossfadePlan` through the `reimu` offline mixing engine.
    pub fn render_plan(
        &self,
        pair: &PreparedPairSources,
        plan: &CrossfadePlan,
        policy: ContextPolicy,
    ) -> RenderedCandidate {
        render_candidate(pair, plan, self.format, policy)
    }
}
