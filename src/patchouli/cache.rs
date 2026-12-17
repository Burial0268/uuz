//! Content-addressed feature analysis database (`AnalysisCache`) and render cache (`RenderCache`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use uuz_saa::TrackAnalysis;

use crate::reimu::renderer::{
    ANALYSIS_VERSION, OutputFormat, RenderMetrics, RenderStatus, StretchCache,
};
use crate::yukari::genome::CanonicalKey;

// ─── Content-Addressed Render Cache ──────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RenderCacheKey {
    pub source_a_hash: String,
    pub source_b_hash: String,
    pub analysis_version: String,
    pub canonical_key: CanonicalKey,
    pub fitness_version: String,
    pub renderer_version: String,
    pub format: OutputFormat,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedRenderEntry {
    pub metrics: RenderMetrics,
    pub j_proxy: f64,
    pub status: RenderStatus,
}

#[derive(Default)]
pub struct RenderCache {
    entries: HashMap<RenderCacheKey, CachedRenderEntry>,
    pub stretches: StretchCache,
    pub hits: usize,
    pub misses: usize,
    pub renderer_invocations: usize,
    pub rendered_audio_seconds: f64,
    pub renderer_wall_ms: f64,
}

impl RenderCache {
    pub fn get(&mut self, key: &RenderCacheKey) -> Option<&CachedRenderEntry> {
        if let Some(entry) = self.entries.get(key) {
            self.hits += 1;
            Some(entry)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Failed renders are never written into the success cache.
    pub fn insert_if_ok(&mut self, key: RenderCacheKey, entry: CachedRenderEntry) {
        if entry.status == RenderStatus::Ok {
            self.entries.insert(key, entry);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn record_render(&mut self, rendered_frames: usize, sample_rate: u32, wall_ms: f64) {
        self.renderer_invocations += 1;
        self.rendered_audio_seconds += rendered_frames as f64 / f64::from(sample_rate);
        self.renderer_wall_ms += wall_ms;
    }
}

// ─── Content-Addressed Track Analysis Cache Database ─────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AnalysisCacheEnvelope {
    analysis_version: String,
    entries: HashMap<String, TrackAnalysis>,
}

/// Content-addressed track feature cache keyed by audio SHA-256 digest and invalidated
/// automatically when `ANALYSIS_VERSION` changes.
#[derive(Debug, Clone)]
pub struct AnalysisCache {
    analysis_version: String,
    entries: HashMap<String, TrackAnalysis>,
    pub hits: usize,
    pub misses: usize,
}

impl Default for AnalysisCache {
    fn default() -> Self {
        Self {
            analysis_version: ANALYSIS_VERSION.to_string(),
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }
}

impl AnalysisCache {
    pub fn load_or_default(path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(env) = serde_json::from_str::<AnalysisCacheEnvelope>(&text) else {
            return Self::default();
        };
        if env.analysis_version != ANALYSIS_VERSION {
            return Self::default();
        }
        Self {
            analysis_version: env.analysis_version,
            entries: env.entries,
            hits: 0,
            misses: 0,
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let env = AnalysisCacheEnvelope {
            analysis_version: self.analysis_version.clone(),
            entries: self.entries.clone(),
        };
        std::fs::write(path, serde_json::to_string(&env)?)?;
        Ok(())
    }

    pub fn get(&mut self, audio_sha256: &str) -> Option<&TrackAnalysis> {
        if let Some(an) = self.entries.get(audio_sha256) {
            self.hits += 1;
            Some(an)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, audio_sha256: impl Into<String>, analysis: TrackAnalysis) {
        self.entries.insert(audio_sha256.into(), analysis);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
