//! Stage 2: Offline true candidate renderer, safety hard gates, acoustic diagnostics,
//! WAV export, and content-addressed render cache.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use rustfft::{FftPlanner, num_complex::Complex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuz_saa::{CamelotRelation, TrackAnalysis, camelot_relation};

use super::mixer::{
    BassSwap, CrossfadeParams, FadeStyle, OVERLAP_LIMIT_DB, fade_gains, render_offline_mix,
};
use super::resample::{
    REFERENCE_CHANNELS, REFERENCE_SAMPLE_RATE, convert_pcm_format, sha256_f32_hex,
};
use crate::sakuya::beat_plan::{downbeats, vocal_clash};
use crate::sakuya::tempo::AutoMixStretch;
use crate::yukari::plan::{CrossfadePlan, Ride, vocal_runs};

pub const RENDERER_VERSION: &str = "offline_mixer_v2";
pub const METRICS_VERSION: &str = "metrics_v4_uuz";
pub const ANALYSIS_VERSION: &str = "uuz_saa_v4_measured_bar_phrases";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OutputFormat {
    pub sample_rate: u32,
    pub channels: usize,
}

impl Default for OutputFormat {
    fn default() -> Self {
        Self {
            sample_rate: REFERENCE_SAMPLE_RATE,
            channels: REFERENCE_CHANNELS,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ContextPolicy {
    /// Seconds of A rendered before `plan.start_time`.
    pub lead_seconds: f64,
    /// Minimum seconds of steady B rendered after fade completion (and echo tail).
    pub min_tail_seconds: f64,
    /// Optional fixed total clip duration (seconds) for common blind-listening clips;
    /// shorter transitions are padded with steady B playback, never silence or re-normalized.
    pub target_total_seconds: Option<f64>,
    /// Whether to compute per-deck isolated stems (needed for band clash metrics).
    pub render_isolated_decks: bool,
    /// Whether to retain full PCM in the returned `RenderedCandidate` (false saves RAM in batch search).
    pub keep_pcm: bool,
    /// Whether to fill `RenderMetrics::pcm_sha256`, which only reports use.
    pub hash_pcm: bool,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self {
            lead_seconds: 6.0,
            min_tail_seconds: 6.0,
            target_total_seconds: None,
            render_isolated_decks: true,
            keep_pcm: false,
            hash_pcm: true,
        }
    }
}

/// Prepared, format-unified audio source pair (48 kHz stereo interleaved f32).
pub struct PreparedPairSources {
    pub pair_id: String,
    pub stratum: String,
    pub source_a_hash: String,
    pub source_b_hash: String,
    pub a_native_rate: u32,
    pub a_native_channels: usize,
    pub b_native_rate: u32,
    pub b_native_channels: usize,
    /// Format-converted to `format` (48 kHz stereo f32).
    pub a_pcm: Vec<f32>,
    pub b_pcm: Vec<f32>,
    pub format: OutputFormat,
    pub analysis_a: TrackAnalysis,
    pub analysis_b: TrackAnalysis,
}

impl PreparedPairSources {
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_pcm(
        pair_id: impl Into<String>,
        stratum: impl Into<String>,
        a_raw: &[f32],
        a_rate: u32,
        a_channels: usize,
        a_hash: Option<String>,
        b_raw: &[f32],
        b_rate: u32,
        b_channels: usize,
        b_hash: Option<String>,
        format: OutputFormat,
    ) -> Result<Self> {
        let source_a_hash = a_hash.unwrap_or_else(|| sha256_f32_hex(a_raw));
        let source_b_hash = b_hash.unwrap_or_else(|| sha256_f32_hex(b_raw));

        // Analyze full stereo (or mono fallback) native audio so Mid/Side foreground lead
        // salience, HPSS harmonic/percussive texture, and bar-synchronous structure are preserved!
        let a_dur = (a_raw.len() / a_channels.max(1)) as f32 / a_rate as f32;
        let analysis_a = uuz_saa::analyze_pcm_interleaved(a_raw, a_rate, a_channels, a_dur, true);

        let b_dur = (b_raw.len() / b_channels.max(1)) as f32 / b_rate as f32;
        let analysis_b = uuz_saa::analyze_pcm_interleaved(b_raw, b_rate, b_channels, b_dur, true);

        Self::from_raw_pcm_with_analyses(
            pair_id,
            stratum,
            a_raw,
            a_rate,
            a_channels,
            source_a_hash,
            analysis_a,
            b_raw,
            b_rate,
            b_channels,
            source_b_hash,
            analysis_b,
            format,
        )
    }

    /// Construct prepared pair sources using precomputed / cached `TrackAnalysis` profiles
    /// (skips structural re-analysis for fast interactive or manual mixing workflows).
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_pcm_with_analyses(
        pair_id: impl Into<String>,
        stratum: impl Into<String>,
        a_raw: &[f32],
        a_rate: u32,
        a_channels: usize,
        source_a_hash: String,
        analysis_a: TrackAnalysis,
        b_raw: &[f32],
        b_rate: u32,
        b_channels: usize,
        source_b_hash: String,
        analysis_b: TrackAnalysis,
        format: OutputFormat,
    ) -> Result<Self> {
        // Unify both tracks through SPlayer's real PolyphaseResampler + channel mix matrix.
        let convert = |raw, rate, channels| {
            convert_pcm_format(raw, rate, channels, format.sample_rate, format.channels)
        };
        let (a_pcm, b_pcm) = std::thread::scope(|scope| {
            let a = scope.spawn(|| convert(a_raw, a_rate, a_channels));
            let b = convert(b_raw, b_rate, b_channels);
            (a.join().expect("track A conversion panicked"), b)
        });
        let (a_pcm, b_pcm) = (a_pcm?, b_pcm?);

        if a_pcm.is_empty() || b_pcm.is_empty() {
            bail!("converted PCM is empty");
        }

        Ok(Self {
            pair_id: pair_id.into(),
            stratum: stratum.into(),
            source_a_hash,
            source_b_hash,
            a_native_rate: a_rate,
            a_native_channels: a_channels,
            b_native_rate: b_rate,
            b_native_channels: b_channels,
            a_pcm,
            b_pcm,
            format,
            analysis_a,
            analysis_b,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderStatus {
    Ok,
    SafetyRejected(Vec<String>),
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderMetrics {
    pub version: String,
    // Safety hard gate metrics
    pub pcm_finite: bool,
    pub source_accounting_ok: bool,
    pub content_bounds_ok: bool,
    pub peak_dbfs: f32,
    pub true_peak_dbfs: f32,
    pub limiter_max_reduction_db: f32,
    pub limiter_active_ratio: f32,
    pub safety_passed: bool,
    pub safety_failures: Vec<String>,

    // Loudness / RMS contour (100 ms windows)
    pub before_db: f32,
    pub after_db: f32,
    pub max_dip_db: f32,
    pub max_bump_db: f32,
    pub rms_path_mae_db: f32,
    pub post_completion_step_db: f32,

    // Band dynamics & clash (low < 300 Hz, mid 300-4k Hz, high > 4k Hz)
    pub low_clash_secs: f32,
    pub mid_clash_secs: f32,
    pub high_clash_secs: f32,
    pub max_band_step_db: f32,

    // Pure-DSP rendered spectral-envelope smoothness (24-band FFT log-mel, 200 ms hop)
    // and 400 ms momentary loudness jump (ITU-R BS.1770 timescale; zero ML weights).
    pub rendered_mel_jerk: f32,
    pub rendered_mel_peak_shock: f32,
    pub rendered_mel_detour: f32,
    /// Strictly length-invariant relative mel metrics (`seam - context`, zero duration bias).
    #[serde(default)]
    pub rendered_mel_excess_step: f32,
    #[serde(default)]
    pub rendered_mel_excess_jerk: f32,
    #[serde(default)]
    pub rendered_mel_excess_shock: f32,
    pub momentary_max_jump_db: f32,
    pub momentary_jerk_db: f32,
    #[serde(default)]
    pub momentary_excess_jump_db: f32,
    #[serde(default)]
    pub momentary_excess_jerk_db: f32,

    // Vocal effective overlap
    pub raw_vocal_clash_secs: f64,
    pub effective_vocal_overlap_secs: f64,

    // Beat phase alignment error (ms)
    pub beat_phase_error_max_ms: f64,
    pub beat_phase_error_rms_ms: f64,
    pub beat_phase_pairs_checked: usize,

    // Pure-DSP music-theory rendered diagnostics (0 MB ML):
    // L6: Rendered chroma cross-dissonance (minor-2nd & tritone clash) + Camelot key relation
    // L2+L4: Rendered dual-deck 50 fps percussion onset-flux groove alignment
    // L5: 4-bar / 8-bar hypermeter phrase & section boundary alignment
    #[serde(default)]
    pub rendered_harmonic_clash: f32,
    #[serde(default)]
    pub rendered_groove_alignment: f32,
    #[serde(default)]
    pub rendered_groove_active: bool,
    #[serde(default = "default_camelot_unknown")]
    pub camelot_relation: CamelotRelation,
    #[serde(default)]
    pub phrase_alignment_score: f32,
    // UUZ Minimal-Intervention & Stereo Foreground / Bar-Synchronous Texture metrics (0 MB ML):
    #[serde(default)]
    pub warp_intervention_cost: f32,
    #[serde(default)]
    pub rendered_lead_clash: f32,
    #[serde(default)]
    pub texture_opening_score: f32,

    // Accounting
    pub a_source_frames_consumed: usize,
    pub b_source_frames_consumed: usize,
    pub rendered_frames: usize,
    pub lead_frames: usize,
    pub fade_frames: usize,
    pub tail_frames: usize,
    pub pcm_sha256: String,
}

#[derive(Debug, Clone)]
pub struct RenderedCandidate {
    pub pcm: Option<Vec<f32>>,
    pub plan_snapshot: CrossfadePlan,
    pub metrics: RenderMetrics,
    pub status: RenderStatus,
}

/// Stretched audio kept for later renders that use the same cue, tempo and span.
/// Stretching is most of the cost of a beat-matched render, and a search repeats it often.
#[derive(Default)]
pub struct StretchCache(VecDeque<(StretchKey, Arc<Stretched>)>);

#[derive(PartialEq)]
struct StretchKey {
    source: String,
    format: OutputFormat,
    incoming: bool,
    from_frame: usize,
    rate_bits: u64,
    ramp_frames: usize,
    fade_at_frame: usize,
}

struct Stretched {
    pcm: Vec<f32>,
    /// Source frame where the stretched part ends.
    end_frame: usize,
    /// The original audio continues after `end_frame`, however far the request goes.
    open_ended: bool,
    /// Length of the part before the fade.
    lead_frames: Option<usize>,
}

const STRETCH_CHUNK_FRAMES: usize = 512;

impl StretchCache {
    /// Bounds memory. A few seconds of stretched stereo audio take a few megabytes.
    const CAPACITY: usize = 12;

    fn get_or(
        &mut self,
        key: StretchKey,
        end_frame: usize,
        stretch: impl FnOnce() -> Stretched,
    ) -> Arc<Stretched> {
        let reusable =
            |s: &Stretched| s.end_frame == end_frame || (s.open_ended && s.end_frame < end_frame);
        if let Some((_, hit)) = self.0.iter().find(|(k, s)| *k == key && reusable(s)) {
            return hit.clone();
        }
        let fresh = Arc::new(stretch());
        if self.0.len() == Self::CAPACITY {
            self.0.pop_front();
        }
        self.0.push_back((key, fresh.clone()));
        fresh
    }

    /// Track A from `from_frame` to `end_frame`, ramped to the plan's tempo.
    fn outgoing(
        &mut self,
        sources: &PreparedPairSources,
        plan: &CrossfadePlan,
        from_frame: usize,
        end_frame: usize,
    ) -> Arc<Stretched> {
        let OutputFormat {
            sample_rate,
            channels,
        } = sources.format;
        let rate = f64::from(sample_rate);
        let ramp_secs = plan
            .tempo_ramp
            .map_or(0.0, |(from, to)| (to - from).max(0.0));
        let ramp_frames = (ramp_secs * rate) as usize;
        let fade_at_frame = (plan.start_time.max(0.0) * rate).round() as usize;
        let key = StretchKey {
            source: sources.source_a_hash.clone(),
            format: sources.format,
            incoming: false,
            from_frame,
            rate_bits: plan.outgoing_rate.to_bits(),
            ramp_frames,
            fade_at_frame,
        };
        self.get_or(key, end_frame, || {
            let mut processor =
                AutoMixStretch::new(channels as u16, sample_rate, plan.outgoing_rate)
                    .ramping(ramp_frames);
            let mut pcm = Vec::with_capacity((end_frame - from_frame + 4096) * channels);
            let mut source_samples = from_frame * channels;
            let mut lead_frames = None;
            for chunk in sources.a_pcm[from_frame * channels..end_frame * channels]
                .chunks(STRETCH_CHUNK_FRAMES * channels)
            {
                source_samples += processor.process(chunk, &mut pcm) as usize;
                if source_samples < fade_at_frame * channels {
                    lead_frames = Some(pcm.len() / channels);
                }
            }
            processor.flush(&mut pcm);
            Stretched {
                pcm,
                end_frame,
                open_ended: false,
                lead_frames,
            }
        })
    }

    /// Track B from `from_frame`, gliding back to its own tempo over the overlap.
    fn incoming(
        &mut self,
        sources: &PreparedPairSources,
        plan: &CrossfadePlan,
        from_frame: usize,
        end_frame: usize,
    ) -> Arc<Stretched> {
        let OutputFormat {
            sample_rate,
            channels,
        } = sources.format;
        let ramp_frames = (plan.incoming_span() * f64::from(sample_rate)) as usize;
        let key = StretchKey {
            source: sources.source_b_hash.clone(),
            format: sources.format,
            incoming: true,
            from_frame,
            rate_bits: plan.incoming_rate.to_bits(),
            ramp_frames,
            fade_at_frame: from_frame,
        };
        self.get_or(key, end_frame, || {
            let mut processor = AutoMixStretch::entry(
                channels as u16,
                sample_rate,
                plan.incoming_rate,
                ramp_frames,
            );
            let mut pcm = Vec::new();
            let mut at = from_frame;
            for chunk in sources.b_pcm[from_frame * channels..end_frame * channels]
                .chunks(STRETCH_CHUNK_FRAMES * channels)
            {
                at += chunk.len() / channels;
                if processor.settled() {
                    processor.retire(chunk, &mut pcm);
                    return Stretched {
                        pcm,
                        end_frame: at,
                        // A shorter last chunk would have joined differently with more audio.
                        open_ended: chunk.len() == STRETCH_CHUNK_FRAMES * channels,
                        lead_frames: None,
                    };
                }
                processor.process(chunk, &mut pcm);
            }
            processor.flush(&mut pcm);
            Stretched {
                pcm,
                end_frame,
                open_ended: false,
                lead_frames: None,
            }
        })
    }
}

/// Renders one candidate on its own. Searches use `render_candidate_with` to share work.
pub fn render_candidate(
    sources: &PreparedPairSources,
    decoded_plan: &CrossfadePlan,
    format: OutputFormat,
    context_policy: ContextPolicy,
) -> RenderedCandidate {
    let mut stretches = StretchCache::default();
    render_candidate_with(
        sources,
        decoded_plan,
        format,
        context_policy,
        &mut stretches,
    )
}

/// Renders an explicit `decoded_plan` through SPlayer's real `AutoMixStretch` + `render_offline_mix`.
/// Never calls `plan_for_pair` internally; never zero-pads insufficient source PCM as success.
pub fn render_candidate_with(
    sources: &PreparedPairSources,
    decoded_plan: &CrossfadePlan,
    format: OutputFormat,
    context_policy: ContextPolicy,
    stretches: &mut StretchCache,
) -> RenderedCandidate {
    assert_eq!(
        sources.format, format,
        "source format must match render format"
    );
    let rate = format.sample_rate;
    let channels = format.channels;

    // Match automix_runtime's safeguard for unsynced BeatMix.
    let mut plan = decoded_plan.clone();
    if !plan.beat_synced && matches!(plan.style, FadeStyle::BeatMix(_)) {
        plan.style = FadeStyle::Blend;
        plan.bass_swap = plan.bass_swap.map(|_| BassSwap::MIDDLE);
    }

    let params = CrossfadeParams {
        curve: plan.curve,
        incoming_gain: plan.incoming_gain_adjustment as f32,
        outgoing_gain: 1.0,
        overlap_headroom_db: plan.overlap_headroom_db as f32,
        in_shape: plan.in_shape as f32,
        out_shape: plan.out_shape as f32,
        bass_swap: plan.bass_swap,
        morph: plan.morph,
        echo: plan.echo,
        style: plan.style,
    };

    let a_total_frames = sources.a_pcm.len() / channels;
    let b_total_frames = sources.b_pcm.len() / channels;
    let frame_of =
        |seconds: f64| -> usize { (seconds.max(0.0) * f64::from(rate)).round() as usize };

    let lead_secs = context_policy.lead_seconds.min(plan.start_time.max(0.0));
    let a_from_frame = frame_of(plan.start_time - lead_secs);
    let b_from_frame = frame_of(plan.incoming_start);
    let fade_frames = frame_of(plan.duration).max(1);

    // Compute required tail including any echo tail and optional fixed clip duration.
    let echo_extra = plan.echo.map_or(0.0, |e| {
        (f64::from(e.start + e.duration) - plan.duration).max(0.0)
    });
    let mut tail_secs = context_policy.min_tail_seconds.max(echo_extra + 1.0);
    if let Some(target_total) = context_policy.target_total_seconds {
        let needed = (target_total - lead_secs - plan.duration).max(tail_secs);
        tail_secs = needed;
    }
    let tail_frames = frame_of(tail_secs);

    // Check source bounds before rendering (do NOT silently zero-pad!).
    let a_needed_end = frame_of(plan.outgoing_end());
    let b_needed_end = b_from_frame + frame_of(plan.incoming_span()) + tail_frames;
    if a_from_frame >= a_total_frames
        || b_from_frame >= b_total_frames
        || a_needed_end > a_total_frames + rate as usize / 20
        || b_needed_end > b_total_frames + rate as usize / 20
    {
        return failed_render(
            plan,
            format!(
                "insufficient_source_pcm: a_need={a_needed_end}/{a_total_frames}, b_need={b_needed_end}/{b_total_frames}"
            ),
        );
    }

    // Prepare deck A stream (only slice the region needed around [a_from_frame..a_end_slice] for speed!).
    let a_from_sample = a_from_frame * channels;
    let mut lead_frames = frame_of(lead_secs);

    let a_end_frame = (a_needed_end + rate as usize).min(a_total_frames);
    let a_deck: Vec<f32> = if (plan.outgoing_rate - 1.0).abs() > 1e-6 {
        let ramp_from = plan.tempo_ramp.map_or(plan.start_time, |(from, _)| from);
        let split_frame = frame_of(ramp_from).max(a_from_frame).min(a_total_frames);
        let stretched = stretches.outgoing(sources, &plan, split_frame, a_end_frame);
        if let Some(frames) = stretched.lead_frames {
            lead_frames = split_frame - a_from_frame + frames;
        }
        [
            &sources.a_pcm[a_from_sample..split_frame * channels],
            &stretched.pcm,
        ]
        .concat()
    } else {
        sources.a_pcm[a_from_sample..a_end_frame * channels].to_vec()
    };

    // Prepare deck B stream.
    let b_end_frame = (b_needed_end + rate as usize).min(b_total_frames);
    let b_deck = incoming_deck(sources, &plan, b_from_frame, b_end_frame, stretches);

    let mix_res = render_offline_mix(
        &a_deck,
        &b_deck,
        rate,
        channels,
        lead_frames,
        fade_frames,
        tail_frames,
        params,
        context_policy.render_isolated_decks,
    );
    let isolated_fade = context_policy
        .render_isolated_decks
        .then_some((&mix_res.a_only[..], &mix_res.b_only[..]));

    // ─── Safety hard gates ───────────────────────────────────────────
    let expected_total_frames = lead_frames + fade_frames + tail_frames;
    let pcm_finite = mix_res.pcm.iter().all(|s| s.is_finite());
    let source_accounting_ok = mix_res.rendered_frames == expected_total_frames
        && mix_res.outgoing_frames_consumed
            >= lead_frames + fade_frames.saturating_sub(rate as usize / 20)
        && mix_res.incoming_frames_consumed
            >= fade_frames + tail_frames.saturating_sub(rate as usize / 20);
    let content_bounds_ok = plan.start_time >= 0.0
        && plan.outgoing_end() <= f64::from(sources.analysis_a.duration) + 0.1
        && plan.incoming_start >= 0.0
        && plan.incoming_start + plan.incoming_span()
            <= f64::from(sources.analysis_b.duration) + 0.1;

    let peak_lin = mix_res.pcm.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
    let peak_dbfs = 20.0 * peak_lin.max(1e-9).log10();
    let true_peak_lin = estimate_true_peak(&mix_res.pcm, channels);
    let true_peak_dbfs = 20.0 * true_peak_lin.max(1e-9).log10();

    // Check overlap-window peak separately so source-track codec overshoots in untouched
    // pre-fade `lead` or post-fade `tail` playback never falsely reject valid transitions.
    let fade_s0 = (lead_frames * channels).min(mix_res.pcm.len());
    let fade_s1 = ((lead_frames + fade_frames) * channels).min(mix_res.pcm.len());
    let fade_peak_lin = mix_res.pcm[fade_s0..fade_s1]
        .iter()
        .fold(0.0f32, |acc, s| acc.max(s.abs()));
    let fade_peak_dbfs = 20.0 * fade_peak_lin.max(1e-9).log10();

    let mut safety_failures = Vec::new();
    if !pcm_finite {
        safety_failures.push("non_finite_pcm".to_string());
    }
    if !source_accounting_ok {
        safety_failures.push(format!(
            "source_accounting_mismatch(rendered={}/{expected_total_frames}, a={}, b={})",
            mix_res.rendered_frames,
            mix_res.outgoing_frames_consumed,
            mix_res.incoming_frames_consumed
        ));
    }
    if !content_bounds_ok {
        safety_failures.push("content_bounds_exceeded".to_string());
    }
    // Mixer overlap limiter ceiling is -0.26 dBFS; guard the active transition overlap window
    // against digital clipping (> +0.5 dBFS) or extreme limiter crushing (> 8 dB).
    let ceiling_margin_db = OVERLAP_LIMIT_DB + 0.76; // +0.5 dBFS hard ceiling for overlap window
    if fade_peak_dbfs > ceiling_margin_db {
        safety_failures.push(format!("peak_exceeds_ceiling({fade_peak_dbfs:.2}dBFS)"));
    }
    if mix_res.limiter_max_reduction_db > 8.0 {
        safety_failures.push(format!(
            "excessive_limiter_reduction({:.2}dB)",
            mix_res.limiter_max_reduction_db
        ));
    }
    let safety_passed = safety_failures.is_empty();

    // ─── Diagnostic & Ranking Metrics (100 ms windows) ───────────────
    let window = (rate as usize / 10).max(1);
    let mix_l = band_levels(&mix_res.pcm, rate, channels, window);
    let start_w = (lead_frames / window).min(mix_l.len().saturating_sub(1));
    let end_w = ((lead_frames + fade_frames) / window)
        .max(start_w + 1)
        .min(mix_l.len());

    let mean_band = |slice: &[[f32; 4]], band: usize| -> f32 {
        if slice.is_empty() {
            return -60.0;
        }
        slice.iter().map(|v| v[band]).sum::<f32>() / slice.len() as f32
    };
    let before_slice = &mix_l[start_w.saturating_sub(20)..start_w];
    let after_slice = &mix_l[(end_w + 5).min(mix_l.len())..(end_w + 25).min(mix_l.len())];
    let before_db = mean_band(before_slice, 0);
    let after_db = mean_band(after_slice, 0);

    let fade_slice = &mix_l[start_w..end_w];
    let mut max_dip_db = 0.0f32;
    let mut max_bump_db = 0.0f32;
    let mut mae_sum = 0.0f32;
    for (i, l) in fade_slice.iter().enumerate() {
        let frac = i as f32 / fade_slice.len().max(1) as f32;
        let expected = before_db + (after_db - before_db) * frac;
        let diff = l[0] - expected;
        max_dip_db = max_dip_db.min(diff);
        max_bump_db = max_bump_db.max(diff);
        mae_sum += diff.abs();
    }
    let rms_path_mae_db = mae_sum / fade_slice.len().max(1) as f32;

    let post_completion_step_db = mean_band(&mix_l[end_w..(end_w + 10).min(mix_l.len())], 0)
        - mean_band(&mix_l[end_w.saturating_sub(10)..end_w], 0);

    let mut max_band_step_db = 0.0f32;
    for w in fade_slice.windows(2) {
        for band in 1..4 {
            // Only count steps above -45 dBFS noise floor.
            if w[0][band] > -45.0 || w[1][band] > -45.0 {
                max_band_step_db = max_band_step_db.max((w[1][band] - w[0][band]).abs());
            }
        }
    }

    let (low_clash_secs, mid_clash_secs, high_clash_secs) =
        if let Some((a_fade, b_fade)) = isolated_fade {
            let a_l = band_levels(a_fade, rate, channels, window);
            let b_l = band_levels(b_fade, rate, channels, window);
            let clash = |band: usize| -> f32 {
                a_l.iter()
                    .zip(&b_l)
                    .filter(|(a, b)| {
                        let (x, y) = (a[band], b[band]);
                        x > -50.0 && y > -50.0 && (x - y).abs() < 6.0
                    })
                    .count() as f32
                    * 0.1
            };
            (clash(1), clash(2), clash(3))
        } else {
            (0.0, 0.0, 0.0)
        };

    // Pure-DSP rendered 24-band log-mel trajectory smoothness + 400 ms momentary loudness jump
    let mel_stats =
        compute_rendered_mel_smoothness(&mix_res.pcm, rate, channels, lead_frames, fade_frames);
    let loud_stats =
        compute_momentary_loudness_jerk(&mix_res.pcm, rate, channels, lead_frames, fade_frames);

    // Vocal effective-gain overlap and raw vocal clash
    let (raw_vocal_clash_secs, effective_vocal_overlap_secs) =
        compute_vocal_overlaps(&plan, params, &sources.analysis_a, &sources.analysis_b);

    // Beat phase error (ms) mapped to output timeline
    let (beat_phase_error_max_ms, beat_phase_error_rms_ms, beat_phase_pairs_checked) =
        compute_beat_phase_error(&plan, &sources.analysis_a, &sources.analysis_b);

    // Pure-DSP music-theory rendered audits (0 MB ML):
    let (
        rendered_harmonic_clash,
        rendered_groove_alignment,
        rendered_groove_active,
        rendered_lead_clash,
    ) = if let Some((a_fade, b_fade)) = isolated_fade {
        let h_clash = compute_rendered_harmonic_clash(a_fade, b_fade, rate, channels);
        let (g_align, g_active) = compute_rendered_groove_alignment(a_fade, b_fade, rate, channels);
        let l_clash = compute_rendered_lead_clash(a_fade, b_fade, rate, channels);
        (h_clash, g_align, g_active, l_clash)
    } else {
        (0.0, 1.0, false, 0.0)
    };
    let camelot_rel = camelot_relation(
        sources.analysis_a.key.as_ref(),
        sources.analysis_b.key.as_ref(),
    );
    let phrase_alignment_score =
        compute_phrase_alignment(&plan, &sources.analysis_a, &sources.analysis_b);
    let warp_intervention_cost = compute_warp_intervention_cost(&plan);
    let texture_opening_score =
        compute_texture_opening_score(&plan, &sources.analysis_a, &sources.analysis_b);

    let pcm_sha256 = if context_policy.hash_pcm {
        sha256_f32_hex(&mix_res.pcm)
    } else {
        String::new()
    };

    let status = if safety_passed {
        RenderStatus::Ok
    } else {
        RenderStatus::SafetyRejected(safety_failures.clone())
    };

    let metrics = RenderMetrics {
        version: METRICS_VERSION.to_string(),
        pcm_finite,
        source_accounting_ok,
        content_bounds_ok,
        peak_dbfs,
        true_peak_dbfs,
        limiter_max_reduction_db: mix_res.limiter_max_reduction_db,
        limiter_active_ratio: mix_res.limiter_active_ratio,
        safety_passed,
        safety_failures,
        before_db,
        after_db,
        max_dip_db,
        max_bump_db,
        rms_path_mae_db,
        post_completion_step_db,
        low_clash_secs,
        mid_clash_secs,
        high_clash_secs,
        max_band_step_db,
        rendered_mel_jerk: mel_stats.seam_jerk,
        rendered_mel_peak_shock: mel_stats.seam_peak_shock,
        rendered_mel_detour: mel_stats.seam_detour,
        rendered_mel_excess_step: mel_stats.excess_step,
        rendered_mel_excess_jerk: mel_stats.excess_jerk,
        rendered_mel_excess_shock: mel_stats.excess_shock,
        momentary_max_jump_db: loud_stats.seam_max_jump_db,
        momentary_jerk_db: loud_stats.seam_jerk_db,
        momentary_excess_jump_db: loud_stats.excess_jump_db,
        momentary_excess_jerk_db: loud_stats.excess_jerk_db,
        raw_vocal_clash_secs,
        effective_vocal_overlap_secs,
        beat_phase_error_max_ms,
        beat_phase_error_rms_ms,
        beat_phase_pairs_checked,
        rendered_harmonic_clash,
        rendered_groove_alignment,
        rendered_groove_active,
        camelot_relation: camelot_rel,
        phrase_alignment_score,
        warp_intervention_cost,
        rendered_lead_clash,
        texture_opening_score,
        a_source_frames_consumed: mix_res.outgoing_frames_consumed,
        b_source_frames_consumed: mix_res.incoming_frames_consumed,
        rendered_frames: mix_res.rendered_frames,
        lead_frames,
        fade_frames,
        tail_frames,
        pcm_sha256,
    };

    RenderedCandidate {
        pcm: context_policy.keep_pcm.then_some(mix_res.pcm),
        plan_snapshot: plan,
        metrics,
        status,
    }
}

/// Track B from `from_frame` to `end_frame`, with the overlap stretched if the plan asks for it.
fn incoming_deck(
    sources: &PreparedPairSources,
    plan: &CrossfadePlan,
    from_frame: usize,
    end_frame: usize,
    stretches: &mut StretchCache,
) -> Vec<f32> {
    let channels = sources.format.channels;
    let raw = |from: usize| &sources.b_pcm[from * channels..end_frame * channels];
    if (plan.incoming_rate - 1.0).abs() <= 1e-6 {
        return raw(from_frame).to_vec();
    }
    let stretched = stretches.incoming(sources, plan, from_frame, end_frame);
    [&stretched.pcm, raw(stretched.end_frame)].concat()
}

fn failed_render(plan: CrossfadePlan, reason: String) -> RenderedCandidate {
    RenderedCandidate {
        pcm: None,
        plan_snapshot: plan,
        metrics: RenderMetrics {
            version: METRICS_VERSION.to_string(),
            pcm_finite: false,
            source_accounting_ok: false,
            content_bounds_ok: false,
            peak_dbfs: -120.0,
            true_peak_dbfs: -120.0,
            limiter_max_reduction_db: 0.0,
            limiter_active_ratio: 0.0,
            safety_passed: false,
            safety_failures: vec![reason.clone()],
            before_db: -60.0,
            after_db: -60.0,
            max_dip_db: 0.0,
            max_bump_db: 0.0,
            rms_path_mae_db: 0.0,
            post_completion_step_db: 0.0,
            low_clash_secs: 0.0,
            mid_clash_secs: 0.0,
            high_clash_secs: 0.0,
            max_band_step_db: 0.0,
            rendered_mel_jerk: 0.0,
            rendered_mel_peak_shock: 0.0,
            rendered_mel_detour: 0.0,
            rendered_mel_excess_step: 0.0,
            rendered_mel_excess_jerk: 0.0,
            rendered_mel_excess_shock: 0.0,
            momentary_max_jump_db: 0.0,
            momentary_jerk_db: 0.0,
            momentary_excess_jump_db: 0.0,
            momentary_excess_jerk_db: 0.0,
            raw_vocal_clash_secs: 0.0,
            effective_vocal_overlap_secs: 0.0,
            beat_phase_error_max_ms: 0.0,
            beat_phase_error_rms_ms: 0.0,
            beat_phase_pairs_checked: 0,
            rendered_harmonic_clash: 0.0,
            rendered_groove_alignment: 0.0,
            rendered_groove_active: false,
            camelot_relation: CamelotRelation::Unknown,
            phrase_alignment_score: 0.0,
            warp_intervention_cost: 0.0,
            rendered_lead_clash: 0.0,
            texture_opening_score: 0.0,
            a_source_frames_consumed: 0,
            b_source_frames_consumed: 0,
            rendered_frames: 0,
            lead_frames: 0,
            fade_frames: 0,
            tail_frames: 0,
            pcm_sha256: String::new(),
        },
        status: RenderStatus::Failed(reason),
    }
}

fn compute_vocal_overlaps(
    plan: &CrossfadePlan,
    params: CrossfadeParams,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> (f64, f64) {
    let a_runs = vocal_runs(outgoing, 0.8);
    let b_runs = vocal_runs(incoming, 0.4);
    let a_ride = plan.outgoing_ride();
    let b_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
        from: plan.incoming_start,
        to: plan.incoming_start + plan.incoming_span(),
        start: plan.incoming_rate,
        rate: 1.0,
    });
    let a_at = |tau| Ride::source_after(a_ride.as_ref(), plan.start_time, tau);
    let b_at = |tau| Ride::source_after(b_ride.as_ref(), plan.incoming_start, tau);
    let raw = vocal_clash(&a_runs, &b_runs, a_at, b_at, plan.duration);

    // Gain-weighted vocal overlap using risk curves + actual rendered fade_gains.
    const STEP: f64 = 0.05;
    let steps = (plan.duration / STEP).ceil() as usize;
    let risk_at = |track: &TrackAnalysis, t: f64| -> f64 {
        let Some(v) = track.vocal_activity.as_ref() else {
            return 0.0;
        };
        let w = f64::from(v.window_duration);
        if w <= 0.0 || t < 0.0 {
            return 0.0;
        }
        let idx = (t / w).floor() as usize;
        v.risk.get(idx).copied().map(f64::from).unwrap_or(0.0)
    };
    let mut weighted = 0.0;
    for i in 0..steps {
        let tau = (i as f64 + 0.5) * STEP;
        if tau > plan.duration {
            break;
        }
        let progress = (tau / plan.duration) as f32;
        let (og, ig) = fade_gains(progress, params);
        let ra = risk_at(outgoing, a_at(tau));
        let rb = risk_at(incoming, b_at(tau));
        // Effective clash when both decks carry audible vocal risk simultaneously.
        let eff_a = ra * f64::from(og).min(1.0);
        let eff_b = rb * f64::from(ig).min(1.0);
        weighted += eff_a.min(eff_b) * STEP;
    }
    (raw, weighted)
}

fn compute_beat_phase_error(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> (f64, f64, usize) {
    let Some(a_grid) = outgoing.bpm.as_ref().and_then(|b| b.tail.as_ref()) else {
        return (0.0, 0.0, 0);
    };
    let Some(b_grid) = incoming.bpm.as_ref().and_then(|b| b.head.as_ref()) else {
        return (0.0, 0.0, 0);
    };
    let a_ride = plan.outgoing_ride();
    let b_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
        from: plan.incoming_start,
        to: plan.incoming_start + plan.incoming_span(),
        start: plan.incoming_rate,
        rate: 1.0,
    });
    let a_end = plan.outgoing_end();
    let b_end = plan.incoming_start + plan.incoming_span();

    let a_out_times: Vec<f64> = a_grid
        .beats
        .iter()
        .map(|&t| f64::from(t))
        .filter(|&t| t >= plan.start_time - 0.02 && t <= a_end + 0.02)
        .map(|t| Ride::played(a_ride.as_ref(), plan.start_time, t))
        .collect();
    let b_out_times: Vec<f64> = b_grid
        .beats
        .iter()
        .map(|&t| f64::from(t))
        .filter(|&t| t >= plan.incoming_start - 0.02 && t <= b_end + 0.02)
        .map(|t| Ride::played(b_ride.as_ref(), plan.incoming_start, t))
        .collect();

    if a_out_times.is_empty() || b_out_times.is_empty() {
        return (0.0, 0.0, 0);
    }

    // Compare each beat of the sparser side against its nearest beat on the denser side
    // (handles half-time / double-time folding cleanly!).
    let (sparse, dense) = if a_out_times.len() <= b_out_times.len() {
        (&a_out_times, &b_out_times)
    } else {
        (&b_out_times, &a_out_times)
    };
    let mut max_ms = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &t in sparse {
        let nearest = dense
            .iter()
            .map(|&u| (u - t).abs())
            .fold(f64::INFINITY, f64::min);
        let err_ms = nearest * 1000.0;
        max_ms = max_ms.max(err_ms);
        sum_sq += err_ms * err_ms;
    }
    let rms_ms = (sum_sq / sparse.len() as f64).sqrt();
    (max_ms, rms_ms, sparse.len())
}

fn default_camelot_unknown() -> CamelotRelation {
    CamelotRelation::Unknown
}

/// Pure-DSP rendered harmonic dissonance (`[0, 1]`, 0 MB ML):
/// Computes simultaneous 12-bin chroma profiles of isolated `a_fade` and `b_fade` across the
/// active overlap (8192-pt Hann FFT, ~5.86 Hz bin width, local spectral peak extraction with
/// parabolic frequency refinement to eliminate Hann main-lobe semitone leakage!) and weights
/// cross-pitch-class intervals by music-theory dissonance (minor 2nd = 1.0, tritone = 0.70,
/// major 2nd = 0.20, consonant unisons/thirds/fourths/fifths/sixths = 0.0).
pub fn compute_rendered_harmonic_clash(
    a_fade: &[f32],
    b_fade: &[f32],
    rate: u32,
    channels: usize,
) -> f32 {
    const N_FFT: usize = 8192;
    if channels == 0 || rate == 0 {
        return 0.0;
    }
    let total_frames = (a_fade.len().min(b_fade.len())) / channels;
    if total_frames < N_FFT {
        return 0.0;
    }

    // Semitone interval dissonance weights (0=unison, 1/11=minor 2nd, 6=tritone, 2/10=major 2nd).
    const INTERVAL_DISS: [f32; 12] = [
        0.00, 1.00, 0.20, 0.00, 0.00, 0.00, 0.70, 0.00, 0.00, 0.00, 0.20, 1.00,
    ];

    let hop = (rate as usize / 4).max(1); // 250 ms hop (~4 fps)
    let bin_hz = rate as f32 / N_FFT as f32;
    let min_bin = ((90.0 / bin_hz).floor() as usize).max(2);
    let max_bin = ((3_200.0 / bin_hz).ceil() as usize).min(N_FFT / 2 - 2);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect();
    let mut buf_a = vec![Complex::new(0.0f32, 0.0); N_FFT];
    let mut buf_b = vec![Complex::new(0.0f32, 0.0); N_FFT];
    let mut mag_a = vec![0.0f32; N_FFT / 2];
    let mut mag_b = vec![0.0f32; N_FFT / 2];

    let extract_peak_chroma = |mags: &[f32]| -> ([f32; 12], f32) {
        let mut chroma = [0.0f32; 12];
        for k in min_bin..=max_bin {
            let c = mags[k];
            let l = mags[k - 1];
            let r = mags[k + 1];
            // Local spectral peak only -> prevents Hann main-lobe leakage into adjacent semitones!
            if c > l && c >= r && c > 1e-4 {
                let denom = l - 2.0 * c + r;
                let delta = if denom.abs() > 1e-12 {
                    (0.5 * (l - r) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let hz = (k as f32 + delta) * bin_hz;
                if (90.0..=3_200.0).contains(&hz) {
                    let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                    let pc = (midi.round() as i32).rem_euclid(12) as usize;
                    // Use squared magnitude (power) so dominant pitches outweigh noise floor.
                    chroma[pc] += c * c;
                }
            }
        }
        let sum: f32 = chroma.iter().sum();
        if sum > 1e-8 {
            for v in &mut chroma {
                *v /= sum;
            }
        }
        (chroma, sum)
    };

    let mut weighted_diss = 0.0f64;
    let mut weight_sum = 0.0f64;
    let mut total_windows = 0usize;
    let mut active_windows = 0usize;

    let mut pos = 0usize;
    while pos + N_FFT <= total_frames {
        total_windows += 1;
        let mut e_a = 0.0f64;
        let mut e_b = 0.0f64;
        for i in 0..N_FFT {
            let base = (pos + i) * channels;
            let (mut ma, mut mb) = (0.0f32, 0.0f32);
            for c in 0..channels {
                ma += a_fade[base + c];
                mb += b_fade[base + c];
            }
            ma /= channels as f32;
            mb /= channels as f32;
            e_a += f64::from(ma * ma);
            e_b += f64::from(mb * mb);
            buf_a[i] = Complex::new(ma * window[i], 0.0);
            buf_b[i] = Complex::new(mb * window[i], 0.0);
        }
        let rms_a = (e_a / N_FFT as f64).sqrt();
        let rms_b = (e_b / N_FFT as f64).sqrt();
        // Only evaluate harmonic clash where BOTH decks are audibly sounding (> -42 dBFS).
        if rms_a > 0.008 && rms_b > 0.008 {
            fft.process(&mut buf_a);
            fft.process(&mut buf_b);
            for k in (min_bin - 1)..=(max_bin + 1) {
                mag_a[k] = buf_a[k].norm();
                mag_b[k] = buf_b[k].norm();
            }
            let (ca, sa) = extract_peak_chroma(&mag_a);
            let (cb, sb) = extract_peak_chroma(&mag_b);
            if sa > 1e-6 && sb > 1e-6 {
                let peak_a = ca.iter().copied().fold(0.0f32, f32::max);
                let peak_b = cb.iter().copied().fold(0.0f32, f32::max);
                if peak_a > 0.14 && peak_b > 0.14 {
                    active_windows += 1;
                    let mut frame_diss = 0.0f32;
                    for (i, &val_a) in ca.iter().enumerate() {
                        for (j, &val_b) in cb.iter().enumerate() {
                            let interval = (j + 12 - i) % 12;
                            frame_diss += val_a * val_b * INTERVAL_DISS[interval];
                        }
                    }
                    let balance_w = (rms_a.min(rms_b) / rms_a.max(rms_b)).clamp(0.0, 1.0);
                    weighted_diss += f64::from(frame_diss) * balance_w;
                    weight_sum += balance_w;
                }
            }
        }
        pos += hop;
    }

    if weight_sum <= 1e-9 || total_windows == 0 {
        return 0.0;
    }
    let mean_diss = weighted_diss / weight_sum;
    let active_frac = active_windows as f64 / total_windows as f64;
    // Scale relative to severe semitone/tritone clash (~0.36) modulated by active overlap share.
    ((mean_diss / 0.36) * (0.35 + 0.65 * active_frac)).clamp(0.0, 1.0) as f32
}

/// Pure-DSP rendered dual-deck 50 fps percussion onset-flux groove alignment (`[0, 1]`, 0 MB ML):
/// Measures whether actual rendered drum transients (kick < 250 Hz + snare 250–3500 Hz) from
/// deck A and deck B coincide in output time rather than flamming / trainwrecking.
/// Returns `(alignment_score, groove_active)`.
pub fn compute_rendered_groove_alignment(
    a_fade: &[f32],
    b_fade: &[f32],
    rate: u32,
    channels: usize,
) -> (f32, bool) {
    if channels == 0 || rate == 0 {
        return (1.0, false);
    }
    let total_frames = (a_fade.len().min(b_fade.len())) / channels;
    let hop = (rate as usize / 50).max(1); // 20 ms hop (50 fps)
    let n_hops = total_frames / hop;
    if n_hops < 25 {
        return (1.0, false);
    }

    let extract_onset = |pcm: &[f32]| -> (Vec<f32>, f32) {
        let rate_f = f64::from(rate);
        let mut lp = MeasureBiquad::low_pass(rate_f, 250.0);
        let mut mid_hp = MeasureBiquad::high_pass(rate_f, 250.0);
        let mut mid_lp = MeasureBiquad::low_pass(rate_f, 3_500.0);
        let mut env_lo = Vec::with_capacity(n_hops);
        let mut env_mid = Vec::with_capacity(n_hops);
        for h in 0..n_hops {
            let mut sum_lo = 0.0f64;
            let mut sum_mid = 0.0f64;
            for f in (h * hop)..((h + 1) * hop) {
                let base = f * channels;
                let mut m = 0.0f64;
                for c in 0..channels {
                    m += f64::from(pcm[base + c]);
                }
                m /= channels as f64;
                let lo = lp.run(m);
                let mid = mid_lp.run(mid_hp.run(m));
                sum_lo += lo * lo;
                sum_mid += mid * mid;
            }
            env_lo.push((sum_lo / hop as f64).sqrt() as f32);
            env_mid.push((sum_mid / hop as f64).sqrt() as f32);
        }
        // Positive local onset rise combining kick (60%) and snare/transient midband (40%).
        let mut raw = vec![0.0f32; n_hops];
        for i in 1..n_hops {
            let r_lo = (env_lo[i] - env_lo[i - 1]).max(0.0);
            let r_mid = (env_mid[i] - env_mid[i - 1]).max(0.0);
            raw[i] = 0.60 * r_lo + 0.40 * r_mid;
        }
        // Subtract ~200 ms local mean so steady swells do not look like drum hits.
        let mut onset = vec![0.0f32; n_hops];
        let mut peak = 0.0f32;
        let mut sum = 0.0f32;
        for i in 0..n_hops {
            let lo = i.saturating_sub(5);
            let hi = (i + 6).min(n_hops);
            let local_mean = raw[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
            let v = (raw[i] - local_mean).max(0.0);
            onset[i] = v;
            peak = peak.max(v);
            sum += v;
        }
        let mean = sum / n_hops as f32;
        let crest = if mean > 1e-6 { peak / mean } else { 0.0 };
        // Smooth with [0.25, 0.5, 0.25] (~±20 ms perceptual fusion window).
        let mut smooth = vec![0.0f32; n_hops];
        for i in 0..n_hops {
            let prev = if i > 0 { onset[i - 1] } else { 0.0 };
            let next = if i + 1 < n_hops { onset[i + 1] } else { 0.0 };
            smooth[i] = 0.25 * prev + 0.50 * onset[i] + 0.25 * next;
        }
        (smooth, if peak > 0.004 { crest } else { 0.0 })
    };

    let (oa, crest_a) = extract_onset(a_fade);
    let (ob, crest_b) = extract_onset(b_fade);
    // Require genuine percussive transients on BOTH decks; otherwise ambient/pad transition.
    if crest_a < 2.2 || crest_b < 2.2 {
        return (1.0, false);
    }

    let corr_at_lag = |lag: isize| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (i, &val_a) in oa.iter().enumerate().take(n_hops) {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n_hops {
                let x = f64::from(val_a);
                let y = f64::from(ob[j as usize]);
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
        }
        let denom = (na * nb).sqrt();
        if denom <= 1e-9 {
            0.0
        } else {
            (dot / denom) as f32
        }
    };

    // Best zero-lag alignment within ±1 hop (±20 ms fusion tolerance).
    let zero_corr = corr_at_lag(-1).max(corr_at_lag(0)).max(corr_at_lag(1));
    // Average off-beat / flamming lag correlation (60 ms .. 220 ms).
    let mut off_sum = 0.0f32;
    let mut off_cnt = 0usize;
    for lag in 3isize..=11 {
        off_sum += corr_at_lag(lag) + corr_at_lag(-lag);
        off_cnt += 2;
    }
    let off_corr = off_sum / off_cnt.max(1) as f32;

    let abs_term = (zero_corr / 0.55).clamp(0.0, 1.0);
    let contrast_term = ((zero_corr - off_corr) / 0.22).clamp(0.0, 1.0);
    let alignment = (0.55 * abs_term + 0.45 * contrast_term).clamp(0.0, 1.0);
    (alignment, true)
}

/// Pure-DSP L5 4-bar / 8-bar hypermeter phrase & section boundary alignment (`[0, 1]`).
pub fn compute_phrase_alignment(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> f32 {
    let side_score = |t: f64,
                      track: &TrackAnalysis,
                      grid: Option<&uuz_saa::BeatRegion>,
                      is_incoming: bool|
     -> f32 {
        // Track start (0.0 s) on incoming track is naturally a phrase start.
        if is_incoming && t <= 0.25 {
            return 0.90;
        }
        let mut best = 0.25f32;
        // 1. Section boundary match (strongest musical phrase edge).
        if let Some(secs) = track.sections.as_ref() {
            for s in &secs.sections {
                for edge in [f64::from(s.start), f64::from(s.end)] {
                    let dist = (edge - t).abs();
                    if dist <= 1.5 {
                        let sc = (1.0 - (dist / 1.5) as f32 * 0.35) * s.confidence.clamp(0.6, 1.0);
                        best = best.max(sc);
                    }
                }
            }
        }
        // 2. 4-bar / 8-bar hypermeter alignment on downbeat grid.
        if let Some(g) = grid {
            let dbs = downbeats(g);
            if !dbs.is_empty() && g.period > 0.0 {
                let bar_sec = 4.0 * f64::from(g.period);
                if let Some((idx, &nearest)) = dbs
                    .iter()
                    .enumerate()
                    .min_by(|a, b| (a.1 - t).abs().total_cmp(&(b.1 - t).abs()))
                {
                    let err_bars = (nearest - t).abs() / bar_sec.max(0.5);
                    if err_bars <= 0.15 {
                        // Hypermeter rank: 8-bar (0.95) > 4-bar (0.85) > 2-bar (0.68) > 1-bar (0.55)
                        let rank = if idx % 8 == 0 {
                            0.95
                        } else if idx % 4 == 0 {
                            0.85
                        } else if idx % 2 == 0 {
                            0.68
                        } else {
                            0.55
                        };
                        best = best.max(rank);
                    }
                }
            }
        }
        best.clamp(0.0, 1.0)
    };

    let a_grid = outgoing.bpm.as_ref().and_then(|b| b.tail.as_ref());
    let b_grid = incoming.bpm.as_ref().and_then(|b| b.head.as_ref());
    let s_out = side_score(plan.start_time, outgoing, a_grid, false);
    let s_in = side_score(plan.incoming_start, incoming, b_grid, true);
    0.5 * (s_out + s_in)
}

/// UUZ §2.4 Minimal-Intervention Warp Cost (`[0, 1]`):
/// `C_warp = (1/T) * sum_{i in {A,B}} integral_0^T [(ln r_i(t))^2 + beta * (d ln r_i / dt)^2] dt`
/// Normalized against a full ±8% dual-deck ramp so `Original` (no stretch) = 0.0,
/// `OutgoingOnly` (single-deck constant hold, zero overlap derivative) < `FoldedMatch` (dual ramp).
pub fn compute_warp_intervention_cost(plan: &CrossfadePlan) -> f32 {
    const N: usize = 32;
    const BETA: f64 = 1.0;
    let dur = plan.duration.max(0.5);

    let ramp_cost = |r_start: f64, r_end: f64, ramp_frac: f64| -> f64 {
        if (r_start - 1.0).abs() < 1e-5 && (r_end - 1.0).abs() < 1e-5 {
            return 0.0;
        }
        let mut sum = 0.0;
        let dt = dur / N as f64;
        for i in 0..N {
            let u = (i as f64 + 0.5) / N as f64;
            let (r, dr_du) = if ramp_frac <= 1e-4 {
                (r_end, 0.0)
            } else {
                let x = (u / ramp_frac).clamp(0.0, 1.0);
                // Smoothstep ease `3x^2 - 2x^3`, derivative `6x(1-x) / ramp_frac`
                let s = x * x * (3.0 - 2.0 * x);
                let ds = if u < ramp_frac {
                    6.0 * x * (1.0 - x) / ramp_frac
                } else {
                    0.0
                };
                (r_start + (r_end - r_start) * s, (r_end - r_start) * ds)
            };
            let ln_r = r.max(0.5).ln();
            let d_ln_r_dt = (dr_du / r.max(0.5)) / dur;
            sum += (ln_r * ln_r + BETA * d_ln_r_dt * d_ln_r_dt) * dt;
        }
        sum / dur
    };

    // Outgoing A trajectory during the transition overlap:
    let a_cost = if (plan.outgoing_rate - 1.0).abs() <= 1e-5 {
        0.0
    } else if let Some((_, to)) = plan.tempo_ramp {
        if to <= plan.start_time + 0.05 {
            // Pre-ramped outgoing-only constant hold across overlap -> zero overlap derivative!
            ramp_cost(plan.outgoing_rate, plan.outgoing_rate, 0.0)
                + 0.35 * ramp_cost(1.0, plan.outgoing_rate, 1.0)
        } else {
            let frac = ((to - plan.start_time) / dur).clamp(0.05, 1.0);
            ramp_cost(1.0, plan.outgoing_rate, frac)
        }
    } else {
        ramp_cost(plan.outgoing_rate, plan.outgoing_rate, 0.0)
    };

    // Incoming B trajectory across the overlap:
    let b_cost = if (plan.incoming_rate - 1.0).abs() <= 1e-5 {
        0.0
    } else {
        ramp_cost(plan.incoming_rate, 1.0, 1.0)
    };

    // Reference scale: 8% stretch on both sides (~ln(1.08)^2 * 1.2 ~= 0.0072).
    ((a_cost + b_cost) / 0.0072).clamp(0.0, 1.0) as f32
}

/// Output of rendering a complete seamless two-track mix (`Track A [0..exit]` + transition
/// + `Track B [entry..end]`) for production / CLI export.
#[derive(Debug, Clone)]
pub struct FullMixRender {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    pub channels: usize,
    pub lead_frames: usize,
    pub fade_frames: usize,
    pub tail_frames: usize,
    pub total_frames: usize,
    pub limiter_max_reduction_db: f32,
    pub plan_snapshot: CrossfadePlan,
}

/// Renders a complete two-track seamless mix from `0.0 s` of Track A through the full
/// transition (including `AutoMixStretch`, `tempo_ramp`, `BassSwap`, `BandMorph`, `EchoOut`,
/// and `-0.26 dBFS` overlap limiter) all the way to the final sample of Track B.
/// Never silently repairs out-of-bounds cues or zero-pads missing audio.
pub fn render_full_mix(
    sources: &PreparedPairSources,
    decoded_plan: &CrossfadePlan,
    format: OutputFormat,
    stretches: &mut StretchCache,
) -> Result<FullMixRender> {
    if sources.format != format {
        bail!(
            "source format {:?} does not match render format {:?}",
            sources.format,
            format
        );
    }
    let rate = format.sample_rate;
    let channels = format.channels;
    let a_total_frames = sources.a_pcm.len() / channels;
    let b_total_frames = sources.b_pcm.len() / channels;
    let frame_of =
        |seconds: f64| -> usize { (seconds.max(0.0) * f64::from(rate)).round() as usize };

    let mut plan = decoded_plan.clone();
    if !plan.beat_synced && matches!(plan.style, FadeStyle::BeatMix(_)) {
        plan.style = FadeStyle::Blend;
        plan.bass_swap = plan.bass_swap.map(|_| BassSwap::MIDDLE);
    }

    if !plan.start_time.is_finite() || plan.start_time < 0.0 {
        bail!(
            "invalid outgoing start_time: {:.3}s (must be >= 0)",
            plan.start_time
        );
    }
    if !plan.incoming_start.is_finite() || plan.incoming_start < 0.0 {
        bail!(
            "invalid incoming_start: {:.3}s (must be >= 0)",
            plan.incoming_start
        );
    }
    if !plan.duration.is_finite() || plan.duration < 0.25 {
        bail!(
            "invalid transition duration: {:.3}s (must be >= 0.25s)",
            plan.duration
        );
    }

    let a_dur = a_total_frames as f64 / f64::from(rate);
    let b_dur = b_total_frames as f64 / f64::from(rate);
    let a_needed_end = frame_of(plan.outgoing_end());
    let b_from_frame = frame_of(plan.incoming_start);
    let fade_frames = frame_of(plan.duration).max(1);
    let b_fade_end = b_from_frame + frame_of(plan.incoming_span());

    if a_needed_end > a_total_frames + rate as usize / 20 {
        bail!(
            "transition outgoing end ({:.2}s) exceeds Track A duration ({:.2}s)",
            plan.outgoing_end(),
            a_dur
        );
    }
    if b_fade_end > b_total_frames + rate as usize / 20 {
        bail!(
            "transition incoming end ({:.2}s) exceeds Track B duration ({:.2}s)",
            plan.incoming_start + plan.incoming_span(),
            b_dur
        );
    }

    let params = CrossfadeParams {
        curve: plan.curve,
        incoming_gain: plan.incoming_gain_adjustment as f32,
        outgoing_gain: 1.0,
        overlap_headroom_db: plan.overlap_headroom_db as f32,
        in_shape: plan.in_shape as f32,
        out_shape: plan.out_shape as f32,
        bass_swap: plan.bass_swap,
        morph: plan.morph,
        echo: plan.echo,
        style: plan.style,
    };

    // Build complete deck A stream [0 .. outgoing_end], stretching only the tempo-ramp/overlap span.
    let mut lead_frames = frame_of(plan.start_time);
    let a_end_frame = (a_needed_end + rate as usize).min(a_total_frames);
    let a_deck: Vec<f32> = if (plan.outgoing_rate - 1.0).abs() > 1e-6 {
        let ramp_from = plan.tempo_ramp.map_or(plan.start_time, |(from, _)| from);
        let split_frame = frame_of(ramp_from).min(a_total_frames);
        let stretched = stretches.outgoing(sources, &plan, split_frame, a_end_frame);
        if let Some(frames) = stretched.lead_frames {
            lead_frames = split_frame + frames;
        }
        [&sources.a_pcm[..split_frame * channels], &stretched.pcm].concat()
    } else {
        sources.a_pcm[..a_end_frame * channels].to_vec()
    };

    // Build complete deck B stream [incoming_start .. end], stretching only the overlap entry span.
    let b_deck = incoming_deck(sources, &plan, b_from_frame, b_total_frames, stretches);

    let b_deck_frames = b_deck.len() / channels;
    let tail_frames = b_deck_frames.saturating_sub(fade_frames);

    let mix_res = render_offline_mix(
        &a_deck,
        &b_deck,
        rate,
        channels,
        lead_frames,
        fade_frames,
        tail_frames,
        params,
        false,
    );

    if !mix_res.pcm.iter().all(|s| s.is_finite()) {
        bail!("non-finite samples encountered during full mix rendering");
    }

    Ok(FullMixRender {
        total_frames: mix_res.rendered_frames,
        pcm: mix_res.pcm,
        sample_rate: rate,
        channels,
        lead_frames,
        fade_frames,
        tail_frames,
        limiter_max_reduction_db: mix_res.limiter_max_reduction_db,
        plan_snapshot: plan,
    })
}

/// Pure-DSP Stereo Mid-Channel Foreground Lead Clash (`[0, 1]`, 0 MB ML):
/// Directly inspects rendered isolated stereo stems `a_fade` and `b_fade` in the 260–3400 Hz
/// melody band to distinguish true foreground clash (BOTH tracks carrying dominant centered
/// Mid lead/vocals simultaneously) from healthy accompaniment-vs-lead handoffs (one track
/// wide/recessed while the other's centered lead enters).
pub fn compute_rendered_lead_clash(
    a_fade: &[f32],
    b_fade: &[f32],
    rate: u32,
    channels: usize,
) -> f32 {
    if channels == 0 || rate == 0 {
        return 0.0;
    }
    let total_frames = (a_fade.len().min(b_fade.len())) / channels;
    let win = (rate as usize / 5).max(1); // 200 ms windows
    let n_win = total_frames / win;
    if n_win < 2 {
        return 0.0;
    }

    let rate_f = f64::from(rate);
    let is_stereo = channels >= 2;
    let mut a_mid_hp = MeasureBiquad::high_pass(rate_f, 260.0);
    let mut a_mid_lp = MeasureBiquad::low_pass(rate_f, 3_400.0);
    let mut a_side_hp = MeasureBiquad::high_pass(rate_f, 260.0);
    let mut a_side_lp = MeasureBiquad::low_pass(rate_f, 3_400.0);
    let mut b_mid_hp = MeasureBiquad::high_pass(rate_f, 260.0);
    let mut b_mid_lp = MeasureBiquad::low_pass(rate_f, 3_400.0);
    let mut b_side_hp = MeasureBiquad::high_pass(rate_f, 260.0);
    let mut b_side_lp = MeasureBiquad::low_pass(rate_f, 3_400.0);

    let mut clash_sum = 0.0f64;
    for w in 0..n_win {
        let mut am_sq = 0.0f64;
        let mut as_sq = 0.0f64;
        let mut bm_sq = 0.0f64;
        let mut bs_sq = 0.0f64;
        for f in (w * win)..((w + 1) * win) {
            let base = f * channels;
            let (am, a_s, bm, b_s) = if is_stereo {
                let (al, ar) = (f64::from(a_fade[base]), f64::from(a_fade[base + 1]));
                let (bl, br) = (f64::from(b_fade[base]), f64::from(b_fade[base + 1]));
                (
                    0.5 * (al + ar),
                    0.5 * (al - ar),
                    0.5 * (bl + br),
                    0.5 * (bl - br),
                )
            } else {
                (f64::from(a_fade[base]), 0.0, f64::from(b_fade[base]), 0.0)
            };
            let am_f = a_mid_lp.run(a_mid_hp.run(am));
            let bm_f = b_mid_lp.run(b_mid_hp.run(bm));
            am_sq += am_f * am_f;
            bm_sq += bm_f * bm_f;
            if is_stereo {
                let as_f = a_side_lp.run(a_side_hp.run(a_s));
                let bs_f = b_side_lp.run(b_side_hp.run(b_s));
                as_sq += as_f * as_f;
                bs_sq += bs_f * bs_f;
            }
        }
        let am_rms = (am_sq / win as f64).sqrt();
        let bm_rms = (bm_sq / win as f64).sqrt();
        if am_rms < 0.015 || bm_rms < 0.015 {
            continue;
        }
        // Center-panning dominance of each track in the melody band:
        let a_center = if is_stereo {
            (am_sq / (am_sq + as_sq + 1e-12)).clamp(0.0, 1.0)
        } else {
            0.70
        };
        let b_center = if is_stereo {
            (bm_sq / (bm_sq + bs_sq + 1e-12)).clamp(0.0, 1.0)
        } else {
            0.70
        };
        // Only penalize when BOTH tracks assert center-panned melodic foreground simultaneously!
        let a_fg = ((a_center - 0.40) / 0.50).clamp(0.0, 1.0);
        let b_fg = ((b_center - 0.40) / 0.50).clamp(0.0, 1.0);
        let balance = (am_rms.min(bm_rms) / am_rms.max(bm_rms)).clamp(0.0, 1.0);
        let loud_gate = ((am_rms.min(bm_rms) - 0.015) / 0.08).clamp(0.0, 1.0);
        clash_sum += a_fg.min(b_fg) * balance * loud_gate;
    }
    (clash_sum / n_win as f64 / 0.55).clamp(0.0, 1.0) as f32
}

/// Bar-synchronous orchestration & texture-opening score (`[0, 1]`, higher = cleaner handoff):
/// Rewards exiting/entering on bar-level orchestration steps and overlapping complementary
/// foreground textures (outgoing lead receding while incoming foreground enters).
pub fn compute_texture_opening_score(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> f32 {
    use uuz_saa::ForegroundAnalysis;

    let mut cue_bonus = 0.45f32;
    if let Some(bs_a) = outgoing.bar_structure.as_ref()
        && let Some(best) = bs_a
            .tail_phrase_cues
            .iter()
            .filter(|c| (f64::from(c.time_secs) - plan.start_time).abs() <= 1.2)
            .max_by(|x, y| x.strength.total_cmp(&y.strength))
    {
        cue_bonus = (0.45 + 0.55 * best.strength).clamp(0.0, 1.0);
    }
    let mut entry_bonus = 0.55f32;
    if plan.incoming_start <= 0.25 {
        entry_bonus = 0.85;
    } else if let Some(bs_b) = incoming.bar_structure.as_ref()
        && let Some(best) = bs_b
            .head_phrase_cues
            .iter()
            .filter(|c| (f64::from(c.time_secs) - plan.incoming_start).abs() <= 1.2)
            .max_by(|x, y| x.strength.total_cmp(&y.strength))
    {
        entry_bonus = (0.45 + 0.55 * best.strength).clamp(0.0, 1.0);
    }

    // Foreground complementarity across 8 sample points of the overlap:
    let complementarity = match (outgoing.foreground.as_ref(), incoming.foreground.as_ref()) {
        (Some(fa), Some(fb)) => {
            let a_ride = plan.outgoing_ride();
            let b_ride = (plan.incoming_rate - 1.0).abs().gt(&1e-6).then_some(Ride {
                from: plan.incoming_start,
                to: plan.incoming_start + plan.incoming_span(),
                start: plan.incoming_rate,
                rate: 1.0,
            });
            let mut clash = 0.0f32;
            const K: usize = 8;
            for i in 0..K {
                let frac = (i as f64 + 0.5) / K as f64;
                let tau = frac * plan.duration;
                let ta = Ride::source_after(a_ride.as_ref(), plan.start_time, tau);
                let tb = Ride::source_after(b_ride.as_ref(), plan.incoming_start, tau);
                let la = ForegroundAnalysis::value_at(&fa.lead_salience, fa.window_duration, ta);
                let lb = ForegroundAnalysis::value_at(&fb.lead_salience, fb.window_duration, tb);
                let va = ForegroundAnalysis::value_at(&fa.vocal_likelihood, fa.window_duration, ta);
                let vb = ForegroundAnalysis::value_at(&fb.vocal_likelihood, fb.window_duration, tb);
                // Simultaneous centered foreground/vocal competition reduces complementarity.
                clash += la.min(lb) * 0.6 + va.min(vb) * 0.4;
            }
            (1.0 - (clash / K as f32 / 0.45).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        }
        _ => 0.65,
    };

    (0.30 * cue_bonus + 0.25 * entry_bonus + 0.45 * complementarity).clamp(0.0, 1.0)
}

/// 4x Catmull-Rom cubic true-peak estimate per channel.
fn estimate_true_peak(pcm: &[f32], channels: usize) -> f32 {
    let frames = pcm.len() / channels;
    let sample_peak = pcm.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
    if frames < 4 || sample_peak < 1e-6 {
        return sample_peak;
    }
    let threshold = sample_peak * 0.65;
    let mut peak = sample_peak;
    for c in 0..channels {
        for f in 1..frames - 2 {
            let y1 = pcm[f * channels + c];
            let y2 = pcm[(f + 1) * channels + c];
            if y1.abs() < threshold && y2.abs() < threshold {
                continue;
            }
            let y0 = pcm[(f - 1) * channels + c];
            let y3 = pcm[(f + 2) * channels + c];
            for t in [0.25f32, 0.5, 0.75] {
                let t2 = t * t;
                let t3 = t2 * t;
                let v = 0.5
                    * ((2.0 * y1)
                        + (-y0 + y2) * t
                        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3);
                peak = peak.max(v.abs());
            }
        }
    }
    peak
}

struct MelSmoothnessStats {
    seam_jerk: f32,
    seam_peak_shock: f32,
    seam_detour: f32,
    excess_step: f32,
    excess_jerk: f32,
    excess_shock: f32,
}

struct MomentaryLoudnessStats {
    seam_max_jump_db: f32,
    seam_jerk_db: f32,
    excess_jump_db: f32,
    excess_jerk_db: f32,
}

fn percentile_f32(values: &[f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Pure-DSP 24-band log-mel trajectory smoothness over the full rendered clip, contrasting
/// `seam` (`[lead-0.5s .. lead+fade+0.5s]`) against `pre_A` and `post_B` steady contexts.
/// Uses 2048-pt Hann FFT with 200 ms hop (~5 frames/s, matching perceptual timbre integration).
/// Zero ML weights; `excess_*` metrics are strictly duration-invariant.
fn compute_rendered_mel_smoothness(
    pcm: &[f32],
    rate: u32,
    channels: usize,
    lead_frames: usize,
    fade_frames: usize,
) -> MelSmoothnessStats {
    const N_FFT: usize = 2048;
    const N_MELS: usize = 24;
    let total_frames = pcm.len() / channels;
    let hop = (rate as usize / 5).max(1); // 200 ms hop
    if total_frames <= N_FFT + 2 * hop {
        return MelSmoothnessStats {
            seam_jerk: 0.0,
            seam_peak_shock: 0.0,
            seam_detour: 1.0,
            excess_step: 0.0,
            excess_jerk: 0.0,
            excess_shock: 0.0,
        };
    }

    // Build 24 triangular mel filter edges between 60 Hz and 10 kHz.
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f64| 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0);
    let m_lo = hz_to_mel(60.0);
    let m_hi = hz_to_mel((f64::from(rate) * 0.45).min(10_000.0));
    let mut bin_edges = [0usize; N_MELS + 2];
    for (i, edge) in bin_edges.iter_mut().enumerate().take(N_MELS + 2) {
        let m = m_lo + (m_hi - m_lo) * (i as f64 / (N_MELS + 1) as f64);
        let hz = mel_to_hz(m);
        *edge = ((hz * N_FFT as f64 / f64::from(rate)).round() as usize).clamp(1, N_FFT / 2);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / N_FFT as f32).cos())
        .collect();

    let mut buf = vec![Complex::new(0.0f32, 0.0); N_FFT];
    let mut frames_vec: Vec<(usize, [f32; N_MELS])> = Vec::new();
    let mut pos = 0usize;
    while pos + N_FFT <= total_frames {
        for i in 0..N_FFT {
            let base = (pos + i) * channels;
            let mut mono = 0.0f32;
            for c in 0..channels {
                mono += pcm[base + c];
            }
            mono /= channels as f32;
            buf[i] = Complex::new(mono * window[i], 0.0);
        }
        fft.process(&mut buf);

        let mut mel = [0.0f32; N_MELS];
        for m in 0..N_MELS {
            let left = bin_edges[m];
            let center = bin_edges[m + 1].max(left + 1);
            let right = bin_edges[m + 2].max(center + 1).min(N_FFT / 2);
            let mut energy = 0.0f32;
            for (k, bin) in buf.iter().enumerate().take(center).skip(left) {
                let w = (k - left) as f32 / (center - left) as f32;
                energy += bin.norm_sqr() * w;
            }
            for (k, bin) in buf.iter().enumerate().take(right + 1).skip(center) {
                let w = (right - k) as f32 / (right - center).max(1) as f32;
                energy += bin.norm_sqr() * w;
            }
            mel[m] = (1.0 + 10.0 * energy.sqrt()).ln();
        }
        // L2-normalize mel vector for scale-invariant timbral trajectory geometry.
        let norm = mel.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut mel {
            *x /= norm;
        }
        frames_vec.push((pos + N_FFT / 2, mel));
        pos += hop;
    }

    let half_sec = rate as usize / 2;
    let seam_lo = lead_frames.saturating_sub(half_sec);
    let seam_hi = (lead_frames + fade_frames + half_sec).min(total_frames);

    let pre_frames: Vec<[f32; N_MELS]> = frames_vec
        .iter()
        .filter(|(c, _)| *c < seam_lo)
        .map(|(_, m)| *m)
        .collect();
    let seam_frames: Vec<[f32; N_MELS]> = frames_vec
        .iter()
        .filter(|(c, _)| *c >= seam_lo && *c <= seam_hi)
        .map(|(_, m)| *m)
        .collect();
    let post_frames: Vec<[f32; N_MELS]> = frames_vec
        .iter()
        .filter(|(c, _)| *c > seam_hi)
        .map(|(_, m)| *m)
        .collect();

    let segment_stats = |seg: &[[f32; N_MELS]]| -> (f32, f32, f32, Vec<f32>, f32) {
        if seg.len() < 2 {
            return (0.0, 0.0, 0.0, Vec::new(), 1.0);
        }
        let mut shocks = Vec::with_capacity(seg.len() - 1);
        let mut step_sum = 0.0f32;
        let mut peak_shock = 0.0f32;
        for w in seg.windows(2) {
            let dot: f32 = w[0].iter().zip(&w[1]).map(|(a, b)| a * b).sum();
            let shock = (1.0 - dot).max(0.0);
            peak_shock = peak_shock.max(shock);
            shocks.push(shock);
            let l2 = w[0]
                .iter()
                .zip(&w[1])
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            step_sum += l2;
        }
        let mean_step = step_sum / (seg.len() - 1) as f32;
        let jerk = if seg.len() >= 3 {
            let mut jerk_sq_sum = 0.0f32;
            for w in seg.windows(3) {
                let d2_sq: f32 = (0..N_MELS)
                    .map(|i| {
                        let d = w[2][i] - 2.0 * w[1][i] + w[0][i];
                        d * d
                    })
                    .sum();
                jerk_sq_sum += d2_sq;
            }
            (jerk_sq_sum / (seg.len() - 2) as f32).sqrt()
        } else {
            mean_step
        };
        let first = &seg[0];
        let last = seg.last().unwrap();
        let chord = first
            .iter()
            .zip(last)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let detour = step_sum / chord.max(0.15);
        (mean_step, jerk, peak_shock, shocks, detour)
    };

    let (seam_step, seam_jerk, seam_peak_shock, _, seam_detour) = segment_stats(&seam_frames);
    let (pre_step, pre_jerk, _, pre_shocks, _) = segment_stats(&pre_frames);
    let (post_step, post_jerk, _, post_shocks, _) = segment_stats(&post_frames);

    let (ctx_step, ctx_jerk) = match (pre_frames.len() >= 3, post_frames.len() >= 3) {
        (true, true) => (0.5 * (pre_step + post_step), 0.5 * (pre_jerk + post_jerk)),
        (true, false) => (pre_step, pre_jerk),
        (false, true) => (post_step, post_jerk),
        (false, false) => (0.0, 0.0),
    };
    let mut ctx_shocks = pre_shocks;
    ctx_shocks.extend(post_shocks);
    let ctx_shock_p95 = percentile_f32(&ctx_shocks, 0.95);

    MelSmoothnessStats {
        seam_jerk,
        seam_peak_shock,
        seam_detour,
        excess_step: (seam_step - ctx_step).max(0.0),
        excess_jerk: (seam_jerk - ctx_jerk).max(0.0),
        excess_shock: (seam_peak_shock - ctx_shock_p95).max(0.0),
    }
}

/// 400 ms momentary RMS loudness jump & jerk (100 ms hop), reporting both raw seam statistics
/// and context-relative `excess_*` statistics against steady `pre_A` and `post_B` contexts.
fn compute_momentary_loudness_jerk(
    pcm: &[f32],
    rate: u32,
    channels: usize,
    lead_frames: usize,
    fade_frames: usize,
) -> MomentaryLoudnessStats {
    let total_frames = pcm.len() / channels;
    let win = (rate as usize * 4 / 10).max(1);
    let hop = (rate as usize / 10).max(1);
    if total_frames <= win + 2 * hop {
        return MomentaryLoudnessStats {
            seam_max_jump_db: 0.0,
            seam_jerk_db: 0.0,
            excess_jump_db: 0.0,
            excess_jerk_db: 0.0,
        };
    }

    let mut levels: Vec<(usize, f32)> = Vec::new();
    let mut pos = 0usize;
    while pos + win <= total_frames {
        let mut sum_sq = 0.0f64;
        for f in pos..(pos + win) {
            let base = f * channels;
            let mut m = 0.0f64;
            for c in 0..channels {
                m += f64::from(pcm[base + c]);
            }
            m /= channels as f64;
            sum_sq += m * m;
        }
        let rms = (sum_sq / win as f64 + 1e-12).sqrt();
        levels.push((pos + win / 2, (20.0 * rms.log10()) as f32));
        pos += hop;
    }

    let seam_lo = lead_frames.saturating_sub(rate as usize);
    let seam_hi = (lead_frames + fade_frames + rate as usize * 3 / 2).min(total_frames);

    let pre: Vec<f32> = levels
        .iter()
        .filter(|(c, _)| *c < seam_lo)
        .map(|(_, v)| *v)
        .collect();
    let seam: Vec<f32> = levels
        .iter()
        .filter(|(c, _)| *c >= seam_lo && *c <= seam_hi)
        .map(|(_, v)| *v)
        .collect();
    let post: Vec<f32> = levels
        .iter()
        .filter(|(c, _)| *c > seam_hi)
        .map(|(_, v)| *v)
        .collect();

    let seg_loud = |vals: &[f32]| -> (f32, f32, Vec<f32>) {
        if vals.len() < 3 {
            return (0.0, 0.0, Vec::new());
        }
        let jumps: Vec<f32> = vals.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let max_jump = jumps.iter().copied().fold(0.0f32, f32::max);
        let jerk = vals
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .sum::<f32>()
            / (vals.len() - 2) as f32;
        (max_jump, jerk, jumps)
    };

    let (seam_max_jump_db, seam_jerk_db, _) = seg_loud(&seam);
    let (_, pre_jerk, pre_jumps) = seg_loud(&pre);
    let (_, post_jerk, post_jumps) = seg_loud(&post);
    let ctx_jerk = match (pre.len() >= 3, post.len() >= 3) {
        (true, true) => 0.5 * (pre_jerk + post_jerk),
        (true, false) => pre_jerk,
        (false, true) => post_jerk,
        (false, false) => 0.0,
    };
    let mut ctx_jumps = pre_jumps;
    ctx_jumps.extend(post_jumps);
    let ctx_jump_p95 = percentile_f32(&ctx_jumps, 0.95);

    MomentaryLoudnessStats {
        seam_max_jump_db,
        seam_jerk_db,
        excess_jump_db: (seam_max_jump_db - ctx_jump_p95).max(0.0),
        excess_jerk_db: (seam_jerk_db - ctx_jerk).max(0.0),
    }
}

/// `[overall, low, mid, high]` RMS in dBFS per `window` frames — exact match to SPlayer's `continuity_tests.rs`.
pub fn band_levels(signal: &[f32], rate: u32, channels: usize, window: usize) -> Vec<[f32; 4]> {
    let rate = f64::from(rate);
    let mut low = MeasureBiquad::low_pass(rate, 300.0);
    let (mut mid_hp, mut mid_lp) = (
        MeasureBiquad::high_pass(rate, 300.0),
        MeasureBiquad::low_pass(rate, 4_000.0),
    );
    let mut high = MeasureBiquad::high_pass(rate, 4_000.0);
    let db = |sum: f64, n: usize| (10.0 * (sum / n.max(1) as f64 + 1e-12).log10()) as f32;
    signal
        .chunks_exact(channels * window)
        .map(|chunk| {
            let mut sums = [0f64; 4];
            for frame in chunk.chunks_exact(channels) {
                let x = frame.iter().map(|s| f64::from(*s)).sum::<f64>() / channels as f64;
                let bands = [x, low.run(x), mid_lp.run(mid_hp.run(x)), high.run(x)];
                for (sum, value) in sums.iter_mut().zip(bands) {
                    *sum += value * value;
                }
            }
            sums.map(|sum| db(sum, window))
        })
        .collect()
}

struct MeasureBiquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl MeasureBiquad {
    fn design(rate: f64, hz: f64, high: bool) -> Self {
        let w = std::f64::consts::TAU * hz / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b = if high {
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0]
        } else {
            [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0]
        };
        Self {
            b: b.map(|x| x / a0),
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }
    fn low_pass(rate: f64, hz: f64) -> Self {
        Self::design(rate, hz, false)
    }
    fn high_pass(rate: f64, hz: f64) -> Self {
        Self::design(rate, hz, true)
    }
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Write interleaved f32 PCM to a standard 16-bit PCM WAV file and return its SHA-256 hex digest.
pub fn write_wav_16bit(path: &Path, samples: &[f32], rate: u32, channels: usize) -> Result<String> {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&(channels as u16).to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&((channels * 2) as u16).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, &bytes)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patchouli::corpus::build_pilot_corpus;
    use crate::reimu::types::AutoMixConfig;
    use crate::yukari::plan::plan_for_pair;

    #[test]
    fn reused_stretches_render_the_same_audio() {
        let native = &build_pilot_corpus(OutputFormat::default()).expect("pilot corpus")[0];
        let plan = plan_for_pair(
            &AutoMixConfig::default(),
            &native.analysis_a,
            &native.analysis_b,
        );
        assert!(plan.outgoing_rate != 1.0 && plan.incoming_rate != 1.0);
        let shorter = CrossfadePlan {
            duration: plan.duration - 2.0,
            ..plan.clone()
        };

        for sample_rate in [44_100, 48_000] {
            let format = OutputFormat {
                sample_rate,
                channels: 2,
            };
            let pair = &PreparedPairSources::from_raw_pcm_with_analyses(
                "pair",
                "stratum",
                &native.a_pcm,
                native.format.sample_rate,
                native.format.channels,
                native.source_a_hash.clone(),
                native.analysis_a.clone(),
                &native.b_pcm,
                native.format.sample_rate,
                native.format.channels,
                native.source_b_hash.clone(),
                native.analysis_b.clone(),
                format,
            )
            .unwrap();

            let mut shared = StretchCache::default();
            for (plan, min_tail_seconds) in [(&shorter, 4.0), (&plan, 4.0), (&plan, 6.0)] {
                let policy = ContextPolicy {
                    min_tail_seconds,
                    ..ContextPolicy::default()
                };
                let fresh = render_candidate(pair, plan, format, policy);
                let reused = render_candidate_with(pair, plan, format, policy, &mut shared);
                assert_eq!(fresh.status, RenderStatus::Ok);
                assert_eq!(
                    serde_json::to_string(&fresh.metrics).unwrap(),
                    serde_json::to_string(&reused.metrics).unwrap()
                );
            }
            let fresh = render_full_mix(pair, &plan, format, &mut StretchCache::default()).unwrap();
            let reused = render_full_mix(pair, &plan, format, &mut shared).unwrap();
            assert_eq!(fresh.pcm, reused.pcm);
            assert_eq!(shared.0.len(), 4, "one stretch for each deck and length");
        }
    }
}
