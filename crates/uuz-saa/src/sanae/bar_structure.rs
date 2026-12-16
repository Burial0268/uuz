//! Bar-Synchronous Music-Theory Structure & Orchestration Texture Analysis (0 MB ML).
//!
//! Upgrades fixed-second Foote segmentation into bar-aligned musical phrasing:
//!   - Aggregates HPSS percussive share, bass share, stereo Mid/Side foreground lead
//!     salience, vocal likelihood, stereo width, and energy onto every 4/4 bar.
//!   - Detects **orchestration / instrumentation steps** (e.g., drums/lead dropping out
//!     into an instrumental outro, or full band entering after a stripped intro).
//!   - Identifies **texture openings** (low-density bars where another track's foreground
//!     can enter cleanly without fighting the outgoing lead instrument).

use serde::{Deserialize, Serialize};

use crate::satori::foreground::ForegroundAnalysis;
use crate::{BPMResult, BeatRegion, EnergyAnalysis};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BarDescriptor {
    pub bar_index: usize,
    pub start_secs: f32,
    pub end_secs: f32,
    pub lead_salience: f32,
    pub vocal_likelihood: f32,
    pub percussive_ratio: f32,
    pub bass_ratio: f32,
    pub stereo_width: f32,
    pub energy: f32,
    /// Composite instrumentation occupancy `[0, 1]`; low values mark clean texture openings.
    pub texture_density: f32,
    /// Multi-bar orchestration/arrangement transition strength at `start_secs` `[0, 1]`.
    pub orchestration_step: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BarPhraseCue {
    pub time_secs: f32,
    pub bar_index: usize,
    pub strength: f32,
    pub orchestration_step: f32,
    pub texture_density_after: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BarStructureAnalysis {
    pub head_bars: Vec<BarDescriptor>,
    pub tail_bars: Vec<BarDescriptor>,
    pub head_phrase_cues: Vec<BarPhraseCue>,
    pub tail_phrase_cues: Vec<BarPhraseCue>,
}

fn bar_downbeat_times(region: &BeatRegion) -> Vec<f32> {
    if region.beats.len() < 8 {
        return Vec::new();
    }
    let Some(start) = region.downbeat.map(usize::from) else {
        return Vec::new();
    };
    if start >= region.beats.len() {
        return Vec::new();
    }
    region.beats[start..].iter().step_by(4).copied().collect()
}

fn mean_window(series: &[f32], dt: f32, t0: f32, t1: f32) -> f32 {
    if series.is_empty() || dt <= 0.0 || t1 <= t0 {
        return 0.0;
    }
    let lo = ((t0 / dt).floor().max(0.0) as usize).min(series.len() - 1);
    let hi = ((t1 / dt).ceil().max(0.0) as usize)
        .min(series.len())
        .max(lo + 1);
    series[lo..hi].iter().sum::<f32>() / (hi - lo) as f32
}

fn analyze_region_bars(
    region: &BeatRegion,
    fg: &ForegroundAnalysis,
    energy: &EnergyAnalysis,
) -> (Vec<BarDescriptor>, Vec<BarPhraseCue>) {
    let dbs = bar_downbeat_times(region);
    if dbs.len() < 3 || region.period <= 0.0 {
        return (Vec::new(), Vec::new());
    }
    let bar_len = region.period * 4.0;
    let mut bars = Vec::with_capacity(dbs.len());
    for (idx, &t0) in dbs.iter().enumerate() {
        let t1 = dbs.get(idx + 1).copied().unwrap_or(t0 + bar_len);
        let lead = mean_window(&fg.lead_salience, fg.window_duration, t0, t1);
        let vocal = mean_window(&fg.vocal_likelihood, fg.window_duration, t0, t1);
        let perc = mean_window(&fg.percussive_ratio, fg.window_duration, t0, t1);
        let bass = mean_window(&fg.bass_ratio, fg.window_duration, t0, t1);
        let width = mean_window(&fg.stereo_width, fg.window_duration, t0, t1);
        let eng = mean_window(&energy.energy_per_second, 1.0, t0, t1);
        let density = (0.35 * lead + 0.25 * perc + 0.20 * bass + 0.20 * eng).clamp(0.0, 1.0);
        bars.push(BarDescriptor {
            bar_index: idx,
            start_secs: t0,
            end_secs: t1,
            lead_salience: lead,
            vocal_likelihood: vocal,
            percussive_ratio: perc,
            bass_ratio: bass,
            stereo_width: width,
            energy: eng,
            texture_density: density,
            orchestration_step: 0.0,
        });
    }

    // Compute 2-bar orchestration contrast (before vs after each bar line).
    let n = bars.len();
    for i in 1..n {
        let pre_lo = i.saturating_sub(2);
        let post_hi = (i + 2).min(n);
        let avg_feat = |range: std::ops::Range<usize>| -> [f32; 5] {
            let cnt = (range.end - range.start).max(1) as f32;
            let mut acc = [0.0f32; 5];
            for b in &bars[range] {
                acc[0] += b.lead_salience;
                acc[1] += b.percussive_ratio;
                acc[2] += b.bass_ratio;
                acc[3] += b.stereo_width;
                acc[4] += b.energy;
            }
            for x in &mut acc {
                *x /= cnt;
            }
            acc
        };
        let pre = avg_feat(pre_lo..i);
        let post = avg_feat(i..post_hi);
        let diff = (pre[0] - post[0]).abs() * 0.30
            + (pre[1] - post[1]).abs() * 0.25
            + (pre[2] - post[2]).abs() * 0.15
            + (pre[3] - post[3]).abs() * 0.10
            + (pre[4] - post[4]).abs() * 0.20;
        bars[i].orchestration_step = (diff / 0.35).clamp(0.0, 1.0);
    }

    // Rank bar-synchronous phrase cues combining orchestration step + 4/8-bar hypermeter.
    let mut cues = Vec::new();
    for i in 0..n {
        let step = bars[i].orchestration_step;
        let is_local_peak = i > 0
            && step >= 0.22
            && step >= bars[i - 1].orchestration_step
            && (i + 1 >= n || step >= bars[i + 1].orchestration_step);
        let hypermeter = if i % 8 == 0 {
            0.35
        } else if i % 4 == 0 {
            0.25
        } else {
            0.0
        };
        if is_local_peak || i % 4 == 0 {
            let strength = (step * 0.70 + hypermeter).clamp(0.0, 1.0);
            cues.push(BarPhraseCue {
                time_secs: bars[i].start_secs,
                bar_index: i,
                strength,
                orchestration_step: step,
                texture_density_after: bars[i].texture_density,
            });
        }
    }
    (bars, cues)
}

pub fn analyze_bar_structure(
    bpm: Option<&BPMResult>,
    fg: Option<&ForegroundAnalysis>,
    energy: &EnergyAnalysis,
) -> Option<BarStructureAnalysis> {
    let (bpm, fg) = (bpm?, fg?);
    let (head_bars, head_phrase_cues) = bpm
        .head
        .as_ref()
        .map(|r| analyze_region_bars(r, fg, energy))
        .unwrap_or_default();
    let (tail_bars, tail_phrase_cues) = bpm
        .tail
        .as_ref()
        .map(|r| analyze_region_bars(r, fg, energy))
        .unwrap_or_default();
    if head_bars.is_empty() && tail_bars.is_empty() {
        return None;
    }
    Some(BarStructureAnalysis {
        head_bars,
        tail_bars,
        head_phrase_cues,
        tail_phrase_cues,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::satori::foreground::FOREGROUND_WINDOW_SECS;

    #[test]
    fn bar_structure_does_not_guess_when_downbeat_is_unknown() {
        let region = BeatRegion {
            beats: (0..32).map(|i| i as f32 * 0.5).collect(),
            phase: 0.0,
            period: 0.5,
            stability: 0.98,
            coverage: 16.0,
            confidence: 0.95,
            meter_confidence: 0.0,
            downbeat: None,
        };
        let fg = ForegroundAnalysis {
            window_duration: FOREGROUND_WINDOW_SECS,
            is_stereo: false,
            lead_salience: Vec::new(),
            vocal_likelihood: Vec::new(),
            percussive_ratio: Vec::new(),
            harmonic_ratio: Vec::new(),
            stereo_width: Vec::new(),
            bass_ratio: Vec::new(),
        };
        let energy = EnergyAnalysis {
            energy_per_second: Vec::new(),
            outro_start_offset: 0.0,
            intro_end_offset: 0.0,
            average_energy: 0.0,
            trailing_silence: 0.0,
            is_fade_out: false,
        };

        let (bars, cues) = analyze_region_bars(&region, &fg, &energy);
        assert!(bars.is_empty());
        assert!(cues.is_empty());

        let mut invalid_downbeat = region;
        invalid_downbeat.downbeat = Some(invalid_downbeat.beats.len() as u8);
        let (bars, cues) = analyze_region_bars(&invalid_downbeat, &fg, &energy);
        assert!(bars.is_empty());
        assert!(cues.is_empty());
    }

    #[test]
    fn bar_structure_detects_orchestration_step_at_exact_bar_boundary() {
        // 120 BPM -> 0.5 s/beat, 2.0 s/bar. 8 bars = 16 s.
        // Bars 0..4: sparse wide bed (low lead, low drums); Bars 4..8: full band (high lead + drums).
        let beats: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
        let region = BeatRegion {
            beats,
            phase: 0.0,
            period: 0.5,
            stability: 0.98,
            coverage: 16.0,
            confidence: 0.95,
            meter_confidence: 0.9,
            downbeat: Some(0),
        };
        let n_win = (16.0 / FOREGROUND_WINDOW_SECS) as usize;
        let mut lead = vec![0.10; n_win];
        let mut perc = vec![0.10; n_win];
        let mut bass = vec![0.15; n_win];
        let mut width = vec![0.75; n_win];
        for w in (n_win / 2)..n_win {
            lead[w] = 0.85;
            perc[w] = 0.70;
            bass[w] = 0.55;
            width[w] = 0.25;
        }
        let fg = ForegroundAnalysis {
            window_duration: FOREGROUND_WINDOW_SECS,
            is_stereo: true,
            lead_salience: lead,
            vocal_likelihood: vec![0.0; n_win],
            percussive_ratio: perc,
            harmonic_ratio: vec![0.5; n_win],
            stereo_width: width,
            bass_ratio: bass,
        };
        let energy = EnergyAnalysis {
            energy_per_second: (0..16).map(|s| if s < 8 { 0.35 } else { 0.95 }).collect(),
            outro_start_offset: 4.0,
            intro_end_offset: 8.0,
            average_energy: 0.65,
            trailing_silence: 0.0,
            is_fade_out: false,
        };

        let (bars, cues) = analyze_region_bars(&region, &fg, &energy);
        assert_eq!(bars.len(), 8);
        let peak_bar = bars
            .iter()
            .max_by(|a, b| a.orchestration_step.total_cmp(&b.orchestration_step))
            .unwrap();
        assert_eq!(
            peak_bar.bar_index, 4,
            "must detect exact bar-4 entry at 8.0 s"
        );
        assert!(peak_bar.orchestration_step > 0.80);
        assert!(cues.iter().any(|c| c.bar_index == 4 && c.strength > 0.75));
    }
}
