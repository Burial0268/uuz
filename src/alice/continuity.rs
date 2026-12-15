//! Source-domain musical continuity costs, shared by screening and rendered evaluation.
//! Use the observed song regions only. No PCM, allocations or global tempo extrapolation.

use uuz_saa::TrackAnalysis;

use crate::yukari::plan::{CrossfadePlan, Ride};

fn level(track: &TrackAnalysis, time: f64) -> Option<f64> {
    if !(0.0..f64::from(track.duration)).contains(&time) {
        return None;
    }
    // One-second RMS normalized by the track's 95th percentile RMS.
    let value = *track.energy.energy_per_second.get(time as usize)?;
    value.is_finite().then(|| f64::from(value.clamp(0.0, 1.0)))
}

fn at(series: &[f32], window: f32, time: f64) -> f64 {
    if window <= 0.0 || time < 0.0 {
        return 0.0;
    }
    series
        .get((time / f64::from(window)) as usize)
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| f64::from(v.clamp(0.0, 1.0)))
}

fn lead(track: &TrackAnalysis, time: f64) -> f64 {
    if let Some(f) = &track.foreground {
        at(&f.lead_salience, f.window_duration, time).max(at(
            &f.vocal_likelihood,
            f.window_duration,
            time,
        ))
    } else {
        track.vocal_activity.as_ref().map_or(0.0, |v| {
            at(&v.risk, v.window_duration, time) * f64::from(v.confidence.clamp(0.0, 1.0))
        })
    }
}

// Count equivalent seconds of foreground music, discounting low-level ambience
// and reverb. Limit work even if a caller supplies a cue far inside the song.
fn omitted(track: &TrackAnalysis, from: f64, to: f64) -> f64 {
    let span = to - from;
    if span <= 0.0 {
        return 0.0;
    }
    let n = (span * 2.0).ceil().clamp(1.0, 96.0) as usize;
    let step = span / n as f64;
    let mut seconds = 0.0;
    for i in 0..n {
        let time = from + (i as f64 + 0.5) * step;
        let Some(e) = level(track, time) else {
            continue;
        };
        let audible = ((e - 0.06) / 0.54).clamp(0.0, 1.0);
        seconds += step * audible * (0.65 + 0.35 * lead(track, time));
    }
    // Half cost at eight equivalent seconds, with a soft ceiling.
    seconds / (seconds + 8.0)
}

// A cut is disruptive when music continues across it. A rest on either side
// weakens the evidence, even in the middle of a nominal four-bar phrase.
fn interruption(track: &TrackAnalysis, time: f64) -> f64 {
    let before = time - 0.5;
    let after = time + 0.5;
    let (Some(left), Some(right)) = (level(track, before), level(track, after)) else {
        return 0.0;
    };
    let sustain = (left.min(right) / 0.6).min(1.0);
    let melody = lead(track, before).min(lead(track, after));
    let interior = |start: f64, end: f64| ((time - start).min(end - time) / 1.5).clamp(0.0, 1.0);
    // Complete measured phrases end on beat 16. Extend by one period to the
    // next downbeat so the intervening beat is included in the distance.
    let phrase = track.phrases.as_ref().and_then(|analysis| {
        analysis.phrases.iter().find_map(|p| {
            let start = f64::from(p.start);
            let end = start + f64::from(p.end - p.start) * (16.0 / 15.0);
            (start <= time && time < end).then(|| interior(start, end))
        })
    });
    let structural = phrase.unwrap_or_else(|| {
        let Some(analysis) = &track.sections else {
            return 0.0;
        };
        let Some(s) = analysis
            .sections
            .iter()
            .find(|s| f64::from(s.start) <= time && time < f64::from(s.end))
        else {
            return 0.0;
        };
        let confidence = s.confidence.min(analysis.confidence);
        if confidence < 0.4 {
            return 0.0;
        }
        // A long section is a weaker cue than a measured phrase.
        0.5 * f64::from(confidence.min(1.0)) * interior(s.start.into(), s.end.into())
    });
    sustain * (0.6 * structural + 0.4 * melody)
}

fn context(track: &TrackAnalysis, start: f64, end: f64) -> Option<(f64, f64)> {
    let mut power = 0.0;
    let mut percussion = 0.0;
    let mut n = 0;
    for i in 0..12 {
        let time = start + (end - start) * (f64::from(i) + 0.5) / 12.0;
        let Some(e) = level(track, time) else {
            continue;
        };
        power += e * e;
        if let Some(f) = &track.foreground {
            percussion += e * at(&f.percussive_ratio, f.window_duration, time);
        }
        n += 1;
    }
    if n == 0 {
        return None;
    }
    Some(((power / f64::from(n)).sqrt(), percussion / f64::from(n)))
}

fn energy_change(plan: &CrossfadePlan, a: &TrackAnalysis, b: &TrackAnalysis) -> f64 {
    let from = Ride::start_before(plan.outgoing_ride().as_ref(), plan.start_time, 3.0);
    let entry = plan.incoming_start;
    let post = entry + plan.incoming_span();
    let (Some((pre, drums_a)), Some((early, drums_b)), Some((late, _))) = (
        context(a, from, plan.start_time),
        context(b, entry, post.min(entry + 3.0)),
        context(b, post, post + 3.0),
    ) else {
        return 0.0;
    };
    // Approximate relative scale from song RMS and mean normalized energy.
    // This avoids comparing independently normalized quiet and loud masters
    // as if they had identical playback levels.
    let scale =
        |t: &TrackAnalysis| f64::from(t.volume.rms) / f64::from(t.energy.average_energy.max(0.05));
    let ratio = if scale(a) > 0.0 && scale(b) > 0.0 {
        (plan.incoming_gain_adjustment * scale(b) / scale(a)).clamp(0.25, 4.0)
    } else {
        1.0
    };
    // Keep modest shifts and gradual builds cheap. Sudden percussion in a
    // quiet passage carries extra risk even if the post-fade music settles.
    let change = |e: f64| ((e * ratio - pre).abs() - 0.12).max(0.0) / 0.75;
    let attack = (ratio * drums_b - drums_a).max(0.0) * (1.0 - pre);
    let speed = (4.0 / plan.duration.max(4.0)).sqrt();
    (speed * (0.45 * change(early) + 0.35 * change(late) + 0.35 * attack)).min(1.0)
}

/// Bounded costs in feature order: intro loss, outro loss, phrase cut and
/// energy discontinuity. Missing evidence contributes zero.
pub fn continuity_features(
    plan: &CrossfadePlan,
    outgoing: &TrackAnalysis,
    incoming: &TrackAnalysis,
) -> [f64; 4] {
    let end = plan.outgoing_end();
    let content_end = f64::from(outgoing.duration - outgoing.energy.trailing_silence);
    [
        omitted(incoming, 0.0, plan.incoming_start),
        omitted(outgoing, end, content_end),
        interruption(outgoing, end).max(interruption(incoming, plan.incoming_start)),
        energy_change(plan, outgoing, incoming),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reimu::AutoMixConfig;
    use crate::yukari::plan::build_time_based_plan;
    use uuz_saa::{ForegroundAnalysis, Phrase, PhraseAnalysis};

    fn track() -> TrackAnalysis {
        let mut t = uuz_saa::analyze_mono_samples(&[0.0; 8000], 8000, 1.0, false);
        t.duration = 32.0;
        t.volume.rms = 0.1;
        t.energy.energy_per_second = vec![0.8; 32];
        t.energy.average_energy = 0.8;
        t.energy.trailing_silence = 0.0;
        t.sections = None;
        t.vocal_activity = None;
        t.foreground = Some(ForegroundAnalysis {
            window_duration: 0.25,
            is_stereo: true,
            lead_salience: vec![0.0; 128],
            vocal_likelihood: vec![0.0; 128],
            percussive_ratio: vec![0.0; 128],
            harmonic_ratio: vec![],
            stereo_width: vec![],
            bass_ratio: vec![],
        });
        t
    }

    fn plan() -> CrossfadePlan {
        let mut p = build_time_based_plan(&AutoMixConfig::default(), 32.0);
        p.duration = 4.0;
        p.start_time = 28.0;
        p
    }

    #[test]
    fn skipped_music_costs_more_than_silence_and_a_lead_adds_weight() {
        let mut p = plan();
        p.incoming_start = 12.0;
        p.start_time -= 12.0;
        let mut a = track();
        let mut b = track();
        let bed = continuity_features(&p, &a, &b);
        assert!(bed[0] > 0.4 && bed[1] > 0.4);
        b.foreground.as_mut().unwrap().vocal_likelihood.fill(1.0);
        assert!(continuity_features(&p, &a, &b)[0] > bed[0]);
        b.energy.energy_per_second[..12].fill(0.0);
        a.energy.energy_per_second[20..].fill(0.03);
        let quiet = continuity_features(&p, &a, &b);
        assert_eq!(quiet[..2], [0.0, 0.0]);
    }

    #[test]
    fn measured_phrase_interior_costs_more_than_its_edges_or_a_rest() {
        let mut t = track();
        t.phrases = Some(PhraseAnalysis {
            phrases: vec![Phrase {
                start: 8.0,
                end: 15.5,
                index: 0,
            }],
            mix_in_phrase: None,
            mix_out_phrase: None,
        });
        let mut p = plan();
        p.incoming_start = 12.0;
        assert!(continuity_features(&p, &t, &t)[2] >= 0.5);
        assert_eq!(interruption(&t, 8.0), 0.0);
        assert_eq!(interruption(&t, 16.0), 0.0);
        t.energy.energy_per_second[12] = 0.0;
        assert_eq!(interruption(&t, 12.0), 0.0);
    }

    #[test]
    fn quiet_tail_into_drums_is_riskier_than_an_early_handoff() {
        let mut a = track();
        let mut b = track();
        a.energy.energy_per_second[23..].fill(0.02);
        b.foreground.as_mut().unwrap().percussive_ratio.fill(0.85);
        let mut p = plan();
        let late = continuity_features(&p, &a, &b);
        p.start_time = 19.0;
        let early = continuity_features(&p, &a, &b);
        assert!(late[3] > 0.8 && early[3] < 0.1);
        assert_eq!(early[1], 0.0);
    }

    #[test]
    fn outgoing_tempo_changes_the_amount_of_discarded_material() {
        let t = track();
        let mut p = plan();
        p.start_time = 25.0;
        let normal = continuity_features(&p, &t, &t);
        p.outgoing_rate = 1.06;
        let faster = continuity_features(&p, &t, &t);
        assert!(faster[1] < normal[1]);
    }

    #[test]
    fn missing_energy_does_not_invent_a_penalty() {
        let mut t = track();
        t.energy.energy_per_second.clear();
        let mut p = plan();
        p.start_time = 18.0;
        p.incoming_start = 4.0;
        assert_eq!(continuity_features(&p, &t, &t), [0.0; 4]);
    }
}
