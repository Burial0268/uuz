//! `youmu` — Standalone Dual-Deck Manual & Hybrid-Auto Mixing CLI
//! powered by UUZ (`uuz` + `uuz-saa`, 0 MB ML, pure Rust).
//!
//! Designed for fast hands-on mixing of any two input tracks (FLAC / MP3 / WAV / OGG / M4A / AAC):
//! - `--inspect`: Inspect BPM, key/Camelot, cues, and top candidate transitions.
//! - Default preview mode: Render a short `[lead + transition + tail]` clip for rapid iteration.
//! - `--full`: Render complete seamless two-track mix (`Track A + transition + Track B`).
//! - Manual overrides: Override exit/entry/duration/bars/snap/style/tempo/bass-swap/echo/gain
//!   on top of any planner or `--plan plan.json` (zero silent repair).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use uuz::alice::{CompactFitnessMode, SimpleMethod};
use uuz::marisa::MarisaFramework;
use uuz::reimu::mixer::{BassSwap, ECHO_MAX_DELAY, EchoOut, FadeStyle};
use uuz::reimu::resample::decode_audio_file;
use uuz::reimu::{
    ANALYSIS_VERSION, AutoMixConfig, ContextPolicy, CrossfadeCurve, OutputFormat,
    PreparedPairSources, RenderStatus, render_candidate_with, render_full_mix, write_wav_16bit,
};
use uuz::sakuya::beat_plan::downbeats;
use uuz::sakuya::tempo::RATE_RANGE;
use uuz::satori::{TrackAnalysis, analyze_pcm_interleaved};
use uuz::yukari::PairPlanningContext;
use uuz::yukari::folia::fold_ratio;
use uuz::yukari::plan::{
    CrossfadePlan, DEFAULT_OVERLAP_HEADROOM_DB, build_time_based_plan, incoming_gain, plan_for_pair,
};
use uuz_saa::{BeatRegion, camelot_relation};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannerChoice {
    Uuz,
    Ga,
    Folia,
    Splayer,
    Melox,
    Time,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnapMode {
    None,
    Beat,
    Downbeat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StyleChoice {
    Blend,
    Handoff,
    BeatMix,
    Plateau,
    RingOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TempoOverride {
    Original,
    Outgoing,
    Match,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum GainBChoice {
    Auto,
    Decibels(f64),
}

#[derive(Debug, Clone)]
struct Cli {
    track_a: PathBuf,
    track_b: PathBuf,
    out_wav: PathBuf,
    inspect: bool,
    full_mix: bool,
    planner: PlannerChoice,
    budget_b: usize,
    seed: u64,
    nkd_model: Option<PathBuf>,
    fitness_mode: CompactFitnessMode,
    load_plan: Option<PathBuf>,
    save_plan: Option<PathBuf>,
    // Manual transition overrides (all optional; None keeps base plan value)
    exit_secs: Option<f64>,
    entry_secs: Option<f64>,
    duration_secs: Option<f64>,
    bars: Option<u32>,
    snap: SnapMode,
    style: Option<StyleChoice>,
    handoff: Option<f32>,
    together: Option<f32>,
    curve: Option<CrossfadeCurve>,
    tempo: Option<TempoOverride>,
    bass_swap: Option<bool>,
    bass_swap_range: Option<(f32, f32)>,
    echo_out: Option<bool>,
    gain_b: Option<GainBChoice>,
    headroom_db: Option<f64>,
    // Preview margins & analysis disk cache
    lead_secs: f64,
    tail_secs: f64,
    cache_dir: Option<PathBuf>,
}

fn print_help() {
    println!(
        r#"youmu — Fast Dual-Deck Manual & Hybrid-Auto Two-Track Mixing CLI (UUZ, 0 MB ML)

USAGE:
  youmu <TRACK_A> <TRACK_B> [OPTIONS]
  youmu --a <TRACK_A> --b <TRACK_B> [OPTIONS]

MODES:
  --inspect                  Analyze both tracks, list cues & top auto plans, exit without WAV
  --full                     Render full seamless mix (Track A [0..exit] + mix + Track B [entry..end])
  -o, --out <WAV>            Output WAV path (default: youmu_mix.wav)
  --lead <SEC>               Preview pre-transition margin in seconds (default: 8.0)
  --tail <SEC>               Preview post-transition margin in seconds (default: 8.0)

PLANNING & PLAN JSON:
  --planner <NAME>           Base planner: uuz|ga|folia|splayer|melox|time|manual (default: uuz)
  --budget <B>               Search render budget for uuz/ga, must be > 0 (default: 8)
  --seed <N>                 Deterministic RNG seed (default: 20261214)
  --fitness <v6|v7>          Render objective for search (default: v7, which also counts skipped music)
  --nkd-model <JSON>         Override the student (a v6 student also needs --fitness v6)
  --plan <JSON>              Load exact CrossfadePlan JSON (skips search; CLI flags still override)
  --save-plan <JSON>         Save finalized CrossfadePlan JSON for reproducible editing/replay

MANUAL MIXING OVERRIDES (zero silent repair; invalid bounds fail loudly):
  --exit <SEC>               Track A exit start time (negative = offset before A sounding end, e.g. -16)
  --entry <SEC>              Track B entry start time (>= 0)
  --duration <SEC>           Transition overlap duration in seconds (>= 0.5)
  --bars <N>                 Transition duration in 4/4 bars (requires detected beat grid)
  --snap <MODE>              Snap manual exit/entry: none|beat|downbeat (default: none)
  --style <STYLE>            Fade style: blend|handoff|beatmix|plateau|ringout
  --handoff <0.1..0.9>       Handoff midpoint ratio, outside this range is rejected
  --together <0.0..0.7>      Equal-power plateau width, outside this range is rejected
  --curve <CURVE>            Crossfade curve: equal-power|linear|s-curve
  --tempo <MODE>             Tempo alignment: original|outgoing|match
  --bass-swap / --no-bass-swap
  --bass-swap-range <S:E>    Normalized bass-swap window (e.g. 0.4:0.6)
  --echo-out / --no-echo-out Enable/disable low-passed echo-out tail on outgoing track
  --gain-b <auto|dB>         Track B gain: 'auto' or -20..=12.04 dB
  --headroom <dB>            Overlap headroom attenuation in -6..=0 dB

CACHE:
  --cache-dir <DIR>          Disk cache directory for TrackAnalysis JSON (default: <temp>/youmu_cache)
  --no-cache                 Disable disk analysis cache

EXAMPLES:
  # 1. Inspect BPM, key/Camelot, cues, and candidate plans
  youmu song_a.flac song_b.mp3 --inspect

  # 2. Quick auto preview (UUZ NKD-HEO, B=8; runtime depends on input and hardware)
  youmu song_a.flac song_b.mp3 -o preview.wav

  # 3. Manual mix: exit 16s before A's end, enter B at 8.0s, 8-bar plateau mix + bass swap
  youmu song_a.flac song_b.mp3 --exit -16 --entry 8.0 --bars 8 --snap downbeat \
        --style plateau --tempo outgoing --bass-swap -o try1.wav --save-plan plan.json

  # 4. Export full two-track seamless mix from edited JSON plan
  youmu song_a.flac song_b.mp3 --plan plan.json --full -o full_mix.wav"#
    );
}

fn parse_args_from<I>(args: I) -> Result<Option<Cli>>
where
    I: IntoIterator<Item = String>,
{
    let args: Vec<String> = args.into_iter().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(None);
    }

    let mut pos: Vec<PathBuf> = Vec::new();
    let mut track_a: Option<PathBuf> = None;
    let mut track_b: Option<PathBuf> = None;
    let mut out_wav = PathBuf::from("youmu_mix.wav");
    let mut inspect = false;
    let mut full_mix = false;
    let mut planner = PlannerChoice::Uuz;
    let mut planner_explicit = false;
    let mut budget_b = 8usize;
    let mut seed = 2026_1214u64;
    let mut nkd_model = None;
    let mut fitness_mode = CompactFitnessMode::UuzV7;
    let mut load_plan = None;
    let mut save_plan = None;
    let mut exit_secs = None;
    let mut entry_secs = None;
    let mut duration_secs = None;
    let mut bars = None;
    let mut snap = SnapMode::None;
    let mut style = None;
    let mut handoff = None;
    let mut together = None;
    let mut curve = None;
    let mut tempo = None;
    let mut bass_swap = None;
    let mut bass_swap_range = None;
    let mut echo_out = None;
    let mut gain_b = None;
    let mut headroom_db = None;
    let mut lead_secs = 8.0f64;
    let mut tail_secs = 8.0f64;
    let mut cache_dir = Some(std::env::temp_dir().join("youmu_cache"));
    let mut no_cache = false;

    let mut i = 1;
    let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing value for {flag}"))
    };

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--a" => track_a = Some(PathBuf::from(next_val(&mut i, "--a")?)),
            "--b" => track_b = Some(PathBuf::from(next_val(&mut i, "--b")?)),
            "-o" | "--out" => out_wav = PathBuf::from(next_val(&mut i, arg)?),
            "--inspect" => inspect = true,
            "--full" => full_mix = true,
            "--planner" => {
                let v = next_val(&mut i, "--planner")?.to_ascii_lowercase();
                planner_explicit = true;
                planner = match v.as_str() {
                    "uuz" => PlannerChoice::Uuz,
                    "ga" => PlannerChoice::Ga,
                    "folia" => PlannerChoice::Folia,
                    "splayer" => PlannerChoice::Splayer,
                    "melox" => PlannerChoice::Melox,
                    "time" => PlannerChoice::Time,
                    "manual" => PlannerChoice::Manual,
                    _ => bail!(
                        "unknown --planner '{v}' (expected uuz|ga|folia|splayer|melox|time|manual)"
                    ),
                };
            }
            "--budget" => budget_b = next_val(&mut i, "--budget")?.parse()?,
            "--seed" => seed = next_val(&mut i, "--seed")?.parse()?,
            "--nkd-model" => nkd_model = Some(PathBuf::from(next_val(&mut i, "--nkd-model")?)),
            "--fitness" => {
                fitness_mode = match next_val(&mut i, "--fitness")?.as_str() {
                    "v6" => CompactFitnessMode::UuzV6,
                    "v7" => CompactFitnessMode::UuzV7,
                    other => bail!("unknown --fitness {other}, expected v6 or v7"),
                };
            }
            "--plan" => load_plan = Some(PathBuf::from(next_val(&mut i, "--plan")?)),
            "--save-plan" => save_plan = Some(PathBuf::from(next_val(&mut i, "--save-plan")?)),
            "--exit" => exit_secs = Some(next_val(&mut i, "--exit")?.parse()?),
            "--entry" => entry_secs = Some(next_val(&mut i, "--entry")?.parse()?),
            "--duration" => duration_secs = Some(next_val(&mut i, "--duration")?.parse()?),
            "--bars" => bars = Some(next_val(&mut i, "--bars")?.parse()?),
            "--snap" => {
                let v = next_val(&mut i, "--snap")?.to_ascii_lowercase();
                snap = match v.as_str() {
                    "none" => SnapMode::None,
                    "beat" => SnapMode::Beat,
                    "downbeat" | "bar" => SnapMode::Downbeat,
                    _ => bail!("unknown --snap '{v}' (expected none|beat|downbeat)"),
                };
            }
            "--style" => {
                let v = next_val(&mut i, "--style")?.to_ascii_lowercase();
                style = Some(match v.as_str() {
                    "blend" => StyleChoice::Blend,
                    "handoff" => StyleChoice::Handoff,
                    "beatmix" => StyleChoice::BeatMix,
                    "plateau" | "plateaumix" => StyleChoice::Plateau,
                    "ringout" => StyleChoice::RingOut,
                    _ => bail!(
                        "unknown --style '{v}' (expected blend|handoff|beatmix|plateau|ringout)"
                    ),
                });
            }
            "--handoff" => handoff = Some(next_val(&mut i, "--handoff")?.parse()?),
            "--together" => together = Some(next_val(&mut i, "--together")?.parse()?),
            "--curve" => {
                let v = next_val(&mut i, "--curve")?.to_ascii_lowercase();
                curve = Some(match v.as_str() {
                    "equal-power" | "equalpower" => CrossfadeCurve::EqualPower,
                    "linear" => CrossfadeCurve::Linear,
                    "s-curve" | "scurve" => CrossfadeCurve::SCurve,
                    _ => bail!("unknown --curve '{v}' (expected equal-power|linear|s-curve)"),
                });
            }
            "--tempo" => {
                let v = next_val(&mut i, "--tempo")?.to_ascii_lowercase();
                tempo = Some(match v.as_str() {
                    "original" | "none" => TempoOverride::Original,
                    "outgoing" | "outgoing-only" => TempoOverride::Outgoing,
                    "match" | "folded" => TempoOverride::Match,
                    _ => bail!("unknown --tempo '{v}' (expected original|outgoing|match)"),
                });
            }
            "--bass-swap" => bass_swap = Some(true),
            "--no-bass-swap" => bass_swap = Some(false),
            "--bass-swap-range" => {
                let v = next_val(&mut i, "--bass-swap-range")?;
                let (a, b) = v.split_once(':').ok_or_else(|| {
                    anyhow::anyhow!("--bass-swap-range expects <start:end>, e.g. 0.4:0.6")
                })?;
                let s: f32 = a.parse()?;
                let e: f32 = b.parse()?;
                if !(0.0..=1.0).contains(&s) || !(0.0..=1.0).contains(&e) || e <= s {
                    bail!("invalid --bass-swap-range {s}:{e} (require 0 <= start < end <= 1)");
                }
                bass_swap = Some(true);
                bass_swap_range = Some((s, e));
            }
            "--echo-out" => echo_out = Some(true),
            "--no-echo-out" => echo_out = Some(false),
            "--gain-b" => {
                let v = next_val(&mut i, "--gain-b")?.to_ascii_lowercase();
                if v == "auto" {
                    gain_b = Some(GainBChoice::Auto);
                } else {
                    let trimmed = v.trim_end_matches("db");
                    let db: f64 = trimmed.parse().with_context(|| {
                        format!("invalid --gain-b '{v}' (expected 'auto' or dB)")
                    })?;
                    gain_b = Some(GainBChoice::Decibels(db));
                }
            }
            "--headroom" => {
                let v = next_val(&mut i, "--headroom")?;
                let trimmed = v.to_ascii_lowercase();
                let db: f64 = trimmed.trim_end_matches("db").parse()?;
                headroom_db = Some(db);
            }
            "--lead" => lead_secs = next_val(&mut i, "--lead")?.parse()?,
            "--tail" => tail_secs = next_val(&mut i, "--tail")?.parse()?,
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            other if other.starts_with('-') => {
                bail!("unknown flag '{other}' (run with --help for usage)")
            }
            positional => pos.push(PathBuf::from(positional)),
        }
        i += 1;
    }

    if track_a.is_none() && !pos.is_empty() {
        track_a = Some(pos.remove(0));
    }
    if track_b.is_none() && !pos.is_empty() {
        track_b = Some(pos.remove(0));
    }
    if !pos.is_empty() {
        bail!("unexpected extra positional arguments: {:?}", pos);
    }

    let track_a = track_a.ok_or_else(|| anyhow::anyhow!("missing Track A path (use --help)"))?;
    let track_b = track_b.ok_or_else(|| anyhow::anyhow!("missing Track B path (use --help)"))?;

    if duration_secs.is_some() && bars.is_some() {
        bail!("cannot specify both --duration and --bars at the same time");
    }

    validate_cli_ranges(
        budget_b,
        exit_secs,
        entry_secs,
        duration_secs,
        bars,
        handoff,
        together,
        gain_b,
        headroom_db,
        lead_secs,
        tail_secs,
    )?;

    // If the user explicitly supplied exit, entry, and duration/bars without asking for a search
    // planner, default straight to `Manual` (0 ms planning) so manual iteration is instantaneous.
    if !planner_explicit
        && load_plan.is_none()
        && !inspect
        && exit_secs.is_some()
        && entry_secs.is_some()
        && (duration_secs.is_some() || bars.is_some())
    {
        planner = PlannerChoice::Manual;
    }

    Ok(Some(Cli {
        track_a,
        track_b,
        out_wav,
        inspect,
        full_mix,
        planner,
        budget_b,
        seed,
        nkd_model,
        fitness_mode,
        load_plan,
        save_plan,
        exit_secs,
        entry_secs,
        duration_secs,
        bars,
        snap,
        style,
        handoff,
        together,
        curve,
        tempo,
        bass_swap,
        bass_swap_range,
        echo_out,
        gain_b,
        headroom_db,
        lead_secs,
        tail_secs,
        cache_dir: if no_cache { None } else { cache_dir },
    }))
}

#[allow(clippy::too_many_arguments)]
fn validate_cli_ranges(
    budget_b: usize,
    exit_secs: Option<f64>,
    entry_secs: Option<f64>,
    duration_secs: Option<f64>,
    bars: Option<u32>,
    handoff: Option<f32>,
    together: Option<f32>,
    gain_b: Option<GainBChoice>,
    headroom_db: Option<f64>,
    lead_secs: f64,
    tail_secs: f64,
) -> Result<()> {
    if budget_b == 0 {
        bail!("--budget must be greater than zero");
    }
    if let Some(exit) = exit_secs
        && !exit.is_finite()
    {
        bail!("--exit must be finite (got {exit})");
    }
    if let Some(entry) = entry_secs
        && (!entry.is_finite() || entry < 0.0)
    {
        bail!("--entry must be finite and >= 0.0s (got {entry})");
    }
    if let Some(duration) = duration_secs
        && (!duration.is_finite() || duration < 0.5)
    {
        bail!("--duration must be finite and >= 0.5s (got {duration})");
    }
    if let Some(bar_count) = bars
        && !(1..=32).contains(&bar_count)
    {
        bail!("--bars must be in 1..=32 (got {bar_count})");
    }
    if let Some(value) = handoff
        && (!value.is_finite() || !(0.1..=0.9).contains(&value))
    {
        bail!("--handoff must be in 0.1..=0.9 (got {value})");
    }
    if let Some(value) = together
        && (!value.is_finite() || !(0.0..=0.7).contains(&value))
    {
        bail!("--together must be in 0.0..=0.7 (got {value})");
    }
    if let Some(GainBChoice::Decibels(db)) = gain_b {
        let min_db = 20.0 * 0.1_f64.log10();
        let max_db = 20.0 * 4.0_f64.log10();
        if !db.is_finite() || !(min_db..=max_db).contains(&db) {
            bail!("--gain-b dB must be in {min_db:.2}..={max_db:.2} dB (got {db})");
        }
    }
    if let Some(headroom) = headroom_db
        && (!headroom.is_finite() || !(-6.0..=0.0).contains(&headroom))
    {
        bail!("--headroom must be in -6.0..=0.0 dB (got {headroom})");
    }
    if !lead_secs.is_finite() || lead_secs < 0.0 {
        bail!("--lead must be finite and >= 0.0s (got {lead_secs})");
    }
    if !tail_secs.is_finite() || tail_secs < 0.5 {
        bail!("--tail must be finite and >= 0.5s (got {tail_secs})");
    }
    Ok(())
}

fn load_or_analyze_track(
    path: &Path,
    cache_dir: Option<&Path>,
) -> Result<(uuz::reimu::resample::DecodedAudio, TrackAnalysis, bool)> {
    let dec = decode_audio_file(path)
        .with_context(|| format!("failed to decode audio file {}", path.display()))?;
    let cache_path = cache_dir.map(|dir| {
        dir.join(format!(
            "{}_{}.json",
            ANALYSIS_VERSION,
            &dec.sha256_hex[..dec.sha256_hex.len().min(24)]
        ))
    });
    if let Some(ref cp) = cache_path
        && cp.is_file()
        && let Ok(text) = std::fs::read_to_string(cp)
        && let Ok(an) = serde_json::from_str::<TrackAnalysis>(&text)
    {
        return Ok((dec, an, true));
    }
    let frames = dec.samples.len() / dec.channels.max(1);
    let dur = frames as f32 / dec.sample_rate as f32;
    let an = analyze_pcm_interleaved(&dec.samples, dec.sample_rate, dec.channels, dur, true);
    if let Some(ref cp) = cache_path {
        if let Some(parent) = cp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string(&an) {
            let _ = std::fs::write(cp, text);
        }
    }
    Ok((dec, an, false))
}

fn nearest_grid_point(region: &BeatRegion, t: f64, mode: SnapMode) -> Option<f64> {
    match mode {
        SnapMode::None => None,
        SnapMode::Beat => region
            .beats
            .iter()
            .map(|&b| f64::from(b))
            .min_by(|a, b| (*a - t).abs().total_cmp(&(*b - t).abs())),
        SnapMode::Downbeat => {
            let dbs = downbeats(region);
            if !dbs.is_empty() {
                dbs.into_iter()
                    .min_by(|a, b| (*a - t).abs().total_cmp(&(*b - t).abs()))
            } else {
                region
                    .beats
                    .iter()
                    .map(|&b| f64::from(b))
                    .min_by(|a, b| (*a - t).abs().total_cmp(&(*b - t).abs()))
            }
        }
    }
}

fn resolve_exit_time(raw_exit: f64, analysis_a: &TrackAnalysis) -> f64 {
    let sounding_end =
        (f64::from(analysis_a.duration) - f64::from(analysis_a.energy.trailing_silence)).max(0.0);
    if raw_exit < 0.0 {
        sounding_end + raw_exit
    } else {
        raw_exit
    }
}

fn default_echo_out(plan: &CrossfadePlan, analysis_a: &TrackAnalysis) -> EchoOut {
    let period = analysis_a
        .bpm
        .as_ref()
        .and_then(|b| b.tail.as_ref())
        .map(|r| r.period)
        .filter(|&p| p > 0.15)
        .unwrap_or(0.5);
    let delay = (period * 0.5).clamp(0.12, ECHO_MAX_DELAY);
    let dur = (plan.duration as f32 * 0.65).clamp(1.2, 4.5);
    EchoOut {
        delay,
        feedback: 0.52,
        cutoff_hz: 1_800.0,
        wet: 0.42,
        start: (plan.duration as f32 * 0.45).max(0.0),
        attack: (dur * 0.12).clamp(0.03, 0.35),
        duration: dur,
    }
}

fn apply_manual_overrides(
    base: CrossfadePlan,
    cli: &Cli,
    config: &AutoMixConfig,
    analysis_a: &TrackAnalysis,
    analysis_b: &TrackAnalysis,
) -> Result<(CrossfadePlan, Vec<String>)> {
    let mut plan = base;
    let mut notes: Vec<String> = Vec::new();
    let tail_grid = analysis_a.bpm.as_ref().and_then(|b| b.tail.as_ref());
    let head_grid = analysis_b.bpm.as_ref().and_then(|b| b.head.as_ref());

    // 1. Duration or bars
    if let Some(d) = cli.duration_secs {
        if !d.is_finite() || d < 0.5 {
            bail!("--duration must be >= 0.5s (got {d})");
        }
        plan.duration = d;
    } else if let Some(n_bars) = cli.bars {
        if n_bars == 0 || n_bars > 32 {
            bail!("--bars must be in 1..=32 (got {n_bars})");
        }
        let period = tail_grid
            .or(head_grid)
            .map(|g| f64::from(g.period))
            .filter(|&p| p > 0.1)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "--bars {n_bars} requested, but neither Track A tail nor Track B head has a stable beat grid; specify --duration <sec> instead"
                )
            })?;
        plan.duration = f64::from(n_bars) * 4.0 * period;
        notes.push(format!(
            "bars={n_bars} -> duration={:.2}s (beat period {:.3}s)",
            plan.duration, period
        ));
    }

    // 2. Exit / Entry timestamps (+ optional beat/downbeat snapping)
    if let Some(raw_exit) = cli.exit_secs {
        let resolved = resolve_exit_time(raw_exit, analysis_a);
        if !resolved.is_finite() || resolved < 0.0 {
            bail!(
                "--exit resolves to {:.3}s, outside Track A's sounding range",
                resolved
            );
        }
        if cli.snap != SnapMode::None {
            if let Some(grid) = tail_grid {
                if let Some(snapped) = nearest_grid_point(grid, resolved, cli.snap) {
                    notes.push(format!(
                        "exit snapped ({:?}): {:.3}s -> {:.3}s (delta {:+.0}ms)",
                        cli.snap,
                        resolved,
                        snapped,
                        (snapped - resolved) * 1000.0
                    ));
                    plan.start_time = snapped;
                } else {
                    plan.start_time = resolved;
                }
            } else {
                notes.push("exit snap skipped: Track A tail has no beat grid".to_string());
                plan.start_time = resolved;
            }
        } else {
            plan.start_time = resolved;
        }
    }

    if let Some(raw_entry) = cli.entry_secs {
        if raw_entry < 0.0 || !raw_entry.is_finite() {
            bail!("--entry must be >= 0.0s (got {raw_entry})");
        }
        if cli.snap != SnapMode::None {
            if let Some(grid) = head_grid {
                if let Some(snapped) = nearest_grid_point(grid, raw_entry, cli.snap) {
                    notes.push(format!(
                        "entry snapped ({:?}): {:.3}s -> {:.3}s (delta {:+.0}ms)",
                        cli.snap,
                        raw_entry,
                        snapped,
                        (snapped - raw_entry) * 1000.0
                    ));
                    plan.incoming_start = snapped;
                } else {
                    plan.incoming_start = raw_entry;
                }
            } else {
                notes.push("entry snap skipped: Track B head has no beat grid".to_string());
                plan.incoming_start = raw_entry;
            }
        } else {
            plan.incoming_start = raw_entry;
        }
    }

    // 3. Tempo override
    if let Some(tmode) = cli.tempo {
        match tmode {
            TempoOverride::Original => {
                plan.outgoing_rate = 1.0;
                plan.incoming_rate = 1.0;
                plan.tempo_ramp = None;
            }
            TempoOverride::Outgoing | TempoOverride::Match => {
                let (Some(ta), Some(tb)) = (tail_grid, head_grid) else {
                    bail!(
                        "--tempo {:?} requires stable beat grids on both Track A tail and Track B head",
                        tmode
                    );
                };
                let bpm_a = 60.0 / f64::from(ta.period);
                let bpm_b = 60.0 / f64::from(tb.period);
                let folded = fold_ratio(bpm_b / bpm_a);
                if !RATE_RANGE.contains(&folded) {
                    bail!(
                        "tempo ratio {:.3} ({:.1} -> {:.1} BPM) exceeds safe stretch range [{:.3}, {:.3}]; use --tempo original",
                        folded,
                        bpm_a,
                        bpm_b,
                        RATE_RANGE.start(),
                        RATE_RANGE.end()
                    );
                }
                match tmode {
                    TempoOverride::Outgoing => {
                        let ramp_secs = (plan.duration * 0.4).clamp(1.5, 6.0);
                        let ramp_from = (plan.start_time - ramp_secs).max(0.0);
                        plan.outgoing_rate = folded;
                        plan.incoming_rate = 1.0;
                        plan.tempo_ramp = Some((ramp_from, plan.start_time));
                        plan.beat_synced = true;
                    }
                    TempoOverride::Match => {
                        let half_out = folded.sqrt();
                        plan.outgoing_rate = half_out;
                        plan.incoming_rate = 1.0 / half_out;
                        plan.tempo_ramp =
                            Some((plan.start_time, plan.start_time + plan.duration * 0.6));
                        plan.beat_synced = true;
                    }
                    TempoOverride::Original => unreachable!(),
                }
            }
        }
    }

    // 4. Style, handoff, together, curve
    let h_val = cli.handoff.unwrap_or(0.5);
    let t_val = cli.together.unwrap_or(0.5);
    if let Some(st) = cli.style {
        plan.style = match st {
            StyleChoice::Blend => FadeStyle::Blend,
            StyleChoice::Handoff => FadeStyle::Handoff(h_val),
            StyleChoice::BeatMix => {
                plan.beat_synced = true;
                FadeStyle::BeatMix(h_val)
            }
            StyleChoice::Plateau => FadeStyle::PlateauMix {
                handoff: h_val,
                together: t_val,
            },
            StyleChoice::RingOut => FadeStyle::RingOut {
                handoff: h_val,
                landed: (h_val + 0.25).min(0.95),
            },
        };
    } else if cli.handoff.is_some() || cli.together.is_some() {
        plan.style = match plan.style {
            FadeStyle::Handoff(_) => FadeStyle::Handoff(h_val),
            FadeStyle::BeatMix(_) => FadeStyle::BeatMix(h_val),
            FadeStyle::PlateauMix {
                handoff: ho,
                together: to,
            } => FadeStyle::PlateauMix {
                handoff: cli.handoff.unwrap_or(ho),
                together: cli.together.unwrap_or(to),
            },
            FadeStyle::RingOut {
                handoff: ho,
                landed,
            } => FadeStyle::RingOut {
                handoff: cli.handoff.unwrap_or(ho),
                landed,
            },
            other => other,
        };
    }

    if let Some(c) = cli.curve {
        plan.curve = c;
    }

    // 5. Bass swap, echo out, gain B, overlap headroom
    if let Some(enable) = cli.bass_swap {
        if enable {
            plan.bass_swap = Some(match cli.bass_swap_range {
                Some((start, end)) => BassSwap { start, end },
                None => plan.bass_swap.unwrap_or(BassSwap::MIDDLE),
            });
        } else {
            plan.bass_swap = None;
        }
    }
    if let Some(enable) = cli.echo_out {
        plan.echo = if enable {
            Some(
                plan.echo
                    .unwrap_or_else(|| default_echo_out(&plan, analysis_a)),
            )
        } else {
            None
        };
    }
    if let Some(gb) = cli.gain_b {
        plan.incoming_gain_adjustment = match gb {
            GainBChoice::Auto => incoming_gain(config, 1.0, Some(analysis_a), Some(analysis_b)),
            GainBChoice::Decibels(db) => 10f64.powf(db / 20.0),
        };
    }
    if let Some(hr) = cli.headroom_db {
        plan.overlap_headroom_db = hr;
    }

    // 6. Strict bounds validation (zero silent repair!)
    let a_dur = f64::from(analysis_a.duration);
    let b_dur = f64::from(analysis_b.duration);
    if !plan.start_time.is_finite()
        || !plan.incoming_start.is_finite()
        || !plan.duration.is_finite()
    {
        bail!("transition times and duration must be finite");
    }
    if plan.start_time < 0.0 || plan.outgoing_end() > a_dur + 0.05 {
        bail!(
            "outgoing transition [{:.2}s .. {:.2}s] out of Track A bounds [0.00s .. {:.2}s]",
            plan.start_time,
            plan.outgoing_end(),
            a_dur
        );
    }
    if plan.incoming_start < 0.0 || plan.incoming_start + plan.incoming_span() > b_dur + 0.05 {
        bail!(
            "incoming transition [{:.2}s .. {:.2}s] out of Track B bounds [0.00s .. {:.2}s]",
            plan.incoming_start,
            plan.incoming_start + plan.incoming_span(),
            b_dur
        );
    }

    Ok((plan, notes))
}

fn fmt_bpm(reg: Option<&BeatRegion>) -> String {
    match reg {
        Some(r) if r.period > 0.0 => format!(
            "{:.1} BPM (stab={:.0}%, db={})",
            60.0 / r.period,
            r.stability * 100.0,
            r.downbeat.map_or("-".to_string(), |d| d.to_string())
        ),
        _ => "none / unsteady".to_string(),
    }
}

fn fmt_key(an: &TrackAnalysis) -> String {
    match &an.key {
        Some(k) => format!(
            "{} (conf={:.0}%)",
            k.overall.name(),
            k.overall.confidence * 100.0
        ),
        None => "unknown".to_string(),
    }
}

fn print_inspect(cli: &Cli, pair: &PreparedPairSources, fw: &mut MarisaFramework) {
    let a = &pair.analysis_a;
    let b = &pair.analysis_b;
    let cam_rel = format!("{:?}", camelot_relation(a.key.as_ref(), b.key.as_ref()));

    println!("=== youmu — Track Pair Inspection ===");
    println!(
        "Track A: {} | {:.2}s | {} Hz {}ch | {:.1} LUFS | Key: {} | Tail: {}",
        cli.track_a.display(),
        a.duration,
        pair.a_native_rate,
        pair.a_native_channels,
        a.volume.estimated_lufs,
        fmt_key(a),
        fmt_bpm(a.bpm.as_ref().and_then(|x| x.tail.as_ref()))
    );
    println!(
        "Track B: {} | {:.2}s | {} Hz {}ch | {:.1} LUFS | Key: {} | Head: {}",
        cli.track_b.display(),
        b.duration,
        pair.b_native_rate,
        pair.b_native_channels,
        b.volume.estimated_lufs,
        fmt_key(b),
        fmt_bpm(b.bpm.as_ref().and_then(|x| x.head.as_ref()))
    );
    println!(
        "Harmony: Camelot relation = {cam_rel} | Auto B gain = {:+.2} dB\n",
        20.0 * incoming_gain(&fw.config, 1.0, Some(a), Some(b)).log10()
    );

    let ctx = PairPlanningContext::build(&fw.config, a, b);
    println!(
        "Top Outgoing Cues (Track A, sounding_end={:.2}s):",
        ctx.effective_end
    );
    for c in ctx.cues.outgoing.iter().take(8) {
        println!(
            "  [{:2}] {:>7.2}s (end {:+.1}s) | grid={} | {:?}",
            c.id.0,
            c.time,
            c.time - ctx.effective_end,
            if c.on_tail_grid { "Y" } else { "N" },
            c.source
        );
    }
    println!("\nTop Incoming Cues (Track B):");
    for c in ctx.cues.incoming.iter().take(8) {
        println!(
            "  [{:2}] {:>7.2}s | grid={} | {:?}",
            c.id.0,
            c.time,
            if c.on_head_grid { "Y" } else { "N" },
            c.source
        );
    }

    println!("\nRecommended Auto Plans (Budget B={}):", cli.budget_b);
    println!(
        "{:<14} {:>7} {:>7} {:>6} {:<22} {:>11} {:>6} {:>6} {:>6}",
        "Planner", "Exit", "Entry", "Dur", "Style", "Rates(A/B)", "LowCl", "HarmC", "Groov"
    );
    for (label, method) in [
        ("uuz (NKD-HEO)", SimpleMethod::UuzNkdHeo),
        ("folia_hybrid", SimpleMethod::FoliaHybrid),
        ("splayer", SimpleMethod::CurrentPlanner),
        ("time", SimpleMethod::TimeCrossfade),
    ] {
        let res = fw.plan_pair(pair, method, cli.budget_b, cli.seed);
        let p = &res.best.plan;
        let m = &res.best.metrics;
        println!(
            "{:<14} {:>6.2}s {:>6.2}s {:>5.2}s {:<22} {:>5.3}/{:<5.3} {:>5.2}s {:>6.2} {:>6.2}",
            label,
            p.start_time,
            p.incoming_start,
            p.duration,
            format!("{:?}", p.style),
            p.outgoing_rate,
            p.incoming_rate,
            m.low_clash_secs,
            m.rendered_harmonic_clash,
            m.rendered_groove_alignment
        );
    }
}

fn build_base_plan(
    cli: &Cli,
    pair: &PreparedPairSources,
    fw: &mut MarisaFramework,
) -> Result<(CrossfadePlan, String)> {
    if let Some(ref ppath) = cli.load_plan {
        let text = std::fs::read_to_string(ppath)
            .with_context(|| format!("failed to read --plan {}", ppath.display()))?;
        let plan: CrossfadePlan = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse CrossfadePlan JSON {}", ppath.display()))?;
        return Ok((plan, format!("json({})", ppath.display())));
    }

    let plan = match cli.planner {
        PlannerChoice::Manual => {
            let mut p = build_time_based_plan(&fw.config, f64::from(pair.analysis_a.duration));
            p.incoming_gain_adjustment = incoming_gain(
                &fw.config,
                1.0,
                Some(&pair.analysis_a),
                Some(&pair.analysis_b),
            );
            p.overlap_headroom_db = DEFAULT_OVERLAP_HEADROOM_DB;
            p
        }
        PlannerChoice::Time => {
            build_time_based_plan(&fw.config, f64::from(pair.analysis_a.duration))
        }
        PlannerChoice::Splayer => plan_for_pair(&fw.config, &pair.analysis_a, &pair.analysis_b),
        PlannerChoice::Folia => {
            fw.plan_pair(pair, SimpleMethod::FoliaHybrid, 1, cli.seed)
                .best
                .plan
        }
        PlannerChoice::Melox => {
            fw.plan_pair(pair, SimpleMethod::MeloXGrid, 1, cli.seed)
                .best
                .plan
        }
        PlannerChoice::Ga => {
            fw.plan_pair(pair, SimpleMethod::CompactGa, cli.budget_b, cli.seed)
                .best
                .plan
        }
        PlannerChoice::Uuz => {
            fw.plan_pair(pair, SimpleMethod::UuzNkdHeo, cli.budget_b, cli.seed)
                .best
                .plan
        }
    };
    Ok((plan, format!("{:?}", cli.planner)))
}

fn main() -> Result<()> {
    let Some(cli) = parse_args_from(std::env::args())? else {
        print_help();
        return Ok(());
    };

    let t0 = Instant::now();
    let format = OutputFormat::default();
    let path_a = cli.track_a.as_path();
    let path_b = cli.track_b.as_path();
    let cache_ref = cli.cache_dir.as_deref();
    let (res_a, res_b) = std::thread::scope(|scope| {
        let ha = scope.spawn(move || load_or_analyze_track(path_a, cache_ref));
        let hb = scope.spawn(move || load_or_analyze_track(path_b, cache_ref));
        let ra = ha.join().unwrap();
        let rb = hb.join().unwrap();
        (ra, rb)
    });
    let (dec_a, an_a, hit_a) = res_a?;
    let (dec_b, an_b, hit_b) = res_b?;

    let pair = PreparedPairSources::from_raw_pcm_with_analyses(
        "youmu_manual_pair",
        "manual",
        &dec_a.samples,
        dec_a.sample_rate,
        dec_a.channels,
        dec_a.sha256_hex,
        an_a,
        &dec_b.samples,
        dec_b.sample_rate,
        dec_b.channels,
        dec_b.sha256_hex,
        an_b,
        format,
    )?;
    let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut fw = MarisaFramework {
        config: AutoMixConfig::default(),
        format,
        ..MarisaFramework::default()
    }
    .try_with_fitness(cli.fitness_mode, cli.nkd_model.as_deref())?;

    if cli.inspect {
        print_inspect(&cli, &pair, &mut fw);
        println!(
            "\nPrepared in {:.1} ms (analysis cache hits: A={}, B={})",
            prep_ms, hit_a, hit_b
        );
        return Ok(());
    }

    let t_plan = Instant::now();
    let (base_plan, base_label) = build_base_plan(&cli, &pair, &mut fw)?;
    let (final_plan, notes) = apply_manual_overrides(
        base_plan,
        &cli,
        &fw.config,
        &pair.analysis_a,
        &pair.analysis_b,
    )?;
    let plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;

    if let Some(ref save_path) = cli.save_plan {
        if let Some(parent) = save_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(save_path, serde_json::to_string_pretty(&final_plan)?)?;
    }

    // Run transition-window diagnostic audit (always fast, gives safety gates + physical metrics).
    let audit_policy = ContextPolicy {
        lead_seconds: cli.lead_secs,
        min_tail_seconds: cli.tail_secs,
        target_total_seconds: None,
        render_isolated_decks: true,
        keep_pcm: !cli.full_mix,
        hash_pcm: false,
    };
    let t_ren = Instant::now();
    let audit = render_candidate_with(
        &pair,
        &final_plan,
        format,
        audit_policy,
        &mut fw.render_cache.stretches,
    );
    if let RenderStatus::Failed(reason) = &audit.status {
        bail!("render failed: {reason}");
    }

    if let Some(parent) = cli.out_wav.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let (out_secs, wav_sha, mode_label, limiter_db) = if cli.full_mix {
        let full = render_full_mix(&pair, &final_plan, format, &mut fw.render_cache.stretches)?;
        let sha = write_wav_16bit(&cli.out_wav, &full.pcm, full.sample_rate, full.channels)?;
        let secs = full.total_frames as f64 / f64::from(full.sample_rate);
        (secs, sha, "FULL MIX", full.limiter_max_reduction_db)
    } else {
        let pcm = audit
            .pcm
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("preview render produced no PCM"))?;
        let sha = write_wav_16bit(&cli.out_wav, pcm, format.sample_rate, format.channels)?;
        let secs = audit.metrics.rendered_frames as f64 / f64::from(format.sample_rate);
        (secs, sha, "PREVIEW", audit.metrics.limiter_max_reduction_db)
    };
    let render_ms = t_ren.elapsed().as_secs_f64() * 1000.0;

    let m = &audit.metrics;
    println!("=== youmu — {mode_label} Complete ===");
    println!("  Base planner : {base_label}");
    println!(
        "  Transition   : A exit {:.3}s -> B entry {:.3}s | duration {:.3}s | style {:?}",
        final_plan.start_time, final_plan.incoming_start, final_plan.duration, final_plan.style
    );
    println!(
        "  Tempo / DSP  : rate A={:.4}, B={:.4} | bass_swap={} | echo={} | B_gain={:+.2} dB | headroom={:.1} dB",
        final_plan.outgoing_rate,
        final_plan.incoming_rate,
        final_plan.bass_swap.map_or("off".to_string(), |b| format!(
            "{:.2}..{:.2}",
            b.start, b.end
        )),
        if final_plan.echo.is_some() {
            "on"
        } else {
            "off"
        },
        20.0 * final_plan.incoming_gain_adjustment.max(1e-6).log10(),
        final_plan.overlap_headroom_db
    );
    for n in &notes {
        println!("  Note         : {n}");
    }
    println!(
        "  Audit        : safety={} | low_clash={:.2}s | harm_clash={:.2} | groove={:.2} | lead_clash={:.2} | post_step={:+.2} dB | limiter={:.2} dB | warp={:.3}",
        if m.safety_passed { "PASS" } else { "WARN" },
        m.low_clash_secs,
        m.rendered_harmonic_clash,
        m.rendered_groove_alignment,
        m.rendered_lead_clash,
        m.post_completion_step_db,
        limiter_db,
        m.warp_intervention_cost
    );
    if !m.safety_failures.is_empty() {
        println!("  Safety warns : {:?}", m.safety_failures);
    }
    if let Some(ref sp) = cli.save_plan {
        println!("  Saved plan   : {}", sp.display());
    }
    println!(
        "  Output WAV   : {} ({:.2}s, 48kHz 16-bit stereo, sha256={})",
        cli.out_wav.display(),
        out_secs,
        &wav_sha[..16]
    );
    println!(
        "  Timing       : prep={:.0}ms (cache A={}, B={}) | plan={:.0}ms | render+write={:.0}ms",
        prep_ms, hit_a, hit_b, plan_ms, render_ms
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuz::patchouli::corpus::build_pilot_corpus;

    #[test]
    fn cli_parses_positional_and_manual_override_flags() {
        let args = vec![
            "youmu",
            "a.flac",
            "b.mp3",
            "--exit",
            "-16.5",
            "--entry",
            "4.0",
            "--bars",
            "4",
            "--snap",
            "downbeat",
            "--style",
            "plateau",
            "--together",
            "0.55",
            "--tempo",
            "outgoing",
            "--bass-swap-range",
            "0.35:0.65",
            "--gain-b",
            "-1.5dB",
            "--full",
            "-o",
            "mix.wav",
        ]
        .into_iter()
        .map(String::from);
        let cli = parse_args_from(args).unwrap().unwrap();
        assert_eq!(cli.track_a, PathBuf::from("a.flac"));
        assert_eq!(cli.track_b, PathBuf::from("b.mp3"));
        assert_eq!(cli.exit_secs, Some(-16.5));
        assert_eq!(cli.entry_secs, Some(4.0));
        assert_eq!(cli.bars, Some(4));
        assert_eq!(cli.snap, SnapMode::Downbeat);
        assert_eq!(cli.style, Some(StyleChoice::Plateau));
        assert_eq!(cli.together, Some(0.55));
        assert_eq!(cli.tempo, Some(TempoOverride::Outgoing));
        assert_eq!(cli.bass_swap, Some(true));
        assert_eq!(cli.bass_swap_range, Some((0.35, 0.65)));
        assert_eq!(cli.gain_b, Some(GainBChoice::Decibels(-1.5)));
        assert!(cli.full_mix);
        assert_eq!(cli.out_wav, PathBuf::from("mix.wav"));
    }

    #[test]
    fn cli_rejects_out_of_range_values_instead_of_clamping() {
        let invalid_cases: &[&[&str]] = &[
            &["--budget", "0"],
            &["--lead", "-0.1"],
            &["--lead", "NaN"],
            &["--tail", "0.49"],
            &["--tail", "inf"],
            &["--handoff", "0.09"],
            &["--handoff", "0.91"],
            &["--together", "-0.01"],
            &["--together", "0.71"],
            &["--gain-b", "-20.1dB"],
            &["--gain-b", "13dB"],
            &["--headroom", "-6.1"],
            &["--headroom", "0.1"],
            &["--entry", "NaN"],
            &["--duration", "NaN"],
            &["--bars", "0"],
            &["--bars", "33"],
        ];

        for flags in invalid_cases {
            let mut argv = vec!["youmu", "a.wav", "b.wav"];
            argv.extend_from_slice(flags);
            let result = parse_args_from(argv.into_iter().map(String::from));
            assert!(result.is_err(), "accepted out-of-range args {flags:?}");
        }

        let endpoint_values = [
            "youmu",
            "a.wav",
            "b.wav",
            "--handoff",
            "0.1",
            "--together",
            "0.7",
            "--gain-b",
            "-20dB",
            "--headroom",
            "-6",
            "--lead",
            "0",
            "--tail",
            "0.5",
            "--budget",
            "1",
        ];
        assert!(parse_args_from(endpoint_values.into_iter().map(String::from)).is_ok());
    }

    #[test]
    fn manual_overrides_and_full_mix_render_preserve_bounds_and_duration() {
        let format = OutputFormat::default();
        let pairs = build_pilot_corpus(format).expect("pilot corpus");
        let pair = &pairs[0];
        let config = AutoMixConfig::default();

        let base = build_time_based_plan(&config, f64::from(pair.analysis_a.duration));
        let cli = parse_args_from(
            [
                "youmu",
                "a.wav",
                "b.wav",
                "--exit",
                "-12.0",
                "--entry",
                "4.0",
                "--bars",
                "4",
                "--snap",
                "beat",
                "--style",
                "plateau",
                "--bass-swap",
                "--gain-b",
                "0dB",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();

        let (plan, notes) =
            apply_manual_overrides(base, &cli, &config, &pair.analysis_a, &pair.analysis_b)
                .expect("valid manual overrides");
        assert!(!notes.is_empty());
        assert!(matches!(plan.style, FadeStyle::PlateauMix { .. }));
        assert!(plan.bass_swap.is_some());
        assert!((plan.incoming_gain_adjustment - 1.0).abs() < 1e-6);

        let full = render_full_mix(pair, &plan, format, &mut Default::default())
            .expect("full mix render succeeds");
        let total_s = full.total_frames as f64 / f64::from(format.sample_rate);
        let expected_s =
            plan.start_time + (f64::from(pair.analysis_b.duration) - plan.incoming_start);
        assert!(
            (total_s - expected_s).abs() < 0.25,
            "full mix duration {total_s:.2}s should match Track A lead + Track B remainder {expected_s:.2}s"
        );

        // Out-of-bounds manual exit must fail loudly (no silent repair!)
        let bad_cli = parse_args_from(
            [
                "youmu",
                "a.wav",
                "b.wav",
                "--exit",
                "999.0",
                "--duration",
                "4.0",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(
            apply_manual_overrides(
                plan.clone(),
                &bad_cli,
                &config,
                &pair.analysis_a,
                &pair.analysis_b,
            )
            .is_err()
        );

        let too_early = parse_args_from(
            [
                "youmu",
                "a.wav",
                "b.wav",
                "--exit",
                "-999",
                "--entry",
                "0",
                "--duration",
                "0.5",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(
            apply_manual_overrides(
                plan,
                &too_early,
                &config,
                &pair.analysis_a,
                &pair.analysis_b
            )
            .is_err()
        );
    }
}
