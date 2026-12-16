//! `uuz` CLI — Research Workbench & Benchmark Runner.
//!
//! Supported subcommands:
//! - `build-manifest`   Scan an audio directory and emit a stratified artist-disjoint JSON manifest.
//! - `analyze-track`    Decode and analyze a single audio track with `uuz-saa`, printing or saving JSON.
//! - `dump-nkd-dataset` Collect real-render `J_uuz` teacher labels for offline NKD distillation.
//! - `paper-bench` / `compare-simple` Run same-budget multi-method benchmarks and export blind WAVs.
//! - `compact-ga-ablation` Compare numeric and typed CompactGA operators on tuning-only data.
//! - `run-all` / `stage0` / `stage2` Run Stage 0/1 space census, coverage gates, and Stage 2 GA studies.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

use uuz::alice::compact::{CompactFitnessMode, build_compact_space};
use uuz::alice::continuity::continuity_features;
use uuz::alice::fitness::{
    FITNESS_V7_VERSION, ProxyWeights, ProxyWeightsV6, continuity_objective, evaluate_uuz_fitness_v6,
};
use uuz::alice::nkd::{NkdDatasetRow, NkdStudentModel, extract_virtual_features};
use uuz::alice::search::{DeterministicRng, GaParams};
use uuz::patchouli::corpus::{
    CorpusManifest, PairManifestEntry, build_pilot_corpus, load_manifest_pairs,
    normalize_artist_identity, normalize_track_identity, validate_manifest_partition,
};
use uuz::patchouli::report::{
    ComparisonCacheMode, run_compact_ga_ablation, run_simple_comparison, run_stage0_and_stage1,
    run_stage2_benchmark,
};
use uuz::reimu::renderer::{ANALYSIS_VERSION, ContextPolicy, OutputFormat, render_candidate};
use uuz::reimu::resample::{decode_audio_file, to_mono};
use uuz::reimu::types::AutoMixConfig;
use uuz::sakuya::beat_plan::{MIX_STABILITY, PLACE_STABILITY};
use uuz::satori::analyze_pcm_interleaved;
use uuz::yukari::folia::fold_ratio;
use uuz::yukari::genome::{PairPlanningContext, RecipeKind};

struct CliArgs {
    command: String,
    budget_b: usize,
    num_seeds: usize,
    out_dir: PathBuf,
    manifest: Option<PathBuf>,
    scan_dirs: Vec<PathBuf>,
    exclude_manifests: Vec<PathBuf>,
    audio_file: Option<PathBuf>,
    num_pairs: usize,
    export_blind: bool,
    ga_pop: usize,
    fitness: Option<String>,
    nkd_model: Option<PathBuf>,
    compute_budget_ms: Option<f64>,
    reference_report: Option<PathBuf>,
    /// Shortest exported clip, in seconds from the start of the fade.
    min_window_secs: f64,
    cache_mode: String,
    split: String,
}

fn parse_args() -> Result<CliArgs> {
    let args: Vec<String> = std::env::args().collect();
    let show_help = args
        .iter()
        .skip(1)
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"));
    let command = if show_help {
        "help".to_string()
    } else {
        args.get(1)
            .cloned()
            .unwrap_or_else(|| "run-all".to_string())
    };
    let mut budget_b = if command == "compact-ga-ablation" {
        16usize
    } else {
        64usize
    };
    let mut num_seeds = if command == "compact-ga-ablation" {
        11usize
    } else {
        10usize
    };
    let mut out_dir = PathBuf::from(if command == "compact-ga-ablation" {
        "artifacts/compact_ga_ablation_v1"
    } else {
        "artifacts/pilot_run"
    });
    let mut manifest = None;
    let mut scan_dirs = Vec::new();
    let mut exclude_manifests = Vec::new();
    let mut audio_file = None;
    let mut num_pairs = 16usize;
    let mut export_blind = false;
    let mut ga_pop = 32usize;
    let mut fitness = None;
    let mut nkd_model = None;
    let mut compute_budget_ms = None;
    let mut reference_report = None;
    let mut min_window_secs = 0.0f64;
    let mut cache_mode = "cold".to_string();
    let mut split = "all".to_string();

    let mut i = if show_help { args.len() } else { 2 };
    while i < args.len() {
        match args[i].as_str() {
            "--budget" => {
                i += 1;
                budget_b = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --budget"))?
                    .parse()?;
            }
            "--seeds" => {
                i += 1;
                num_seeds = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --seeds"))?
                    .parse()?;
            }
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --out"))?,
                );
            }
            "--manifest" => {
                i += 1;
                manifest = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --manifest"))?,
                ));
            }
            "--dir" => {
                i += 1;
                scan_dirs.push(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --dir"))?,
                ));
            }
            "--exclude-manifest" => {
                i += 1;
                exclude_manifests
                    .push(PathBuf::from(args.get(i).ok_or_else(|| {
                        anyhow::anyhow!("missing --exclude-manifest")
                    })?));
            }
            "--audio" => {
                i += 1;
                audio_file = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --audio"))?,
                ));
            }
            "--pairs" => {
                i += 1;
                num_pairs = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --pairs"))?
                    .parse()?;
            }
            "--pop" => {
                i += 1;
                ga_pop = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --pop"))?
                    .parse()?;
            }
            "--fitness" => {
                i += 1;
                fitness = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --fitness"))?
                        .clone(),
                );
            }
            "--nkd-model" => {
                i += 1;
                nkd_model = Some(PathBuf::from(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --nkd-model"))?,
                ));
            }
            "--compute-ms" => {
                i += 1;
                compute_budget_ms = Some(
                    args.get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing --compute-ms"))?
                        .parse()?,
                );
            }
            "--reference-report" => {
                i += 1;
                reference_report =
                    Some(PathBuf::from(args.get(i).ok_or_else(|| {
                        anyhow::anyhow!("missing --reference-report")
                    })?));
            }
            "--min-window-secs" => {
                i += 1;
                min_window_secs = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --min-window-secs"))?
                    .parse()?;
                anyhow::ensure!(
                    min_window_secs.is_finite() && min_window_secs >= 0.0,
                    "--min-window-secs must be a finite number of seconds, zero or more"
                );
            }
            "--cache-mode" => {
                i += 1;
                cache_mode = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --cache-mode"))?
                    .clone();
            }
            "--split" => {
                i += 1;
                split = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing --split"))?
                    .clone();
            }
            "--export-blind" => {
                export_blind = true;
            }
            other => bail!("unknown argument: {other}"),
        }
        i += 1;
    }

    Ok(CliArgs {
        command,
        budget_b,
        num_seeds,
        out_dir,
        manifest,
        scan_dirs,
        exclude_manifests,
        audio_file,
        num_pairs,
        export_blind,
        ga_pop,
        fitness,
        nkd_model,
        compute_budget_ms,
        reference_report,
        min_window_secs,
        cache_mode,
        split,
    })
}

fn validate_command(command: &str) -> Result<()> {
    const COMMANDS: &[&str] = &[
        "build-manifest",
        "analyze-track",
        "dump-nkd-dataset",
        "compact-ga-ablation",
        "compare-simple",
        "paper-bench",
        "run-all",
        "stage0",
        "stage1",
        "stage2",
    ];
    ensure!(
        command == "help" || COMMANDS.contains(&command),
        "unknown command '{command}'. Use --help for usage. Valid commands: {}",
        COMMANDS.join(", ")
    );
    Ok(())
}

fn print_usage() {
    println!(
        "uuz — research and benchmark CLI\n\nCommands:\n  build-manifest --dir <audio_dir> [--dir <audio_dir> ...] [--exclude-manifest <manifest.json> ...] [--pairs N] [--out DIR]\n  analyze-track --audio <file> [--out PATH]\n  dump-nkd-dataset --manifest <manifest.json> [--fitness v6|v7] [--budget N] [--out DIR]\n  paper-bench --manifest <manifest.json> [--split all|tuning|holdout] [--fitness v6|v7] [--budget N] [--seeds N] [--cache-mode cold|warm-replay] [--compute-ms N] [--min-window-secs N] [--out DIR]\n  compare-simple [--manifest <manifest.json>] [--fitness v2|v3|v4|v5|v6|v7] [--budget N]\n  compact-ga-ablation --manifest <tuning_manifest.json> [--budget N] [--seeds N] [--compute-ms N]\n  stage0 | stage1 | stage2 | run-all\n\nCommon options:\n  --manifest <PATH>       Source manifest for real audio\n  --dir <PATH>            Audio directory, repeat for multiple directories\n  --exclude-manifest PATH Previous source identities to exclude, repeat as needed\n  --pairs <N>             Number of new manifest pairs (build-manifest, default 16)\n  --split <SPLIT>         paper-bench subset: all, tuning, or holdout\n  --budget <N>            Candidate render budget\n  --seeds <N>             Number of stochastic seeds\n  --nkd-model <PATH>      Frozen Student model JSON\n  --cache-mode <MODE>     paper-bench cache mode: cold or warm-replay\n  --compute-ms <N>        Per-run CPU cap. One in-progress candidate may finish past it\n  --min-window-secs <N>   Minimum exported clip length after fade onset\n  --out <DIR>             Artifact output directory\n  -h, --help              Show this help"
    );
}

fn validate_tuning_manifest(path: &Path) -> Result<(String, BTreeMap<String, String>)> {
    let bytes = std::fs::read(path)?;
    let manifest: CorpusManifest = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest.pairs.len() == 8,
        "CompactGA v1 requires exactly eight tuning pairs"
    );
    let mut pair_ids = HashSet::new();
    for pair in &manifest.pairs {
        ensure!(
            pair.split == "tuning",
            "CompactGA ablation accepts tuning-only manifests, found split '{}' for pair {}",
            pair.split,
            pair.pair_id
        );
        ensure!(
            pair_ids.insert(pair.pair_id.as_str()),
            "duplicate pair ID {} in manifest",
            pair.pair_id
        );
    }
    let artist_group_ids = connected_artist_group_ids(&manifest.pairs)?;
    Ok((format!("{:x}", Sha256::digest(bytes)), artist_group_ids))
}

fn connected_artist_group_ids(pairs: &[PairManifestEntry]) -> Result<BTreeMap<String, String>> {
    let mut adjacency: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
    let mut pair_artists: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for pair in pairs {
        let artists: Vec<String> = pair
            .artist_family
            .split("__to__")
            .map(str::trim)
            .filter(|artist| !artist.is_empty())
            .map(str::to_lowercase)
            .collect();
        ensure!(
            artists.len() == 2,
            "invalid artist_family for pair {}",
            pair.pair_id
        );
        for artist in &artists {
            adjacency.entry(artist.clone()).or_default();
        }
        for window in artists.windows(2) {
            adjacency
                .entry(window[0].clone())
                .or_default()
                .insert(window[1].clone());
            adjacency
                .entry(window[1].clone())
                .or_default()
                .insert(window[0].clone());
        }
        pair_artists.insert(pair.pair_id.clone(), artists);
    }

    // Group connected artist families while keeping names out of the report. The
    // traversal and IDs are stable because the adjacency map is ordered.
    let mut component_by_artist = BTreeMap::new();
    let mut group_index = 0usize;
    for root in adjacency.keys() {
        if component_by_artist.contains_key(root) {
            continue;
        }
        let mut stack = vec![root.clone()];
        while let Some(artist) = stack.pop() {
            if component_by_artist.contains_key(&artist) {
                continue;
            }
            component_by_artist.insert(artist.clone(), group_index);
            if let Some(neighbors) = adjacency.get(&artist) {
                stack.extend(
                    neighbors
                        .iter()
                        .filter(|neighbor| !component_by_artist.contains_key(*neighbor))
                        .cloned(),
                );
            }
        }
        group_index += 1;
    }
    let artist_group_ids = pair_artists
        .into_iter()
        .map(|(pair_id, artists)| {
            let group = component_by_artist[&artists[0]];
            (pair_id, format!("ag_{group:03}"))
        })
        .collect();
    Ok(artist_group_ids)
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

fn split_for_artist_pair(
    artist_a: &str,
    artist_b: &str,
    split_by_artist: &BTreeMap<String, &'static str>,
    split_counts: [usize; 2],
) -> Option<&'static str> {
    let split_a = split_by_artist.get(artist_a).copied();
    let split_b = split_by_artist.get(artist_b).copied();
    match (split_a, split_b) {
        (Some(a), Some(b)) if a != b => None,
        (Some(a), _) | (_, Some(a)) => Some(a),
        (None, None) if split_counts[0] <= split_counts[1] => Some("tuning"),
        (None, None) => Some("holdout"),
    }
}

fn validated_nkd_dataset_splits(
    manifest: Option<&CorpusManifest>,
    loaded_pair_ids: &[String],
    selected_split: &str,
) -> Result<BTreeMap<String, String>> {
    let manifest = manifest.ok_or_else(|| {
        anyhow::anyhow!(
            "dump-nkd-dataset requires --manifest with an explicit, validated tuning/holdout split"
        )
    })?;
    validate_manifest_partition(manifest)?;

    let split_by_pair: BTreeMap<String, String> = manifest
        .pairs
        .iter()
        .map(|entry| (entry.pair_id.clone(), entry.split.clone()))
        .collect();
    let declared_pair_ids: BTreeSet<&str> = split_by_pair.keys().map(String::as_str).collect();
    let loaded_pair_id_set: BTreeSet<&str> = loaded_pair_ids.iter().map(String::as_str).collect();
    ensure!(
        loaded_pair_id_set.len() == loaded_pair_ids.len(),
        "loaded corpus contains duplicate pair IDs"
    );
    if selected_split == "all" {
        ensure!(
            declared_pair_ids == loaded_pair_id_set,
            "manifest pair IDs must exactly match loaded corpus pair IDs"
        );
    } else {
        ensure!(
            loaded_pair_id_set.iter().all(|pair_id| {
                split_by_pair
                    .get(*pair_id)
                    .is_some_and(|split| split == selected_split)
            }),
            "loaded pair IDs do not match requested split '{}'",
            selected_split
        );
    }
    Ok(split_by_pair)
}

fn compact_ga_run_metadata(
    manifest_sha256: &str,
    nkd_model_path: &Path,
) -> Result<serde_json::Value> {
    let cwd = std::env::current_dir()?;
    let git_head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&cwd)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let git_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(&cwd)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .is_some_and(|output| !output.stdout.is_empty());
    let source_paths = [
        "src/alice/compact.rs",
        "src/alice/search.rs",
        "src/alice/fitness.rs",
        "src/alice/continuity.rs",
        "src/alice/nkd.rs",
        "src/patchouli/report.rs",
        "src/main.rs",
    ];
    let source_sha256: BTreeMap<String, String> = source_paths
        .iter()
        .map(|relative| Ok(((*relative).to_string(), sha256_file(&cwd.join(relative))?)))
        .collect::<Result<_>>()?;
    let binary_sha256 = sha256_file(&std::env::current_exe()?)?;
    let available_parallelism = std::thread::available_parallelism().map(usize::from).ok();
    Ok(serde_json::json!({
        "git_head": git_head,
        "git_worktree_dirty": git_dirty,
        "manifest_sha256": manifest_sha256,
        "nkd_model_sha256": sha256_file(nkd_model_path)?,
        "source_sha256": source_sha256,
        "binary_sha256": binary_sha256,
        "os": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        "available_parallelism": available_parallelism,
    }))
}

#[allow(clippy::too_many_arguments)]
fn simple_benchmark_run_metadata(
    manifest_path: Option<&Path>,
    pairs: &[uuz::reimu::renderer::PreparedPairSources],
    nkd_model_path: &Path,
    fitness: &str,
    split: &str,
    cache_mode: ComparisonCacheMode,
    budget_b: usize,
    compute_budget_ms: Option<f64>,
    seeds: &[u64],
    pair_preparation_wall_ms: f64,
    pair_preparation_cpu_ms: Option<f64>,
    benchmark_wall_ms: f64,
    benchmark_cpu_ms: Option<f64>,
) -> Result<serde_json::Value> {
    let cwd = std::env::current_dir()?;
    let git_head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&cwd)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let git_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(&cwd)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .is_some_and(|output| !output.stdout.is_empty());
    let source_paths = [
        "src/main.rs",
        "src/patchouli/report.rs",
        "src/patchouli/cache.rs",
        "src/patchouli/resources.rs",
        "src/patchouli/corpus.rs",
        "src/alice/fitness.rs",
        "src/alice/continuity.rs",
        "src/alice/compact.rs",
        "src/alice/nkd.rs",
        "src/alice/search.rs",
        "src/yukari/genome.rs",
        "src/yukari/plan.rs",
        "src/reimu/renderer.rs",
        "crates/uuz-saa/src/sanae/bar_structure.rs",
        "crates/uuz-saa/src/sakuya/beats.rs",
        "Cargo.lock",
    ];
    let source_sha256: BTreeMap<String, String> = source_paths
        .iter()
        .map(|relative| Ok(((*relative).to_string(), sha256_file(&cwd.join(relative))?)))
        .collect::<Result<_>>()?;
    let source_file_sha256: BTreeMap<String, serde_json::Value> = pairs
        .iter()
        .map(|pair| {
            (
                pair.pair_id.clone(),
                serde_json::json!({
                    "track_a_sha256": pair.source_a_hash,
                    "track_b_sha256": pair.source_b_hash,
                }),
            )
        })
        .collect();
    let manifest_sha256 = manifest_path.map(sha256_file).transpose()?;
    let model_size_bytes = std::fs::metadata(nkd_model_path)?.len();
    let nkd_model: serde_json::Value = serde_json::from_slice(&std::fs::read(nkd_model_path)?)?;
    Ok(serde_json::json!({
        "git_head": git_head,
        "git_worktree_dirty": git_dirty,
        "manifest_path": manifest_path.map(|path| path.display().to_string()),
        "manifest_sha256": manifest_sha256,
        "source_file_sha256": source_file_sha256,
        "nkd_model_path": nkd_model_path.display().to_string(),
        "nkd_model_sha256": sha256_file(nkd_model_path)?,
        "nkd_model_size_bytes": model_size_bytes,
        "nkd_objective_weights": nkd_model.get("objective_weights"),
        "fitness": fitness,
        "split": split,
        "budget_b": budget_b,
        "per_method_thread_cpu_budget_ms": compute_budget_ms,
        "seeds": seeds,
        "cache_mode": cache_mode.as_str(),
        "source_sha256": source_sha256,
        "binary_sha256": sha256_file(&std::env::current_exe()?)?,
        "os": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        "available_parallelism": std::thread::available_parallelism().map(usize::from).ok(),
        "pair_count": pairs.len(),
        "pair_preparation_wall_ms": pair_preparation_wall_ms,
        "pair_preparation_process_cpu_ms": pair_preparation_cpu_ms,
        "benchmark_wall_ms": benchmark_wall_ms,
        "benchmark_process_cpu_ms": benchmark_cpu_ms,
        "process_peak_working_set_bytes": uuz::patchouli::resources::process_peak_working_set_bytes(),
    }))
}

#[derive(Default)]
struct ExcludedSourceIdentities {
    artists: BTreeSet<String>,
    tracks: BTreeSet<String>,
    file_hashes: BTreeSet<String>,
}

fn add_manifest_source_identities(
    excluded: &mut ExcludedSourceIdentities,
    manifest: &CorpusManifest,
) {
    for pair in &manifest.pairs {
        for artist in pair.artist_family.split("__to__") {
            let identity = normalize_artist_identity(artist);
            if !identity.is_empty() {
                excluded.artists.insert(identity);
            }
        }
        for track in [pair.track_a_id.as_deref(), pair.track_b_id.as_deref()]
            .into_iter()
            .flatten()
        {
            let identity = normalize_track_identity(track);
            if !identity.is_empty() {
                excluded.tracks.insert(identity);
            }
        }
        for path in [&pair.track_a_path, &pair.track_b_path] {
            if let Some(stem) = path.file_stem().and_then(|value| value.to_str()) {
                let identity = normalize_track_identity(stem);
                if !identity.is_empty() {
                    excluded.tracks.insert(identity);
                }
            }
        }
        for digest in [
            pair.track_a_sha256.as_deref(),
            pair.track_b_sha256.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            excluded.file_hashes.insert(digest.to_ascii_lowercase());
        }
    }
}

fn source_identities_from_manifests(paths: &[PathBuf]) -> Result<ExcludedSourceIdentities> {
    let mut excluded = ExcludedSourceIdentities::default();
    for path in paths {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read exclusion manifest {}", path.display()))?;
        let manifest: CorpusManifest = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse exclusion manifest {}", path.display()))?;
        add_manifest_source_identities(&mut excluded, &manifest);
    }
    Ok(excluded)
}

fn build_stratified_manifest(
    dirs: &[PathBuf],
    target_pairs: usize,
    exclude_manifests: &[PathBuf],
    out_dir: &PathBuf,
) -> Result<()> {
    ensure!(target_pairs > 0, "--pairs must be greater than zero");
    ensure!(
        !dirs.is_empty(),
        "build-manifest requires at least one --dir"
    );
    let excluded = source_identities_from_manifests(exclude_manifests)?;
    let mut by_stem: BTreeMap<String, PathBuf> = BTreeMap::new();
    for dir in dirs {
        ensure!(
            dir.is_dir(),
            "audio directory does not exist: {}",
            dir.display()
        );
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if !path.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(ext.as_str(), "flac" | "mp3" | "wav" | "ogg" | "m4a") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let artist = normalize_artist_identity(stem.split(" - ").next().unwrap_or(&stem));
            let track = normalize_track_identity(&stem);
            if excluded.artists.contains(&artist) || excluded.tracks.contains(&track) {
                continue;
            }
            // Prefer lossless FLAC over MP3 when both exist for the same track.
            match by_stem.get(&stem) {
                Some(prev)
                    if prev
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("flac")) => {}
                _ => {
                    by_stem.insert(stem, path);
                }
            }
        }
    }

    let paths: Vec<PathBuf> = by_stem.into_values().collect();
    println!(
        "Scanning and analyzing {} unique audio tracks across {} directories ({} exclusion manifests)...",
        paths.len(),
        dirs.len(),
        exclude_manifests.len()
    );

    #[derive(Clone)]
    struct TrackMeta {
        path: PathBuf,
        stem: String,
        artist: String,
        source_sha256: String,
        duration: f32,
        tail_bpm: Option<(f64, f32)>,
        head_bpm: Option<(f64, f32)>,
        vocal_ratio: f32,
        outro_type: String,
    }

    let t0 = std::time::Instant::now();
    // Analyze in bounded batches of 6 threads to keep peak RAM modest on large hi-res FLACs.
    let mut metas: Vec<TrackMeta> = Vec::new();
    for chunk in paths.chunks(6) {
        let batch: Vec<Option<TrackMeta>> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|path| {
                    scope.spawn(move || -> Option<TrackMeta> {
                        let dec = decode_audio_file(path).ok()?;
                        let mono = to_mono(&dec.samples, dec.channels);
                        let dur = mono.len() as f32 / dec.sample_rate as f32;
                        if dur < 45.0 {
                            return None;
                        }
                        let an = analyze_pcm_interleaved(
                            &dec.samples,
                            dec.sample_rate,
                            dec.channels,
                            dur,
                            true,
                        );
                        let stem = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("unknown")
                            .to_string();
                        let source_sha256 = dec.sha256_hex.clone();
                        let artist =
                            normalize_artist_identity(stem.split(" - ").next().unwrap_or(&stem));
                        let tail_bpm = an
                            .bpm
                            .as_ref()
                            .and_then(|b| b.tail.as_ref())
                            .filter(|r| r.period > 0.0)
                            .map(|r| (60.0 / f64::from(r.period), r.stability));
                        let head_bpm = an
                            .bpm
                            .as_ref()
                            .and_then(|b| b.head.as_ref())
                            .filter(|r| r.period > 0.0)
                            .map(|r| (60.0 / f64::from(r.period), r.stability));
                        let vocal_ratio = an.vocal_activity.as_ref().map_or(0.0, |v| {
                            if v.risk.is_empty() {
                                0.0
                            } else {
                                v.risk.iter().filter(|&&r| r >= 0.55).count() as f32
                                    / v.risk.len() as f32
                            }
                        });
                        let outro_type = an
                            .outro
                            .as_ref()
                            .map_or_else(|| "none".to_string(), |o| o.outro_type.clone());
                        Some(TrackMeta {
                            path: path.clone(),
                            stem,
                            artist,
                            source_sha256,
                            duration: dur,
                            tail_bpm,
                            head_bpm,
                            vocal_ratio,
                            outro_type,
                        })
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        });
        metas.extend(batch.into_iter().flatten());
    }
    let mut seen_track_ids = BTreeSet::new();
    let mut seen_file_hashes = BTreeSet::new();
    metas.retain(|meta| {
        !excluded
            .file_hashes
            .contains(&meta.source_sha256.to_ascii_lowercase())
            && seen_track_ids.insert(normalize_track_identity(&meta.stem))
            && seen_file_hashes.insert(meta.source_sha256.to_ascii_lowercase())
    });
    println!(
        "Analyzed {} valid tracks (>=45s) in {:.1} s",
        metas.len(),
        t0.elapsed().as_secs_f64()
    );

    // Build stratified, artist-disjoint, distinct-track pairs across 5 real-world strata.
    let mut used_tracks: HashSet<usize> = HashSet::new();
    let mut used_artists: HashSet<String> = HashSet::new();
    let mut split_by_artist: BTreeMap<String, &'static str> = BTreeMap::new();
    let mut split_counts = [0usize; 2];
    let mut selected: Vec<PairManifestEntry> = Vec::new();

    let mut pick_stratum =
        |stratum: &str, quota: usize, pred: &dyn Fn(&TrackMeta, &TrackMeta) -> Option<f64>| {
            let mut cands: Vec<(f64, usize, usize)> = Vec::new();
            for i in 0..metas.len() {
                if used_tracks.contains(&i) {
                    continue;
                }
                for j in 0..metas.len() {
                    if i == j || used_tracks.contains(&j) || metas[i].artist == metas[j].artist {
                        continue;
                    }
                    if let Some(score) = pred(&metas[i], &metas[j]) {
                        cands.push((score, i, j));
                    }
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            let mut added = 0usize;
            for (_, i, j) in cands {
                if added >= quota || selected.len() >= target_pairs {
                    break;
                }
                if used_tracks.contains(&i) || used_tracks.contains(&j) {
                    continue;
                }
                let artist_a = &metas[i].artist;
                let artist_b = &metas[j].artist;
                let Some(split) =
                    split_for_artist_pair(artist_a, artist_b, &split_by_artist, split_counts)
                else {
                    continue;
                };
                // Prefer fresh artists when possible.
                if used_artists.contains(artist_a) && used_artists.contains(artist_b) {
                    continue;
                }
                used_tracks.insert(i);
                used_tracks.insert(j);
                used_artists.insert(artist_a.clone());
                used_artists.insert(artist_b.clone());
                split_by_artist.insert(artist_a.clone(), split);
                split_by_artist.insert(artist_b.clone(), split);
                split_counts[usize::from(split == "holdout")] += 1;
                added += 1;
                let pid = format!("real_{:02}_{}", selected.len() + 1, stratum);
                println!(
                    "  {pid:<32} | {} ({:.0}s, {:?}, voc={:.0}%, outro={}) -> {} ({:.0}s, {:?}, voc={:.0}%)",
                    metas[i].stem,
                    metas[i].duration,
                    metas[i]
                        .tail_bpm
                        .map(|(b, s)| (b.round() as i32, (s * 100.0).round() as i32)),
                    metas[i].vocal_ratio * 100.0,
                    metas[i].outro_type,
                    metas[j].stem,
                    metas[j].duration,
                    metas[j]
                        .head_bpm
                        .map(|(b, s)| (b.round() as i32, (s * 100.0).round() as i32)),
                    metas[j].vocal_ratio * 100.0,
                );
                selected.push(PairManifestEntry {
                    pair_id: pid,
                    stratum: stratum.to_string(),
                    artist_family: format!("{}__to__{}", metas[i].artist, metas[j].artist),
                    split: split.to_string(),
                    track_a_path: metas[i].path.clone(),
                    track_b_path: metas[j].path.clone(),
                    track_a_id: Some(normalize_track_identity(&metas[i].stem)),
                    track_b_id: Some(normalize_track_identity(&metas[j].stem)),
                    track_a_sha256: Some(metas[i].source_sha256.clone()),
                    track_b_sha256: Some(metas[j].source_sha256.clone()),
                });
            }
        };

    // 1. Close-tempo BeatMix (|fold - 1| <= 0.03, both steady >= MIX_STABILITY)
    pick_stratum("beatmix_close", 4, &|a, b| {
        let ((ba, sa), (bb, sb)) = (a.tail_bpm?, b.head_bpm?);
        if sa < MIX_STABILITY || sb < MIX_STABILITY {
            return None;
        }
        let dev = (fold_ratio(bb / ba) - 1.0).abs();
        (dev <= 0.03).then_some(dev)
    });
    // 2. Wide-glide BeatMix (0.03 < |fold - 1| <= 0.075, both steady >= MIX_STABILITY)
    pick_stratum("beatmix_wide", 3, &|a, b| {
        let ((ba, sa), (bb, sb)) = (a.tail_bpm?, b.head_bpm?);
        if sa < MIX_STABILITY || sb < MIX_STABILITY {
            return None;
        }
        let dev = (fold_ratio(bb / ba) - 1.0).abs();
        (dev > 0.03 && dev <= 0.075).then_some((dev - 0.055).abs())
    });
    // 3. Vocal-rich Pop transitions (real music vocal_ratio >= 0.04 on both sides)
    pick_stratum("vocal_pop", 3, &|a, b| {
        if a.vocal_ratio < 0.04 || b.vocal_ratio < 0.04 {
            return None;
        }
        Some(-(a.vocal_ratio + b.vocal_ratio) as f64)
    });
    // 4. Tempo-gap Blend (both >= PLACE_STABILITY, |fold - 1| > 0.12)
    pick_stratum("tempo_gap", 3, &|a, b| {
        let ((ba, sa), (bb, sb)) = (a.tail_bpm?, b.head_bpm?);
        if sa < PLACE_STABILITY || sb < PLACE_STABILITY {
            return None;
        }
        let dev = (fold_ratio(bb / ba) - 1.0).abs();
        (dev > 0.12).then_some(-dev)
    });
    // 5. Fallback / unsteady / gridless / acoustic / fade-out
    pick_stratum("fallback_or_fade", 3, &|a, b| {
        let unsteady = a.tail_bpm.is_none_or(|(_, s)| s < MIX_STABILITY)
            || b.head_bpm.is_none_or(|(_, s)| s < MIX_STABILITY);
        let fade =
            a.outro_type == "fadeOut" || a.outro_type == "reverbTail" || a.outro_type == "hard";
        (unsteady || fade).then_some(if unsteady { 0.0 } else { 1.0 })
    });

    std::fs::create_dir_all(out_dir)?;
    let manifest_path = out_dir.join("manifest.json");
    let manifest = CorpusManifest {
        version: "real_stratified_v2".to_string(),
        pairs: selected,
    };
    validate_manifest_partition(&manifest)?;
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
    println!(
        "\nWrote {} stratified real-music pairs (tuning={}, holdout={}) to {}",
        manifest.pairs.len(),
        split_counts[0],
        split_counts[1],
        manifest_path.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = parse_args()?;
    if cli.command == "help" {
        print_usage();
        return Ok(());
    }
    validate_command(&cli.command)?;
    ensure!(
        matches!(cli.split.as_str(), "all" | "tuning" | "holdout"),
        "unknown --split {} (expected all, tuning, or holdout)",
        cli.split
    );
    ensure!(
        cli.command != "dump-nkd-dataset" || cli.manifest.is_some(),
        "dump-nkd-dataset requires --manifest with an explicit, validated tuning/holdout split; the synthetic pilot corpus has no research split"
    );
    ensure!(
        cli.manifest.is_some() || cli.split == "all",
        "--split requires a real --manifest"
    );
    if let Some(cap) = cli.compute_budget_ms {
        ensure!(
            cap.is_finite() && cap > 0.0,
            "--compute-ms must be finite and positive"
        );
        ensure!(
            matches!(cli.command.as_str(), "paper-bench" | "compact-ga-ablation"),
            "--compute-ms is supported only by paper-bench and compact-ga-ablation"
        );
        if cli.command == "paper-bench" {
            ensure!(
                uuz::patchouli::resources::current_thread_cpu_time_seconds().is_some(),
                "--compute-ms requires a supported per-thread CPU clock on this platform"
            );
        }
    }
    if cli.command == "build-manifest" {
        return build_stratified_manifest(
            &cli.scan_dirs,
            cli.num_pairs,
            &cli.exclude_manifests,
            &cli.out_dir,
        );
    }
    if cli.command == "analyze-track" {
        let audio_path = cli
            .audio_file
            .ok_or_else(|| anyhow::anyhow!("analyze-track requires --audio <audio_file>"))?;
        let dec = decode_audio_file(&audio_path)?;
        let frames = dec.samples.len() / dec.channels.max(1);
        let dur = frames as f32 / dec.sample_rate as f32;
        let analysis =
            analyze_pcm_interleaved(&dec.samples, dec.sample_rate, dec.channels, dur, true);
        let json = serde_json::to_string(&analysis)?;
        if cli.out_dir != Path::new("artifacts/pilot_run") {
            if let Some(parent) = cli.out_dir.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&cli.out_dir, json)?;
        } else {
            println!("{json}");
        }
        return Ok(());
    }
    let tuning_manifest_info = if cli.command == "compact-ga-ablation" {
        ensure!(
            cli.fitness.as_deref().is_none_or(|fitness| fitness == "v7"),
            "compact-ga-ablation requires the frozen v7 objective"
        );
        ensure!(
            cli.num_seeds >= 10,
            "compact-ga-ablation requires at least 10 seeds"
        );
        ensure!(
            cli.compute_budget_ms
                .is_none_or(|cap| cap.is_finite() && cap > 0.0),
            "--compute-ms must be finite and positive"
        );
        let manifest_path = cli
            .manifest
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("compact-ga-ablation requires --manifest"))?;
        Some(validate_tuning_manifest(manifest_path)?)
    } else {
        None
    };
    let format = OutputFormat::default();
    let config = AutoMixConfig::default();
    let weights = ProxyWeights::default();
    let ga_params = GaParams {
        population: cli.ga_pop,
        ..GaParams::default()
    };

    println!("=== UUZ AutoMix Framework (marisa) ===");
    println!(
        "Command: {} | Budget B={} | Seeds={} | Pop={} | Out={}",
        cli.command,
        cli.budget_b,
        cli.num_seeds,
        ga_params.population,
        cli.out_dir.display()
    );

    let load_cpu_start = uuz::patchouli::resources::process_cpu_time_seconds();
    let t_load = std::time::Instant::now();
    let pairs = match &cli.manifest {
        Some(path) => {
            println!(
                "Loading real audio corpus from manifest: {}",
                path.display()
            );
            load_manifest_pairs(path, format, &cli.split)?
        }
        None => {
            println!(
                "Synthesizing & analyzing 12-pair stratified pilot corpus (48 kHz stereo ref)..."
            );
            build_pilot_corpus(format)?
        }
    };
    let common_pair_preparation_wall_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let common_pair_preparation_cpu_ms = load_cpu_start
        .zip(uuz::patchouli::resources::process_cpu_time_seconds())
        .map(|(start, end)| (end - start) * 1000.0);
    let all_pair_ids: Vec<String> = pairs.iter().map(|pair| pair.pair_id.clone()).collect();
    let split_by_pair = if let Some(path) = cli.manifest.as_deref() {
        let manifest: CorpusManifest = serde_json::from_slice(&std::fs::read(path)?)?;
        validated_nkd_dataset_splits(Some(&manifest), &all_pair_ids, &cli.split)?
    } else {
        all_pair_ids
            .iter()
            .map(|pair_id| (pair_id.clone(), "synthetic_pilot".to_string()))
            .collect()
    };
    println!(
        "Prepared {} pairs (shared analysis + format conversion) in {:.2} s\n",
        pairs.len(),
        common_pair_preparation_wall_ms / 1000.0
    );

    if cli.command == "compact-ga-ablation" {
        let (manifest_sha256, artist_group_ids) = tuning_manifest_info
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing validated tuning manifest metadata"))?;
        let nkd_student = NkdStudentModel::for_run(cli.nkd_model.as_deref(), true)?;
        let nkd_model_path = cli
            .nkd_model
            .as_deref()
            .unwrap_or_else(|| Path::new(uuz::alice::nkd::V7_MODEL_PATH));
        let seeds: Vec<u64> = (0..cli.num_seeds)
            .map(|i| 2026_1214_u64 + i as u64 * 7919)
            .collect();
        let report = run_compact_ga_ablation(
            &pairs,
            &config,
            cli.budget_b,
            &seeds,
            CompactFitnessMode::UuzV7,
            &nkd_student,
            manifest_sha256,
            artist_group_ids,
            cli.compute_budget_ms,
            common_pair_preparation_wall_ms,
            &cli.out_dir,
            cli.reference_report.as_deref(),
        )?;
        let metadata = compact_ga_run_metadata(manifest_sha256, nkd_model_path)?;
        std::fs::write(
            cli.out_dir.join("run_metadata.json"),
            serde_json::to_string_pretty(&metadata)?,
        )?;
        println!(
            "CompactGA tuning ablation complete. Pairs={}, seeds={}, B={}, C={:.3} ms. Full results are in {}/compact_ga_ablation.json",
            report.tuning_pair_n,
            report.seeds.len(),
            report.budget_b,
            report.compute_cap_ms,
            cli.out_dir.display()
        );
        println!(
            "Numeric J7={:.4}, structure-aware J7={:.4}, paired delta={:.4}, regret={:.4} vs {:.4}, wins/ties/losses={}/{}/{}",
            report.summary.mean_numeric_j7,
            report.summary.mean_structured_j7,
            report.summary.mean_paired_delta_j7,
            report.summary.mean_numeric_regret,
            report.summary.mean_structured_regret,
            report.summary.structured_wins,
            report.summary.ties,
            report.summary.numeric_wins
        );
        if report.reference_reused {
            println!(
                "Reused the verified finite reference, avoiding {} renderer attempts and {:.1} min. Source report SHA-256={}",
                report.reference_render_attempts_avoided,
                report.reference_wall_ms_avoided / 60_000.0,
                report
                    .reference_source_report_sha256
                    .as_deref()
                    .unwrap_or("missing")
            );
        } else {
            println!(
                "Full-reference renders={}, cache hits={}, reference wall={:.1} min",
                report.reference_total_render_attempts,
                report.reference_total_cache_hits,
                report.reference_total_wall_ms / 60_000.0
            );
        }
        println!(
            "Process peak working set={}",
            report
                .process_peak_working_set_bytes
                .map(|bytes| format!("{:.2} GiB", bytes as f64 / 1024_f64.powi(3)))
                .unwrap_or_else(|| "unavailable".to_string())
        );
        return Ok(());
    }

    if cli.command == "dump-nkd-dataset" {
        let v7 = match cli.fitness.as_deref() {
            Some("v7") => true,
            Some("v6" | "uuz") | None => false,
            Some(other) => bail!("unknown teacher {other} (expected v6 or v7)"),
        };
        let objective_weights = if v7 {
            if let Some(model_path) = cli.nkd_model.as_deref() {
                NkdStudentModel::for_run(Some(model_path), true)?.objective_weights
            } else {
                uuz::alice::V7_BASE_WEIGHTS
            }
        } else {
            uuz::alice::V7_BASE_WEIGHTS
        };
        let samples_per_pair = cli.budget_b.max(16);
        let w6 = ProxyWeightsV6::default();
        let policy = ContextPolicy {
            keep_pcm: false,
            render_isolated_decks: true,
            ..ContextPolicy::default()
        };
        println!(
            "Collecting NKD Teacher-Student dataset ({} pairs x ~{} candidates via J_uuz)...",
            pairs.len(),
            samples_per_pair
        );
        let t_d = std::time::Instant::now();
        let config_ref = &config;
        let all_rows: Vec<NkdDatasetRow> = std::thread::scope(|scope| {
            let handles: Vec<_> = pairs
                .iter()
                .enumerate()
                .map(|(pidx, pair)| {
                    let split = split_by_pair
                        .get(&pair.pair_id)
                        .expect("validated manifest covers every loaded pair")
                        .clone();
                    scope.spawn(move || {
                        let ctx = PairPlanningContext::build(
                            config_ref,
                            &pair.analysis_a,
                            &pair.analysis_b,
                        );
                        let (compact, _) = build_compact_space(&ctx);
                        let mut rng = DeterministicRng::new(
                            2026_1214 ^ (pidx as u64).wrapping_mul(6364136223846793005),
                        );
                        // Stratified across recipes so Teacher labels cover BeatMix/Plateau/Blend/Handoff/RingOut.
                        let mut by_recipe: BTreeMap<RecipeKind, Vec<_>> = BTreeMap::new();
                        for c in compact.values() {
                            by_recipe.entry(c.genome.recipe()).or_default().push(c);
                        }
                        let mut picked = Vec::with_capacity(samples_per_pair);
                        let mut seen = HashSet::new();
                        let per_recipe = samples_per_pair / by_recipe.len().max(1);
                        for group in by_recipe.values_mut() {
                            rng.shuffle(group);
                            for c in group.iter().take(per_recipe) {
                                if seen.insert(c.canonical_key.clone()) {
                                    picked.push(*c);
                                }
                            }
                        }
                        if picked.len() < samples_per_pair {
                            let mut rest: Vec<_> = compact
                                .values()
                                .filter(|c| !seen.contains(&c.canonical_key))
                                .collect();
                            rng.shuffle(&mut rest);
                            for c in rest.into_iter().take(samples_per_pair - picked.len()) {
                                picked.push(c);
                            }
                        }
                        let mut rows = Vec::with_capacity(picked.len());
                        for c in picked {
                            let mut feats = extract_virtual_features(
                                &c.plan,
                                &c.pair_score,
                                &pair.analysis_a,
                                &pair.analysis_b,
                                ctx.effective_end,
                            )
                            .to_vec();
                            let rendered = render_candidate(pair, &c.plan, format, policy);
                            let bd = evaluate_uuz_fitness_v6(
                                &rendered.plan_snapshot,
                                &c.pair_score,
                                &rendered.metrics,
                                &rendered.status,
                                &w6,
                            );
                            let teacher_j_uuz = if v7 {
                                let costs = continuity_features(
                                    &rendered.plan_snapshot,
                                    &pair.analysis_a,
                                    &pair.analysis_b,
                                );
                                feats.extend_from_slice(&costs);
                                continuity_objective(&bd, costs, objective_weights)
                            } else {
                                bd.j_proxy
                            };
                            rows.push(NkdDatasetRow {
                                analysis_version: ANALYSIS_VERSION.to_owned(),
                                fitness_version: if v7 {
                                    FITNESS_V7_VERSION.to_owned()
                                } else {
                                    bd.version
                                },
                                objective_weights: v7.then_some(objective_weights),
                                pair_id: pair.pair_id.clone(),
                                stratum: pair.stratum.clone(),
                                split: split.clone(),
                                canonical_key: c.canonical_key.0.clone(),
                                features: feats,
                                teacher_j_uuz,
                                safety_passed: bd.safety_passed,
                            });
                        }
                        rows
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        std::fs::create_dir_all(&cli.out_dir)?;
        let out_path = cli.out_dir.join("nkd_dataset.jsonl");
        let mut lines = String::new();
        for row in &all_rows {
            lines.push_str(&serde_json::to_string(row)?);
            lines.push('\n');
        }
        std::fs::write(&out_path, lines)?;
        println!(
            "Wrote {} NKD teacher-student rows to {} in {:.2} s",
            all_rows.len(),
            out_path.display(),
            t_d.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if cli.command == "compare-simple" || cli.command == "paper-bench" {
        let cache_mode = match cli.cache_mode.as_str() {
            "cold" => ComparisonCacheMode::Cold,
            "warm-replay" => ComparisonCacheMode::WarmReplay,
            other => bail!("unknown --cache-mode {other} (expected cold or warm-replay)"),
        };
        let mode = match cli.fitness.as_deref() {
            Some("v2") => CompactFitnessMode::ProxyV2,
            Some("v3") => CompactFitnessMode::DspV3,
            Some("v4") => CompactFitnessMode::DspV4,
            Some("v5") => CompactFitnessMode::DspV5,
            Some("v6") | Some("uuz") => CompactFitnessMode::UuzV6,
            Some("v7") => CompactFitnessMode::UuzV7,
            Some(other) => bail!("unknown --fitness mode: {other} (expected v2|v3|v4|v5|v6|v7)"),
            None => {
                if cli.command == "paper-bench" {
                    CompactFitnessMode::UuzV6
                } else {
                    CompactFitnessMode::ProxyV2
                }
            }
        };
        let nkd_student =
            NkdStudentModel::for_run(cli.nkd_model.as_deref(), mode == CompactFitnessMode::UuzV7)?;
        println!(
            "NKD Student Runtime: {} (trees={}, train_split={}, blend_tree={:.2})",
            nkd_student.version,
            nkd_student.trees.len(),
            nkd_student.train_split,
            nkd_student.blend_tree_weight
        );
        let seeds: Vec<u64> = (0..cli.num_seeds)
            .map(|i| 2026_1214_u64 + i as u64 * 7919)
            .collect();
        let t_s = std::time::Instant::now();
        let benchmark_cpu_start = uuz::patchouli::resources::process_cpu_time_seconds();
        let rep = run_simple_comparison(
            &pairs,
            &config,
            cli.budget_b,
            &seeds,
            mode,
            &nkd_student,
            cache_mode,
            cli.compute_budget_ms,
            &split_by_pair,
            cli.min_window_secs,
            &cli.out_dir,
        )?;
        let nkd_model_path = cli.nkd_model.as_deref().unwrap_or_else(|| {
            if mode == CompactFitnessMode::UuzV7 {
                Path::new(uuz::alice::nkd::V7_MODEL_PATH)
            } else {
                Path::new("models/uuz_nkd_student.json")
            }
        });
        let benchmark_wall_ms = t_s.elapsed().as_secs_f64() * 1000.0;
        let benchmark_cpu_ms = benchmark_cpu_start
            .zip(uuz::patchouli::resources::process_cpu_time_seconds())
            .map(|(start, end)| (end - start) * 1000.0);
        let metadata = simple_benchmark_run_metadata(
            cli.manifest.as_deref(),
            &pairs,
            nkd_model_path,
            match mode {
                CompactFitnessMode::UuzV6 => "uuz_v6",
                CompactFitnessMode::UuzV7 => "uuz_v7",
                CompactFitnessMode::ProxyV2 => "proxy_v2",
                CompactFitnessMode::DspV3 => "dsp_v3",
                CompactFitnessMode::DspV4 => "dsp_v4",
                CompactFitnessMode::DspV5 => "dsp_v5",
            },
            &cli.split,
            cache_mode,
            cli.budget_b,
            cli.compute_budget_ms,
            &seeds,
            common_pair_preparation_wall_ms,
            common_pair_preparation_cpu_ms,
            benchmark_wall_ms,
            benchmark_cpu_ms,
        )?;
        std::fs::write(
            cli.out_dir.join("run_metadata.json"),
            serde_json::to_string_pretty(&metadata)?,
        )?;
        println!(
            "--- {} Benchmark ({:?}, cache={}, Mean Compact Space N={:.0}, Budget B={}, Seeds={}) ---",
            cli.command,
            mode,
            cache_mode.as_str(),
            rep.mean_compact_space_n,
            cli.budget_b,
            seeds.len()
        );
        println!(
            "{:<18} {:>5} {:>8} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7} {:>6}",
            "Method",
            "Runs",
            "J_fit",
            "Std",
            "PairSc",
            "PlanMs",
            "WallMs",
            "BeatMs",
            "LowCl",
            "Sync%"
        );
        for s in &rep.method_summaries {
            println!(
                "{:<18} {:>5} {:>8.4} {:>7.4} {:>8.4} {:>8.2} {:>8.1} {:>7.2} {:>7.2} {:>5.0}%",
                format!("{:?}", s.method),
                s.runs,
                s.mean_j_proxy_v2,
                s.std_j_proxy_v2,
                s.mean_pair_score,
                s.mean_planning_ms,
                s.mean_wall_ms,
                s.mean_beat_phase_ms,
                s.mean_low_clash_secs,
                s.beat_synced_rate * 100.0,
            );
        }
        println!(
            "\nCompleted in {:.2} s | Exported {} blinded WAV clips to {}/ml_blind_clips/",
            t_s.elapsed().as_secs_f64(),
            rep.blind_clips.len(),
            cli.out_dir.display()
        );
        return Ok(());
    }

    let (stage0, feasible_maps) =
        run_stage0_and_stage1(&pairs, &config, &weights, cli.budget_b, Some(&cli.out_dir))?;

    println!("--- Stage 0 & Stage 1: Baseline Snapshot, Space Census & Coverage Gate ---");
    println!(
        "{:<30} {:>6} {:>8} {:>8} {:>7} {:>7} {:>8} {:>7} {:>7}",
        "Pair", "Cues", "Raw", "Valid", "Unique", "Dedup%", "1R(ms)", "Est(s)", "CovP/T"
    );
    for r in &stage0.pairs {
        println!(
            "{:<30} {:>2}x{:<3} {:>8} {:>8} {:>7} {:>6.1}% {:>8.1} {:>7.1} {:>3}/{:<3}",
            r.pair_id,
            r.census.outgoing_cues,
            r.census.incoming_cues,
            r.census.raw_combinations,
            r.census.valid_genomes,
            r.census.unique_canonical_phenotypes,
            r.census.dedup_ratio * 100.0,
            r.single_render_ms,
            r.estimated_exhaustive_render_secs,
            if r.census.covers_current_planner {
                "Y"
            } else {
                "N"
            },
            if r.census.covers_time_crossfade {
                "Y"
            } else {
                "N"
            },
        );
    }
    println!(
        "\nStage 0 Gate: N <= B({}) on {}/{} pairs | N > B on {}/{} pairs",
        cli.budget_b,
        stage0.pairs_enumerable_within_budget,
        stage0.pairs.len(),
        stage0.pairs_exceeding_budget,
        stage0.pairs.len()
    );
    println!(
        "Stage 1 Gate: Covers CurrentPlanner={} | Covers TimeCrossfade={}\n",
        stage0.all_cover_current_planner, stage0.all_cover_time_crossfade
    );

    if cli.command == "stage0" || cli.command == "stage1" {
        println!(
            "Saved Stage 0/1 JSON report to {}/stage0_stage1_report.json",
            cli.out_dir.display()
        );
        return Ok(());
    }

    let seeds: Vec<u64> = (0..cli.num_seeds)
        .map(|i| 2026_1214_u64 + i as u64 * 7919)
        .collect();
    println!(
        "--- Stage 2: Fair Multi-Method Benchmark ({} seeds, budget B={}) ---",
        seeds.len(),
        cli.budget_b
    );
    let t_bench = std::time::Instant::now();
    let stage2_cpu_start = uuz::patchouli::resources::process_cpu_time_seconds();
    let (stage2, _runs) = run_stage2_benchmark(
        &pairs,
        &feasible_maps,
        &config,
        &weights,
        &ga_params,
        cli.budget_b,
        &seeds,
        Some(&cli.out_dir),
        cli.export_blind,
    )?;
    let stage2_wall_ms = t_bench.elapsed().as_secs_f64() * 1000.0;
    let stage2_process_cpu_ms = stage2_cpu_start
        .zip(uuz::patchouli::resources::process_cpu_time_seconds())
        .map(|(start, end)| (end - start) * 1000.0);
    let stage2_source_paths = [
        "src/main.rs",
        "src/patchouli/report.rs",
        "src/patchouli/resources.rs",
        "src/alice/search.rs",
        "src/alice/compact.rs",
        "src/alice/fitness.rs",
        "src/alice/continuity.rs",
        "src/yukari/genome.rs",
        "src/yukari/plan.rs",
        "src/reimu/renderer.rs",
        "crates/uuz-saa/src/sanae/bar_structure.rs",
        "crates/uuz-saa/src/sakuya/beats.rs",
        "Cargo.lock",
    ];
    let stage2_source_sha256: BTreeMap<String, String> = stage2_source_paths
        .iter()
        .map(|relative| {
            Ok((
                (*relative).to_string(),
                sha256_file(&PathBuf::from(relative))?,
            ))
        })
        .collect::<Result<_>>()?;
    let stage2_source_file_sha256: BTreeMap<String, serde_json::Value> = pairs
        .iter()
        .map(|pair| {
            (
                pair.pair_id.clone(),
                serde_json::json!({
                    "track_a_sha256": pair.source_a_hash,
                    "track_b_sha256": pair.source_b_hash,
                }),
            )
        })
        .collect();
    let git_head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let git_worktree_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .is_some_and(|output| !output.stdout.is_empty());
    let stage2_metadata = serde_json::json!({
        "git_head": git_head,
        "git_worktree_dirty": git_worktree_dirty,
        "manifest_path": cli.manifest.as_ref().map(|path| path.display().to_string()),
        "manifest_sha256": cli.manifest.as_deref().map(sha256_file).transpose()?,
        "source_file_sha256": stage2_source_file_sha256,
        "source_sha256": stage2_source_sha256,
        "binary_sha256": sha256_file(&std::env::current_exe()?)?,
        "os": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        "available_parallelism": std::thread::available_parallelism().map(usize::from).ok(),
        "split": cli.split,
        "budget_b": cli.budget_b,
        "seeds": seeds,
        "pair_count": pairs.len(),
        "pair_preparation_wall_ms": common_pair_preparation_wall_ms,
        "pair_preparation_process_cpu_ms": common_pair_preparation_cpu_ms,
        "benchmark_wall_ms": stage2_wall_ms,
        "benchmark_process_cpu_ms": stage2_process_cpu_ms,
        "process_peak_working_set_bytes": uuz::patchouli::resources::process_peak_working_set_bytes(),
        "stage2_summary_sha256": sha256_file(&cli.out_dir.join("stage2_summary.json"))?,
        "stage2_runs_sha256": sha256_file(&cli.out_dir.join("stage2_runs.jsonl"))?,
        "blind_package_exported": cli.export_blind,
    });
    std::fs::write(
        cli.out_dir.join("stage2_run_metadata.json"),
        serde_json::to_string_pretty(&stage2_metadata)?,
    )?;
    println!(
        "Completed Stage 2 benchmark in {:.2} s (cache entries={}, hit_rate={:.1}%)\n",
        t_bench.elapsed().as_secs_f64(),
        stage2.total_cache_entries,
        stage2.overall_cache_hit_rate * 100.0
    );

    println!(
        "{:<18} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "Method", "Runs", "Mean J", "Std J", "Median J", "Best J", "AvgRend", "Wall(ms)"
    );
    for m in &stage2.overall_by_method {
        println!(
            "{:<18} {:>6} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>9.1} {:>9.1}",
            format!("{:?}", m.method),
            m.runs,
            m.mean_j_proxy,
            m.std_j_proxy,
            m.median_j_proxy,
            m.best_j_proxy,
            m.mean_unique_renders,
            m.mean_wall_ms,
        );
    }

    println!("\nPer-pair J_proxy comparison (lower is better):");
    println!(
        "{:<30} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Pair", "N", "Time", "Planner", "Rand", "HillC", "GA-Un", "GA-Sd"
    );
    for ps in &stage2.pair_summaries {
        let get = |m: uuz::alice::search::SearchMethod| -> String {
            ps.methods
                .iter()
                .find(|x| x.method == m)
                .map(|x| format!("{:.4}", x.mean_j_proxy))
                .unwrap_or_else(|| "-".to_string())
        };
        println!(
            "{:<30} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
            ps.pair_id,
            ps.feasible_unique_n,
            get(uuz::alice::search::SearchMethod::TimeCrossfade),
            get(uuz::alice::search::SearchMethod::CurrentPlanner),
            get(uuz::alice::search::SearchMethod::UniformRandom),
            get(uuz::alice::search::SearchMethod::LocalHillClimb),
            get(uuz::alice::search::SearchMethod::GaUnseeded),
            get(uuz::alice::search::SearchMethod::GaSeeded),
        );
    }

    println!(
        "\nArtifacts written to: {} (stage0_stage1_report.json, stage2_summary.json, stage2_runs.jsonl{})",
        cli.out_dir.display(),
        if cli.export_blind {
            ", blind_package/"
        } else {
            ""
        }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        ExcludedSourceIdentities, add_manifest_source_identities, connected_artist_group_ids,
        split_for_artist_pair, validate_command, validated_nkd_dataset_splits,
    };
    use std::collections::BTreeMap;
    use uuz::patchouli::corpus::{CorpusManifest, PairManifestEntry};

    fn pair(pair_id: &str, artist_family: &str) -> PairManifestEntry {
        PairManifestEntry {
            pair_id: pair_id.to_string(),
            stratum: "test".to_string(),
            artist_family: artist_family.to_string(),
            split: "tuning".to_string(),
            track_a_path: PathBuf::new(),
            track_b_path: PathBuf::new(),
            track_a_id: None,
            track_b_id: None,
            track_a_sha256: None,
            track_b_sha256: None,
        }
    }

    fn manifest(pairs: Vec<PairManifestEntry>) -> CorpusManifest {
        CorpusManifest {
            version: "test_v1".to_string(),
            pairs,
        }
    }

    #[test]
    fn artist_groups_are_transitive_stable_and_case_insensitive() {
        let pairs = vec![
            pair("ab", "Alice__to__Bob"),
            pair("bc", "bob__to__Carol"),
            pair("xy", "Xavier__to__Yuki"),
        ];
        let groups = connected_artist_group_ids(&pairs).unwrap();
        assert_eq!(groups["ab"], groups["bc"]);
        assert_ne!(groups["ab"], groups["xy"]);
        assert_eq!(groups, connected_artist_group_ids(&pairs).unwrap());
    }

    #[test]
    fn artist_group_rejects_malformed_families() {
        assert!(connected_artist_group_ids(&[pair("bad", "artist-without-delimiter")]).is_err());
    }

    #[test]
    fn manifest_split_assignment_keeps_connected_artists_in_one_split() {
        let mut split_by_artist = BTreeMap::new();
        let mut counts = [0usize; 2];

        let first = split_for_artist_pair("alice", "bob", &split_by_artist, counts).unwrap();
        assert_eq!(first, "tuning");
        split_by_artist.insert("alice".to_string(), first);
        split_by_artist.insert("bob".to_string(), first);
        counts[usize::from(first == "holdout")] += 1;

        let connected = split_for_artist_pair("bob", "carol", &split_by_artist, counts).unwrap();
        assert_eq!(connected, first);
        split_by_artist.insert("carol".to_string(), connected);
        counts[usize::from(connected == "holdout")] += 1;

        let disconnected =
            split_for_artist_pair("xavier", "yuki", &split_by_artist, counts).unwrap();
        assert_eq!(disconnected, "holdout");
        split_by_artist.insert("xavier".to_string(), disconnected);
        split_by_artist.insert("yuki".to_string(), disconnected);

        assert!(split_for_artist_pair("alice", "xavier", &split_by_artist, counts).is_none());
    }

    #[test]
    fn manifest_split_loading_requires_exact_or_matching_pair_coverage() {
        let loaded_pair_ids = vec!["tuning_1".to_string(), "holdout_1".to_string()];
        assert!(validated_nkd_dataset_splits(None, &loaded_pair_ids, "all").is_err());

        let tuning = pair("tuning_1", "Alice__to__Bob");
        let mut holdout = pair("holdout_1", "Carol__to__Dora");
        holdout.split = "holdout".to_string();
        let valid = manifest(vec![tuning.clone(), holdout.clone()]);
        let splits = validated_nkd_dataset_splits(Some(&valid), &loaded_pair_ids, "all").unwrap();
        assert_eq!(splits["tuning_1"], "tuning");
        assert_eq!(splits["holdout_1"], "holdout");

        assert!(
            validated_nkd_dataset_splits(Some(&valid), &["tuning_1".to_string()], "all").is_err()
        );
        assert!(
            validated_nkd_dataset_splits(Some(&valid), &["holdout_1".to_string()], "tuning")
                .is_err()
        );
        assert!(
            validated_nkd_dataset_splits(Some(&valid), &["tuning_1".to_string()], "tuning").is_ok()
        );

        let mut leaked = pair("holdout_2", "bob__to__Eve");
        leaked.split = "holdout".to_string();
        let artist_leak = manifest(vec![tuning, leaked]);
        assert!(
            validated_nkd_dataset_splits(
                Some(&artist_leak),
                &["tuning_1".to_string(), "holdout_2".to_string()],
                "all"
            )
            .is_err()
        );
    }

    #[test]
    fn unknown_commands_fail_before_benchmark_dispatch() {
        assert!(validate_command("paper-bench").is_ok());
        let error = validate_command("paper-bnech").unwrap_err().to_string();
        assert!(error.contains("unknown command"));
        assert!(error.contains("paper-bench"));
    }

    #[test]
    fn manifest_exclusion_collects_normalized_artist_track_and_file_identities() {
        let mut entry = pair("old", "Ａlice__to__Bob");
        entry.track_a_id = Some("Ａlice - Song 1".to_string());
        entry.track_a_sha256 = Some("A".repeat(64));
        let manifest = manifest(vec![entry]);
        let mut excluded = ExcludedSourceIdentities::default();
        add_manifest_source_identities(&mut excluded, &manifest);

        assert!(excluded.artists.contains("alice"));
        assert!(excluded.artists.contains("bob"));
        assert!(excluded.tracks.contains("alice - song 1"));
        assert!(excluded.file_hashes.contains(&"a".repeat(64)));
    }
}
