#!/usr/bin/env python3
"""
Independent Length-Invariant Blind ML Judge (Eval v2) for AutoMix Transitions.

Strictly obeys docs/EVALUATION_PROTOCOL.md Firewall Principle:
  - Inputs: ONLY blinded 48 kHz WAV files (+ common lead/fade timestamps).
  - Zero access to CrossfadePlan, method names, PairScore, or J_dsp during scoring.
  - Drops speech-only DNSMOS (saturated at ~1.10/5.0 on real mastered music).
  - Eliminates Detour ∝ T length bias by measuring context-relative per-frame neural
    excess step, excess jerk, and excess cosine shock (`seam - context`) in Google
    AudioSet YAMNet (16 MB ONNX) + waveform-only relative 400 ms momentary loudness
    smoothness & post-fade step.
"""

import argparse
import csv
import json
import math
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort


def load_wav_mono_48k(path: Path):
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"Expected 16-bit WAV, got {sw*8}-bit: {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def downsample_to_16k(mono: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return mono.astype(np.float32)
    if sr == 48000:
        taps = 15
        n = np.arange(taps) - (taps - 1) / 2.0
        cutoff = 1.0 / 3.2
        h = np.sinc(2.0 * cutoff * n) * np.hanning(taps)
        h = (h / h.sum()).astype(np.float32)
        filt = np.convolve(mono, h, mode="same")
        return filt[::3].astype(np.float32)
    new_len = int(round(len(mono) * 16000.0 / sr))
    x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def load_yamnet_class_indices(csv_path: Path):
    music_idx = []
    clutter_idx = []
    vocal_idx = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            name = row["display_name"].lower()
            if name in ("music", "musical instrument"):
                music_idx.append(idx)
            if any(
                k in name
                for k in (
                    "static",
                    "white noise",
                    "pink noise",
                    "distortion",
                    "hum",
                    "buzz",
                    "clipping",
                    "noise",
                )
            ):
                clutter_idx.append(idx)
            if name in ("singing", "vocal music", "choir", "speech"):
                vocal_idx.append(idx)
    return music_idx, clutter_idx, vocal_idx


def _embedding_segment_stats(e_unit: np.ndarray):
    if len(e_unit) < 2:
        return 0.0, 0.0, 0.0, np.array([], dtype=np.float32), 1.0
    diffs = np.diff(e_unit, axis=0)
    step_l2 = np.linalg.norm(diffs, axis=1)
    cos_sim = np.sum(e_unit[:-1] * e_unit[1:], axis=1)
    shocks = np.maximum(0.0, 1.0 - cos_sim)
    mean_step = float(np.mean(step_l2))
    peak_shock = float(np.max(shocks))
    if len(e_unit) >= 3:
        d2 = e_unit[2:] - 2.0 * e_unit[1:-1] + e_unit[:-2]
        jerk = float(np.sqrt(np.mean(np.sum(d2 * d2, axis=1))))
    else:
        jerk = mean_step
    chord = float(np.linalg.norm(e_unit[-1] - e_unit[0]))
    detour = float(np.sum(step_l2) / max(chord, 0.25))
    return mean_step, jerk, peak_shock, shocks, detour


def eval_yamnet_v2(
    sess,
    waveform_16k: np.ndarray,
    lead_s: float,
    fade_s: float,
    music_idx,
    clutter_idx,
    vocal_idx,
):
    probs, emb, _mel = sess.run(None, {"waveform": waveform_16k})
    # YAMNet frame hop is 0.48 s, window 0.96 s.
    hop = 0.48
    t_frames = np.arange(len(emb)) * hop + 0.48
    e_all_unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    seam_lo = max(0.0, lead_s - 0.5)
    seam_hi = lead_s + fade_s + 0.5
    pre_idxs = np.where(t_frames < seam_lo)[0]
    seam_idxs = np.where((t_frames >= seam_lo) & (t_frames <= seam_hi))[0]
    post_idxs = np.where(t_frames > seam_hi)[0]
    if len(seam_idxs) < 3:
        seam_idxs = np.arange(len(emb))

    seam_step, seam_jerk, seam_shock, _, seam_detour = _embedding_segment_stats(e_all_unit[seam_idxs])
    pre_step, pre_jerk, _, pre_shocks, _ = _embedding_segment_stats(e_all_unit[pre_idxs])
    post_step, post_jerk, _, post_shocks, _ = _embedding_segment_stats(e_all_unit[post_idxs])

    has_pre = len(pre_idxs) >= 3
    has_post = len(post_idxs) >= 3
    if has_pre and has_post:
        ctx_step = 0.5 * (pre_step + post_step)
        ctx_jerk = 0.5 * (pre_jerk + post_jerk)
    elif has_pre:
        ctx_step, ctx_jerk = pre_step, pre_jerk
    elif has_post:
        ctx_step, ctx_jerk = post_step, post_jerk
    else:
        ctx_step, ctx_jerk = 0.0, 0.0

    ctx_shocks = np.concatenate([pre_shocks, post_shocks]) if (len(pre_shocks) + len(post_shocks)) > 0 else np.array([0.0])
    ctx_shock_p95 = float(np.percentile(ctx_shocks, 95))

    def _purity(idxs):
        if len(idxs) == 0:
            return None
        p = probs[idxs]
        p_music = float(np.mean(np.max(p[:, music_idx], axis=1))) if music_idx else 0.5
        p_clutter = float(np.mean(np.sum(p[:, clutter_idx], axis=1))) if clutter_idx else 0.0
        return float(np.clip(p_music - p_clutter, 0.0, 1.0))

    seam_purity = _purity(seam_idxs)
    if seam_purity is None:
        seam_purity = 0.5
    ctx_purities = [v for v in (_purity(pre_idxs), _purity(post_idxs)) if v is not None]
    ctx_purity = float(np.mean(ctx_purities)) if ctx_purities else seam_purity
    purity_drop = float(max(0.0, ctx_purity - seam_purity))

    seam_vocal_prob = (
        float(np.mean(np.max(probs[seam_idxs][:, vocal_idx], axis=1)))
        if (len(seam_idxs) > 0 and vocal_idx)
        else 0.0
    )

    return {
        "yamnet_mean_step": seam_step,
        "yamnet_emb_jerk": seam_jerk,
        "yamnet_peak_shock": seam_shock,
        "yamnet_excess_step": float(max(0.0, seam_step - ctx_step)),
        "yamnet_excess_jerk": float(max(0.0, seam_jerk - ctx_jerk)),
        "yamnet_excess_shock": float(max(0.0, seam_shock - ctx_shock_p95)),
        "yamnet_detour_diag": seam_detour,
        "yamnet_music_purity": seam_purity,
        "yamnet_purity_drop": purity_drop,
        "yamnet_seam_vocal_prob": seam_vocal_prob,
    }


def eval_waveform_psychoacoustics_v2(mono_48k: np.ndarray, sr: int, lead_s: float, fade_s: float):
    # 400 ms momentary RMS windows with 100 ms hop across the ENTIRE clip to separate seam vs context.
    win = int(round(0.4 * sr))
    hop = int(round(0.1 * sr))
    if len(mono_48k) < win + 2 * hop:
        return {
            "momentary_max_jump_db": 0.0,
            "momentary_jerk_db": 0.0,
            "momentary_excess_jump_db": 0.0,
            "momentary_excess_jerk_db": 0.0,
            "wav_post_step_db": 0.0,
        }
    n_win = 1 + (len(mono_48k) - win) // hop
    levels = np.empty(n_win, dtype=np.float64)
    centers_s = np.empty(n_win, dtype=np.float64)
    for i in range(n_win):
        s = i * hop
        w = mono_48k[s : s + win]
        rms = math.sqrt(float(np.mean(w * w)) + 1e-12)
        levels[i] = 20.0 * math.log10(rms)
        centers_s[i] = (s + 0.5 * win) / sr

    seam_lo = max(0.0, lead_s - 0.8)
    seam_hi = lead_s + fade_s + 1.0
    pre = levels[centers_s < seam_lo]
    seam = levels[(centers_s >= seam_lo) & (centers_s <= seam_hi)]
    post = levels[centers_s > seam_hi]

    def _loud_stats(arr):
        if len(arr) < 3:
            return 0.0, 0.0, np.array([], dtype=np.float64)
        d1 = np.abs(np.diff(arr))
        d2 = np.abs(np.diff(arr, n=2))
        return float(np.max(d1)), float(np.mean(d2)), d1

    seam_jump, seam_jerk, _ = _loud_stats(seam)
    _, pre_jerk, pre_d1 = _loud_stats(pre)
    _, post_jerk, post_d1 = _loud_stats(post)
    if len(pre) >= 3 and len(post) >= 3:
        ctx_jerk = 0.5 * (pre_jerk + post_jerk)
    elif len(pre) >= 3:
        ctx_jerk = pre_jerk
    elif len(post) >= 3:
        ctx_jerk = post_jerk
    else:
        ctx_jerk = 0.0
    ctx_d1 = np.concatenate([pre_d1, post_d1]) if (len(pre_d1) + len(post_d1)) > 0 else np.array([0.0])
    ctx_jump_p95 = float(np.percentile(ctx_d1, 95))

    # Direct waveform post-completion loudness step around t = lead_s + fade_s.
    t_end = lead_s + fade_s
    before_end = levels[(centers_s >= t_end - 1.0) & (centers_s < t_end)]
    after_end = levels[(centers_s >= t_end) & (centers_s <= t_end + 1.0)]
    if len(before_end) > 0 and len(after_end) > 0:
        wav_post_step = float(abs(np.mean(after_end) - np.mean(before_end)))
    else:
        wav_post_step = 0.0

    return {
        "momentary_max_jump_db": seam_jump,
        "momentary_jerk_db": seam_jerk,
        "momentary_excess_jump_db": float(max(0.0, seam_jump - ctx_jump_p95)),
        "momentary_excess_jerk_db": float(max(0.0, seam_jerk - ctx_jerk)),
        "wav_post_step_db": wav_post_step,
    }


def composite_ml_score_v2(m: dict) -> float:
    """
    Eval v2 Length-Invariant Blind ML Perceptual Quality Score in [0, 100] (higher = better).
    Strictly computed from blinded WAV waveforms (YAMNet + 400 ms momentary loudness).
    Zero DNSMOS (speech-only), zero cumulative Detour (Detour ∝ T bias removed).
    """
    p_ex_step = min(1.0, m["yamnet_excess_step"] / 0.25)
    p_ex_jerk = min(1.0, m["yamnet_excess_jerk"] / 0.35)
    p_ex_shock = min(
        1.0,
        0.70 * min(1.0, m["yamnet_excess_shock"] / 0.22)
        + 0.30 * min(1.0, m["yamnet_peak_shock"] / 0.45),
    )
    p_purity = min(
        1.0,
        0.50 * (1.0 - m["yamnet_music_purity"])
        + 0.50 * min(1.0, m["yamnet_purity_drop"] / 0.25),
    )
    p_loud_jump = min(
        1.0,
        0.65 * min(1.0, m["momentary_excess_jump_db"] / 4.5)
        + 0.35 * min(1.0, m["momentary_max_jump_db"] / 7.5),
    )
    p_loud_jerk = min(1.0, m["momentary_excess_jerk_db"] / 1.2)
    p_post_step = min(1.0, m["wav_post_step_db"] / 4.5)

    penalty = (
        0.22 * p_ex_step
        + 0.22 * p_ex_jerk
        + 0.18 * p_ex_shock
        + 0.12 * p_purity
        + 0.12 * p_loud_jump
        + 0.07 * p_loud_jerk
        + 0.07 * p_post_step
    )
    return float(100.0 * (1.0 - penalty))


def spearman(xs, ys):
    if len(xs) < 2:
        return 0.0
    rx = np.argsort(np.argsort(xs)).astype(np.float64)
    ry = np.argsort(np.argsort(ys)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True, help="Path to simple_comparison.json")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    base_dir = args.report.parent
    data = json.loads(args.report.read_text(encoding="utf-8"))
    clips = data["blind_clips"]

    t0 = time.perf_counter()
    yamnet = ort.InferenceSession(
        str(args.models_dir / "yamnet.onnx"), providers=["CPUExecutionProvider"]
    )
    music_idx, clutter_idx, vocal_idx = load_yamnet_class_indices(
        args.models_dir / "yamnet_class_map.csv"
    )
    t_load = (time.perf_counter() - t0) * 1000.0

    # Evaluate strictly in blinded ID order (never touching method/plan during scoring).
    blind_order = sorted(clips, key=lambda c: c["blind_id"])
    t_inf0 = time.perf_counter()
    results = []
    for c in blind_order:
        wav_path = base_dir / c["wav_path"]
        mono48, sr = load_wav_mono_48k(wav_path)
        wav16 = downsample_to_16k(mono48, sr)
        ym = eval_yamnet_v2(
            yamnet, wav16, c["lead_secs"], c["fade_secs"], music_idx, clutter_idx, vocal_idx
        )
        ps = eval_waveform_psychoacoustics_v2(mono48, sr, c["lead_secs"], c["fade_secs"])
        merged = {**ym, **ps}
        score = composite_ml_score_v2(merged)
        results.append(
            {
                "blind_id": c["blind_id"],
                "pair_id": c["pair_id"],
                "stratum": c["stratum"],
                "method": c["method"],
                "fade_secs": c["fade_secs"],
                "planning_ms": c["planning_ms"],
                "unique_rendered": c["unique_rendered"],
                "total_wall_ms": c["total_wall_ms"],
                "j_proxy_v2": c["j_proxy_v2"],
                "pair_score_total": c["pair_score_total"],
                "beat_synced": c["beat_synced"],
                "beat_phase_rms_ms": c["beat_phase_rms_ms"],
                "low_clash_secs": c["low_clash_secs"],
                "ml_score_v2": score,
                **merged,
            }
        )
    t_inf = (time.perf_counter() - t_inf0) * 1000.0

    print("=== Independent Blind ML Judge Eval v2 (Length-Invariant YAMNet 16MB, CPU ONNX, No DNSMOS) ===")
    print(
        f"Model load: {t_load:.1f} ms | Scored {len(results)} blind WAV clips in "
        f"{t_inf:.1f} ms ({t_inf/max(1,len(results)):.1f} ms/clip)\n"
    )

    by_method = defaultdict(list)
    by_pair_method = defaultdict(dict)
    for r in results:
        by_method[r["method"]].append(r)
        by_pair_method[r["pair_id"]][r["method"]] = r

    order = [
        "time_crossfade",
        "current_planner",
        "folia_simple",
        "folia_hybrid",
        "melo_x_grid",
        "two_stage_top_k",
        "compact_random",
        "compact_hill_climb",
        "compact_ga",
        "surrogate_hybrid_ea",
        "uuz_nkd_heo",
    ]
    # Also include any unexpected method names dynamically.
    for k in sorted(by_method.keys()):
        if k not in order:
            order.append(k)

    print(
        f"{'Method':<19} {'Rend':>4} {'WallMs':>7} {'FadeS':>5} {'Sync%':>5} "
        f"{'MLv2':>7} {'ExStep':>6} {'ExJerk':>6} {'ExShk':>6} {'Pur':>5} "
        f"{'ExLJp':>5} {'PStep':>5} {'LowCl':>5} {'vsPlan(W/T/L)':>13}"
    )
    summary = []
    for m in order:
        rows = by_method.get(m, [])
        if not rows:
            continue
        n = len(rows)
        avg = lambda k: sum(r[k] for r in rows) / n
        sync_pct = 100.0 * sum(1 for r in rows if r["beat_synced"]) / n
        wins = ties = losses = 0
        for pid, pmap in by_pair_method.items():
            if m in pmap and "current_planner" in pmap:
                diff = pmap[m]["ml_score_v2"] - pmap["current_planner"]["ml_score_v2"]
                if diff > 0.5:
                    wins += 1
                elif diff < -0.5:
                    losses += 1
                else:
                    ties += 1
        wtl = f"{wins}/{ties}/{losses}"
        print(
            f"{m:<19} {avg('unique_rendered'):>4.0f} {avg('total_wall_ms'):>7.1f} "
            f"{avg('fade_secs'):>5.1f} {sync_pct:>4.0f}% "
            f"{avg('ml_score_v2'):>7.2f} {avg('yamnet_excess_step'):>6.3f} "
            f"{avg('yamnet_excess_jerk'):>6.3f} {avg('yamnet_excess_shock'):>6.3f} "
            f"{avg('yamnet_music_purity'):>5.3f} {avg('momentary_excess_jump_db'):>5.2f} "
            f"{avg('wav_post_step_db'):>5.2f} {avg('low_clash_secs'):>5.2f} {wtl:>13}"
        )
        summary.append(
            {
                "method": m,
                "mean_renders": avg("unique_rendered"),
                "mean_wall_ms": avg("total_wall_ms"),
                "mean_fade_secs": avg("fade_secs"),
                "beat_synced_rate": sync_pct / 100.0,
                "mean_ml_score_v2": avg("ml_score_v2"),
                "mean_yamnet_excess_step": avg("yamnet_excess_step"),
                "mean_yamnet_excess_jerk": avg("yamnet_excess_jerk"),
                "mean_yamnet_excess_shock": avg("yamnet_excess_shock"),
                "mean_yamnet_purity": avg("yamnet_music_purity"),
                "mean_momentary_excess_jump_db": avg("momentary_excess_jump_db"),
                "mean_wav_post_step_db": avg("wav_post_step_db"),
                "mean_low_clash_secs": avg("low_clash_secs"),
                "vs_current_planner": {"wins": wins, "ties": ties, "losses": losses},
            }
        )

    present_order = [m for m in order if by_method.get(m)]
    short_names = {
        "time_crossfade": "Time",
        "current_planner": "Plan",
        "folia_simple": "Folia",
        "folia_hybrid": "Hybr",
        "melo_x_grid": "MeloX",
        "two_stage_top_k": "TopK",
        "compact_random": "Rand",
        "compact_hill_climb": "Hill",
        "compact_ga": "C-GA",
        "surrogate_hybrid_ea": "S-HEA",
        "uuz_nkd_heo": "UUZ-N",
    }
    print("\n=== Per-Pair Blind ML Eval v2 Score (higher = better) ===")
    hdr = " ".join(f"{short_names.get(m, m[:5]):>6}" for m in present_order)
    print(f"{'Pair':<28} {hdr}")
    for pid in sorted(by_pair_method.keys()):
        pm = by_pair_method[pid]
        vals = [f"{pm[m]['ml_score_v2']:>6.2f}" if m in pm else "   -  " for m in present_order]
        print(f"{pid:<28} " + " ".join(vals))

    neg_j = [-r["j_proxy_v2"] for r in results]
    neg_ps = [-r["pair_score_total"] for r in results]
    fades = [r["fade_secs"] for r in results]
    mls = [r["ml_score_v2"] for r in results]
    rho_j = spearman(neg_j, mls)
    rho_ps = spearman(neg_ps, mls)
    rho_len = spearman(fades, mls)
    print(f"\nIndependent Eval v2 Correlations across {len(results)} blind clips:")
    print(f"  -J_optimizer vs Eval v2 ML Score: rho = {rho_j:+.3f}")
    print(f"  -PairScore   vs Eval v2 ML Score: rho = {rho_ps:+.3f}")
    print(f"  fade_secs    vs Eval v2 ML Score: rho = {rho_len:+.3f}  (length-bias audit; ~0 = unbiased)")

    out_path = args.out or (base_dir / "ml_blind_eval_v2.json")
    out_path.write_text(
        json.dumps(
            {
                "eval_version": "eval_v2_length_invariant",
                "model_load_ms": t_load,
                "inference_ms": t_inf,
                "ms_per_clip": t_inf / max(1, len(results)),
                "spearman_neg_j_opt_vs_ml_v2": rho_j,
                "spearman_neg_pair_score_vs_ml_v2": rho_ps,
                "spearman_fade_secs_vs_ml_v2": rho_len,
                "summary": summary,
                "per_clip": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Eval v2 blind ML report to: {out_path}")


if __name__ == "__main__":
    main()
