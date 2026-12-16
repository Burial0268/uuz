#!/usr/bin/env python3
"""
Independent Physical & MUSDB18-HQ Ground-Truth Audit (Eval v2 Pillar B).

Strictly obeys docs/EVALUATION_PROTOCOL.md Firewall & Anti-Overfitting Principles:
  - Zero feedback from any audit output back into J_uuz, NkdStudentModel, or uuz-saa.
  - Pure Python + NumPy (zero external ML weights, zero scipy/sklearn dependency).
  - General-purpose & length-invariant: all seam metrics are context-relative (`seam` vs
    `pre_A`/`post_B`), reporting both Mean and P90 worst-tail across strata/tracks.

Subcommands:
  1. audit-clips         Waveform-only blinded stereo panning (3-band P_l/P_m/P_h),
                         M/S width continuity, dynamic crest preservation, and IEC 61672-1
                         A-weighted M/S spectral excess step (inspired by sony/fxnorm-automix).
                         Works on ANY simple_comparison.json + ml_blind_clips/.
  2. audit-vocals        Zero-shot MUSDB18-HQ audit of frozen 0 MB `uuz analyze-track`
                         (foreground.vocalLikelihood, leadSalience, legacy vocalActivity)
                         against ground-truth `vocals.wav` stems at 0.25 s and 2.0 s scales.
  3. audit-stems         Offline post-hoc MUSDB18-HQ ground-truth simultaneous `vocals.wav`
                         and sub-220 Hz `bass.wav` overlap audit on rendered transitions.
  4. build-musdb-manifest Builds an artist-disjoint, holdout-only `mixture.wav` manifest
                         from a local MUSDB18-HQ directory (stems never exposed to optimizer).
  5. self-test           Runs deterministic synthetic verification tests for all audit metrics.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─── Audio I/O (16/24/32-bit PCM WAV, zero external dependencies) ────────────


def load_wav_stereo(path: Path) -> Tuple[np.ndarray, int, bool]:
    """Load PCM WAV (16/24/32-bit) as float32 stereo [N, 2] in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)

    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        # Unpack 24-bit little-endian signed PCM into int32.
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        x = np.where(x & 0x800000, x - 0x1000000, x)
        pcm = x.astype(np.float32) / 8388608.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width ({sw * 8}-bit): {path}")

    if ch == 1:
        stereo = np.stack([pcm, pcm], axis=1)
        return stereo, sr, False
    pcm = pcm.reshape(-1, ch)
    return pcm[:, :2].copy(), sr, True


def write_wav_16bit(path: Path, stereo: np.ndarray, sr: int) -> None:
    arr = np.clip(stereo, -1.0, 1.0)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    pcm16 = np.round(arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


# ─── Math & Ranking Helpers (Exact Mann-Whitney U ROC-AUC / PR-AUC) ──────────


def a_weighting_gain(freqs_hz: np.ndarray) -> np.ndarray:
    """IEC 61672-1 A-weighting amplitude response normalized to 1.0 (0 dB) at 1 kHz."""
    f2 = np.maximum(freqs_hz.astype(np.float64), 1e-6) ** 2
    num = (12194.0**2) * (f2**2)
    den = (
        (f2 + 20.6**2)
        * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
        * (f2 + 12194.0**2)
    )
    ra = num / np.maximum(den, 1e-30)
    f1k = 1000.0**2
    ra_1k = ((12194.0**2) * (f1k**2)) / (
        (f1k + 20.6**2)
        * math.sqrt((f1k + 107.7**2) * (f1k + 737.9**2))
        * (f1k + 12194.0**2)
    )
    gain = ra / ra_1k
    gain[freqs_hz <= 0.0] = 0.0
    return gain.astype(np.float64)


def average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks with exact tie handling."""
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact ROC-AUC via Mann-Whitney U statistic with tie handling."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = average_ranks(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Average Precision (step-wise PR-AUC) without sklearn."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return None
    # Sort descending by score; group tied scores cleanly.
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = 0.0
    fp = 0.0
    prev_recall = 0.0
    ap = 0.0
    n = len(y_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        pos_in_grp = float(np.sum(y_sorted[i:j] == 1))
        neg_in_grp = float((j - i) - pos_in_grp)
        tp += pos_in_grp
        fp += neg_in_grp
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def spearman(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    rx = average_ranks(np.asarray(xs, dtype=np.float64))
    ry = average_ranks(np.asarray(ys, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0.0 else 0.0


# ─── Pillar B.3: Waveform-Only Stereo Field & Dynamic Range Audit ────────────


def _stft_power(x: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    n_frames = 1 + max(0, (len(x) - n_fft) // hop)
    if len(x) < n_fft:
        return np.zeros((0, n_fft // 2 + 1), dtype=np.float64)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx] * window[None, :]
    spec = np.fft.rfft(frames, axis=1)
    return (spec.real**2 + spec.imag**2).astype(np.float64)


def eval_clip_stereo_dynamics(
    stereo: np.ndarray, sr: int, lead_s: float, fade_s: float
) -> Dict[str, float]:
    """
    Length-invariant, context-relative waveform-only stereo & dynamics audit
    (adapted from sony/fxnorm-automix evaluate.py & StereoLoss for track transitions).

    Zero access to plan, method name, or optimizer objective.
    """
    n_fft = 2048
    hop = 1024
    if len(stereo) < n_fft * 4:
        return {
            "excess_pan_drift_low": 0.0,
            "excess_pan_drift_mid": 0.0,
            "excess_pan_drift_high": 0.0,
            "excess_pan_drift_mean": 0.0,
            "seam_ms_width": 0.0,
            "ctx_ms_width": 0.0,
            "stereo_collapse_drop": 0.0,
            "excess_ms_width_jump": 0.0,
            "seam_crest_db": 0.0,
            "ctx_crest_db": 0.0,
            "excess_crest_drop_db": 0.0,
            "crest_p10_drop_db": 0.0,
            "seam_dyn_spread_db": 0.0,
            "aw_mid_excess_step_db": 0.0,
            "aw_side_excess_step_db": 0.0,
        }

    left = stereo[:, 0].astype(np.float64)
    right = stereo[:, 1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    # Periodic Hann window
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    p_l = _stft_power(left, n_fft, hop, win)
    p_r = _stft_power(right, n_fft, hop, win)
    p_m = _stft_power(mid, n_fft, hop, win)
    p_s = _stft_power(side, n_fft, hop, win)

    n_frames = p_l.shape[0]
    t_frames = (np.arange(n_frames) * hop + 0.5 * n_fft) / float(sr)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    seam_lo = max(0.0, lead_s - 0.5)
    seam_hi = lead_s + fade_s + 0.5
    pre_mask = t_frames < seam_lo
    seam_mask = (t_frames >= seam_lo) & (t_frames <= seam_hi)
    post_mask = t_frames > seam_hi
    if np.sum(seam_mask) < 4:
        seam_mask = np.ones(n_frames, dtype=bool)
    ctx_mask = pre_mask | post_mask

    # Active frame mask (ignore near-silence frames > 45 dB below clip peak frame)
    total_e = np.sum(p_l + p_r, axis=1)
    e_thresh = max(1e-12, float(np.max(total_e)) * 1e-4)
    active = total_e >= e_thresh

    # 1) 3-band stereo panning continuity (Low <250 Hz, Mid 250-2500 Hz, High 2500-16000 Hz)
    bands = {
        "low": (freqs >= 20.0) & (freqs < 250.0),
        "mid": (freqs >= 250.0) & (freqs < 2500.0),
        "high": (freqs >= 2500.0) & (freqs < min(16000.0, 0.48 * sr)),
    }

    def _mean_drift(series: np.ndarray, mask: np.ndarray) -> float:
        idx = np.where(mask & active)[0]
        if len(idx) < 3:
            return 0.0
        # Only take consecutive steps where both frames are inside the masked active region
        consec = np.where(np.diff(idx) == 1)[0]
        if len(consec) == 0:
            return 0.0
        d = np.abs(series[idx[consec + 1]] - series[idx[consec]])
        return float(np.mean(d))

    excess_pan = {}
    for bname, bmask in bands.items():
        el = np.sum(p_l[:, bmask], axis=1)
        er = np.sum(p_r[:, bmask], axis=1)
        pan = (el - er) / np.maximum(el + er, 1e-12)
        s_drift = _mean_drift(pan, seam_mask)
        c_pre = _mean_drift(pan, pre_mask)
        c_post = _mean_drift(pan, post_mask)
        has_pre = np.sum(pre_mask & active) >= 4
        has_post = np.sum(post_mask & active) >= 4
        if has_pre and has_post:
            c_drift = 0.5 * (c_pre + c_post)
        elif has_pre:
            c_drift = c_pre
        elif has_post:
            c_drift = c_post
        else:
            c_drift = 0.0
        excess_pan[bname] = max(0.0, s_drift - c_drift)

    # 2) Mid/Side stereo width continuity & stereo collapse detection
    em = np.sum(p_m[:, (freqs >= 40.0) & (freqs < min(16000.0, 0.48 * sr))], axis=1)
    es = np.sum(p_s[:, (freqs >= 40.0) & (freqs < min(16000.0, 0.48 * sr))], axis=1)
    width = es / np.maximum(em + es, 1e-12)

    seam_act = seam_mask & active
    ctx_act = ctx_mask & active
    seam_w_mean = float(np.mean(width[seam_act])) if np.any(seam_act) else 0.0
    ctx_w_mean = float(np.mean(width[ctx_act])) if np.any(ctx_act) else seam_w_mean
    # Stereo collapse drop: positive if seam narrows noticeably below context width
    stereo_collapse_drop = max(0.0, ctx_w_mean - seam_w_mean)

    # Smooth width over ~200 ms (9 frames) to measure macro stereo-image jumps cleanly
    k_smooth = 9
    if n_frames >= k_smooth:
        w_smooth = np.convolve(width, np.ones(k_smooth) / k_smooth, mode="same")
    else:
        w_smooth = width

    def _max_jump(series: np.ndarray, mask: np.ndarray) -> Tuple[float, np.ndarray]:
        idx = np.where(mask & active)[0]
        if len(idx) < 3:
            return 0.0, np.array([], dtype=np.float64)
        consec = np.where(np.diff(idx) == 1)[0]
        if len(consec) == 0:
            return 0.0, np.array([], dtype=np.float64)
        d = np.abs(series[idx[consec + 1]] - series[idx[consec]])
        return float(np.max(d)), d

    seam_w_jump, _ = _max_jump(w_smooth, seam_mask)
    _, pre_wd = _max_jump(w_smooth, pre_mask)
    _, post_wd = _max_jump(w_smooth, post_mask)
    ctx_wd = np.concatenate([pre_wd, post_wd]) if (len(pre_wd) + len(post_wd)) > 0 else np.array([0.0])
    ctx_w_p95 = float(np.percentile(ctx_wd, 95))
    excess_ms_width_jump = max(0.0, seam_w_jump - ctx_w_p95)

    # 3) IEC 61672-1 A-weighted Sum/Diff (Mid/Side) spectral excess step (dB, length-invariant)
    aw_pow = a_weighting_gain(freqs) ** 2
    aud_mask = (freqs >= 30.0) & (freqs <= min(16000.0, 0.48 * sr))
    aw_sub = aw_pow[aud_mask]

    def _aw_excess_step_db(power_mat: np.ndarray) -> float:
        # Pool into 24 log-spaced perceptual bands after A-weighting, average every 4 frames (~85 ms)
        f_sub = freqs[aud_mask]
        edges = np.geomspace(40.0, min(14000.0, 0.45 * sr), 25)
        n_b = 24
        band_log = np.empty((n_frames, n_b), dtype=np.float64)
        weighted = power_mat[:, aud_mask] * aw_sub[None, :]
        for b in range(n_b):
            bm = (f_sub >= edges[b]) & (f_sub < edges[b + 1])
            if np.any(bm):
                e = np.mean(weighted[:, bm], axis=1)
            else:
                e = np.zeros(n_frames, dtype=np.float64)
            band_log[:, b] = 10.0 * np.log10(np.maximum(e, 1e-12))

        # Downsample by block-averaging 4 frames (~85 ms) for perceptual integration
        blk = 4
        nb = n_frames // blk
        if nb < 4:
            return 0.0
        bl = band_log[: nb * blk].reshape(nb, blk, n_b).mean(axis=1)
        t_blk = t_frames[: nb * blk].reshape(nb, blk).mean(axis=1)
        act_blk = active[: nb * blk].reshape(nb, blk).all(axis=1)
        step = np.sqrt(np.mean(np.diff(bl, axis=0) ** 2, axis=1))
        t_mid = 0.5 * (t_blk[:-1] + t_blk[1:])
        act_step = act_blk[:-1] & act_blk[1:]

        sm = (t_mid >= seam_lo) & (t_mid <= seam_hi) & act_step
        pm = (t_mid < seam_lo) & act_step
        qm = (t_mid > seam_hi) & act_step
        s_val = float(np.mean(step[sm])) if np.any(sm) else 0.0
        if np.any(pm) and np.any(qm):
            c_val = 0.5 * (float(np.mean(step[pm])) + float(np.mean(step[qm])))
        elif np.any(pm):
            c_val = float(np.mean(step[pm]))
        elif np.any(qm):
            c_val = float(np.mean(step[qm]))
        else:
            c_val = 0.0
        return max(0.0, s_val - c_val)

    aw_mid_ex = _aw_excess_step_db(p_m)
    aw_side_ex = _aw_excess_step_db(p_s)

    # 4) Dynamic Crest-Factor Preservation (400 ms windows, 100 ms hop)
    d_win = int(round(0.4 * sr))
    d_hop = int(round(0.1 * sr))
    n_dw = 1 + max(0, (len(stereo) - d_win) // d_hop)
    crests = np.empty(n_dw, dtype=np.float64)
    rms_dbs = np.empty(n_dw, dtype=np.float64)
    d_centers = np.empty(n_dw, dtype=np.float64)
    for i in range(n_dw):
        s0 = i * d_hop
        seg = stereo[s0 : s0 + d_win]
        rms = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        peak = float(np.max(np.abs(seg))) + 1e-12
        crests[i] = 20.0 * math.log10(peak / rms)
        rms_dbs[i] = 20.0 * math.log10(rms)
        d_centers[i] = (s0 + 0.5 * d_win) / float(sr)

    d_active = rms_dbs >= (float(np.max(rms_dbs)) - 35.0)
    d_seam = (d_centers >= seam_lo) & (d_centers <= seam_hi) & d_active
    d_ctx = ((d_centers < seam_lo) | (d_centers > seam_hi)) & d_active

    if np.any(d_seam):
        seam_crest = float(np.mean(crests[d_seam]))
        seam_crest_p10 = float(np.percentile(crests[d_seam], 10))
        seam_dyn_spread = float(
            np.percentile(rms_dbs[d_seam], 95) - np.percentile(rms_dbs[d_seam], 10)
        )
    else:
        seam_crest = seam_crest_p10 = seam_dyn_spread = 0.0

    if np.any(d_ctx):
        ctx_crest = float(np.mean(crests[d_ctx]))
        ctx_crest_p10 = float(np.percentile(crests[d_ctx], 10))
    else:
        ctx_crest = seam_crest
        ctx_crest_p10 = seam_crest_p10

    excess_crest_drop = max(0.0, ctx_crest - seam_crest)
    crest_p10_drop = max(0.0, ctx_crest_p10 - seam_crest_p10)

    return {
        "excess_pan_drift_low": excess_pan["low"],
        "excess_pan_drift_mid": excess_pan["mid"],
        "excess_pan_drift_high": excess_pan["high"],
        "excess_pan_drift_mean": (excess_pan["low"] + excess_pan["mid"] + excess_pan["high"]) / 3.0,
        "seam_ms_width": seam_w_mean,
        "ctx_ms_width": ctx_w_mean,
        "stereo_collapse_drop": stereo_collapse_drop,
        "excess_ms_width_jump": excess_ms_width_jump,
        "seam_crest_db": seam_crest,
        "ctx_crest_db": ctx_crest,
        "excess_crest_drop_db": excess_crest_drop,
        "crest_p10_drop_db": crest_p10_drop,
        "seam_dyn_spread_db": seam_dyn_spread,
        "aw_mid_excess_step_db": aw_mid_ex,
        "aw_side_excess_step_db": aw_side_ex,
    }


def cmd_audit_clips(args: argparse.Namespace) -> None:
    base_dir = args.report.parent
    data = json.loads(args.report.read_text(encoding="utf-8"))
    clips = data["blind_clips"]

    # Strict blinding firewall: process strictly in sorted blind_id order.
    blind_order = sorted(clips, key=lambda c: c["blind_id"])
    t0 = time.perf_counter()
    results = []
    for c in blind_order:
        wav_path = base_dir / c["wav_path"]
        stereo, sr, _is_stereo = load_wav_stereo(wav_path)
        m = eval_clip_stereo_dynamics(stereo, sr, c["lead_secs"], c["fade_secs"])
        results.append(
            {
                "blind_id": c["blind_id"],
                "pair_id": c["pair_id"],
                "stratum": c["stratum"],
                "method": c["method"],
                "fade_secs": c["fade_secs"],
                **m,
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("=== Independent Waveform-Only Stereo & Dynamics Physical Audit (Pillar B.3) ===")
    print(
        f"Audited {len(results)} blinded stereo WAVs in {elapsed_ms:.1f} ms "
        f"({elapsed_ms / max(1, len(results)):.1f} ms/clip)\n"
    )

    by_method = defaultdict(list)
    for r in results:
        by_method[r["method"]].append(r)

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
    for k in sorted(by_method.keys()):
        if k not in order:
            order.append(k)

    print(
        f"{'Method':<19} {'N':>3} "
        f"{'PanDr':>6} {'PanP90':>6} "
        f"{'WJump':>6} {'WCol':>6} "
        f"{'CrDrp':>6} {'CrP90':>6} "
        f"{'AWMid':>6} {'AWSid':>6}"
    )
    summary = []
    for m in order:
        rows = by_method.get(m, [])
        if not rows:
            continue
        avg = lambda k: float(np.mean([r[k] for r in rows]))
        p90 = lambda k: float(np.percentile([r[k] for r in rows], 90))
        print(
            f"{m:<19} {len(rows):>3} "
            f"{avg('excess_pan_drift_mean'):>6.4f} {p90('excess_pan_drift_mean'):>6.4f} "
            f"{avg('excess_ms_width_jump'):>6.4f} {avg('stereo_collapse_drop'):>6.4f} "
            f"{avg('excess_crest_drop_db'):>6.2f} {p90('excess_crest_drop_db'):>6.2f} "
            f"{avg('aw_mid_excess_step_db'):>6.2f} {avg('aw_side_excess_step_db'):>6.2f}"
        )
        summary.append(
            {
                "method": m,
                "count": len(rows),
                "mean_excess_pan_drift": avg("excess_pan_drift_mean"),
                "p90_excess_pan_drift": p90("excess_pan_drift_mean"),
                "mean_excess_ms_width_jump": avg("excess_ms_width_jump"),
                "mean_stereo_collapse_drop": avg("stereo_collapse_drop"),
                "mean_excess_crest_drop_db": avg("excess_crest_drop_db"),
                "p90_excess_crest_drop_db": p90("excess_crest_drop_db"),
                "mean_aw_mid_excess_step_db": avg("aw_mid_excess_step_db"),
                "mean_aw_side_excess_step_db": avg("aw_side_excess_step_db"),
            }
        )

    # Length-bias check (general-purpose invariant: must NOT systematically favor short cuts!)
    fades = [r["fade_secs"] for r in results]
    print("\n=== Length-Invariance Sanity Audit (Spearman rho vs fade_secs) ===")
    for k in (
        "excess_pan_drift_mean",
        "excess_ms_width_jump",
        "excess_crest_drop_db",
        "aw_mid_excess_step_db",
        "aw_side_excess_step_db",
    ):
        rho = spearman(fades, [r[k] for r in results])
        print(f"  fade_secs vs {k:<24}: rho = {rho:+.3f}")

    out_path = args.out or (base_dir / "physical_stereo_dynamics_audit.json")
    out_path.write_text(
        json.dumps(
            {
                "report": str(args.report),
                "summary": summary,
                "per_clip": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved audit JSON to {out_path}")


# ─── Pillar B.2a: MUSDB18-HQ Zero-Shot Front-End Vocal/Lead Audit ────────────


def discover_musdb_tracks(musdb_root: Path, split: str = "test") -> List[Path]:
    """Find MUSDB18-HQ track folders containing mixture.wav + vocals.wav."""
    roots = []
    if split == "all":
        for sub in ("test", "train"):
            if (musdb_root / sub).is_dir():
                roots.append(musdb_root / sub)
        if not roots:
            roots.append(musdb_root)
    else:
        sub = musdb_root / split
        roots.append(sub if sub.is_dir() else musdb_root)

    tracks = []
    for r in roots:
        for d in sorted(r.iterdir()):
            if d.is_dir() and (d / "mixture.wav").is_file() and (d / "vocals.wav").is_file():
                tracks.append(d)
    return tracks


def window_rms_energy(stereo: np.ndarray, sr: int, win_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-window (rms_db, mean_power) aligned to [k*win_s, (k+1)*win_s)."""
    step = max(1, int(round(win_s * sr)))
    n_win = len(stereo) // step
    if n_win == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    trimmed = stereo[: n_win * step].reshape(n_win, step, 2).astype(np.float64)
    power = np.mean(trimmed * trimmed, axis=(1, 2))
    rms_db = 10.0 * np.log10(np.maximum(power, 1e-12))
    return rms_db, power


def run_uuz_analyze(uuz_bin: Path, audio_path: Path, cache_dir: Optional[Path]) -> dict:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(str(audio_path.resolve()).encode("utf-8")).hexdigest()[:16]
        cpath = cache_dir / f"{audio_path.parent.name}_{h}.json"
        if cpath.is_file():
            return json.loads(cpath.read_text(encoding="utf-8"))
        subprocess.run(
            [str(uuz_bin), "analyze-track", "--audio", str(audio_path), "--out", str(cpath)],
            check=True,
        )
        return json.loads(cpath.read_text(encoding="utf-8"))
    proc = subprocess.run(
        [str(uuz_bin), "analyze-track", "--audio", str(audio_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _is_usable_uuz_binary(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def resolve_uuz_binary(
    explicit_path: Optional[Path] = None, project_root: Optional[Path] = None
) -> Path:
    """Resolve an explicit override or find the workspace's built uuz executable."""
    if explicit_path is not None:
        requested = Path(explicit_path).expanduser()
        if _is_usable_uuz_binary(requested):
            return requested.resolve()

        path_lookup = shutil.which(str(explicit_path))
        if path_lookup:
            return Path(path_lookup).resolve()

        raise SystemExit(
            f"--uuz-bin does not name an executable file or a command on PATH: {explicit_path}"
        )

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    executable_names = ("uuz.exe", "uuz") if os.name == "nt" else ("uuz",)
    candidates = [
        root / "target" / build / name
        for build in ("release", "debug")
        for name in executable_names
    ]
    for candidate in candidates:
        if _is_usable_uuz_binary(candidate):
            return candidate.resolve()

    path_lookup = shutil.which("uuz")
    if path_lookup:
        return Path(path_lookup).resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise SystemExit(
        "Could not locate the uuz executable. Searched workspace build paths "
        f"({searched}) and PATH. Build it with `cargo build --release -p uuz` "
        "or pass `--uuz-bin <path>`."
    )


def resample_series_to_windows(
    series: List[float], src_win_s: float, n_dst: int, dst_win_s: float
) -> np.ndarray:
    """Average or sample a uniform time series onto target windows [k*dst_win_s, (k+1)*dst_win_s)."""
    arr = np.asarray(series, dtype=np.float64)
    if len(arr) == 0 or n_dst == 0:
        return np.zeros(n_dst, dtype=np.float64)
    out = np.zeros(n_dst, dtype=np.float64)
    for k in range(n_dst):
        t0 = k * dst_win_s
        t1 = (k + 1) * dst_win_s
        i0 = max(0, int(math.floor(t0 / src_win_s)))
        i1 = min(len(arr), max(i0 + 1, int(math.ceil(t1 / src_win_s))))
        out[k] = float(np.mean(arr[i0:i1]))
    return out


def evaluate_vocal_predictions_against_gt(
    mix_stereo: np.ndarray,
    voc_stereo: np.ndarray,
    sr: int,
    analysis: dict,
    win_s: float,
    share_thresh: float = 0.05,
    rms_db_thresh: float = -40.0,
) -> Dict[str, Optional[float]]:
    n = min(len(mix_stereo), len(voc_stereo))
    mix_db, mix_p = window_rms_energy(mix_stereo[:n], sr, win_s)
    voc_db, voc_p = window_rms_energy(voc_stereo[:n], sr, win_s)
    n_win = len(voc_db)
    if n_win == 0:
        return {}

    share = voc_p / np.maximum(mix_p, 1e-12)
    gt = ((voc_db > rms_db_thresh) & (share >= share_thresh)).astype(np.int32)

    fg = analysis.get("foreground") or {}
    fg_win = float(fg.get("windowDuration", 0.25))
    va = analysis.get("vocalActivity") or {}
    va_win = float(va.get("windowDuration", 0.5))

    scores = {
        "foreground_vocal_likelihood": resample_series_to_windows(
            fg.get("vocalLikelihood", []), fg_win, n_win, win_s
        ),
        "foreground_lead_salience": resample_series_to_windows(
            fg.get("leadSalience", []), fg_win, n_win, win_s
        ),
        "legacy_vocal_risk": resample_series_to_windows(
            va.get("risk", []), va_win, n_win, win_s
        ),
    }

    res = {
        "n_windows": n_win,
        "gt_positive_rate": float(np.mean(gt)),
        "gt": gt,
        "scores": scores,
    }
    for name, sc in scores.items():
        res[f"{name}_roc_auc"] = roc_auc_exact(gt, sc)
        res[f"{name}_pr_auc"] = pr_auc_exact(gt, sc)
    return res


def cmd_audit_vocals(args: argparse.Namespace) -> None:
    uuz_bin = resolve_uuz_binary(args.uuz_bin)
    tracks = discover_musdb_tracks(args.musdb_root, args.split)
    if not tracks:
        raise SystemExit(
            f"No MUSDB18-HQ tracks (mixture.wav + vocals.wav) found under {args.musdb_root} (split={args.split})"
        )
    if args.max_tracks > 0:
        tracks = tracks[: args.max_tracks]

    print(
        f"=== Zero-Shot MUSDB18-HQ Front-End Vocal/Lead Audit "
        f"({len(tracks)} tracks, split={args.split}, 0 MB ML) ==="
    )
    print(
        "Anti-overfitting guardrail: frozen uuz-saa sees ONLY mixture.wav; "
        "vocals.wav is strictly offline ground truth.\n"
    )

    scales = [("frame_0.25s", 0.25), ("bar_2.0s", 2.0)]
    thresholds = [0.02, 0.05, 0.10]
    predictors = ["foreground_vocal_likelihood", "foreground_lead_salience", "legacy_vocal_risk"]

    pooled = {
        (sname, th): {"gt": [], "scores": {p: [] for p in predictors}}
        for sname, _ in scales
        for th in thresholds
    }
    per_track_aucs = {
        (sname, th, p): [] for sname, _ in scales for th in thresholds for p in predictors
    }
    track_records = []

    t0 = time.perf_counter()
    for tdir in tracks:
        mix_path = tdir / "mixture.wav"
        voc_path = tdir / "vocals.wav"
        analysis = run_uuz_analyze(uuz_bin, mix_path, args.cache_dir)
        mix_stereo, sr_m, _ = load_wav_stereo(mix_path)
        voc_stereo, sr_v, _ = load_wav_stereo(voc_path)
        if sr_m != sr_v:
            raise ValueError(f"Sample rate mismatch in {tdir.name}: {sr_m} vs {sr_v}")

        rec = {"track": tdir.name}
        for sname, win_s in scales:
            for th in thresholds:
                ev = evaluate_vocal_predictions_against_gt(
                    mix_stereo, voc_stereo, sr_m, analysis, win_s, share_thresh=th
                )
                if not ev:
                    continue
                pooled[(sname, th)]["gt"].append(ev["gt"])
                for p in predictors:
                    pooled[(sname, th)]["scores"][p].append(ev["scores"][p])
                    auc = ev[f"{p}_roc_auc"]
                    if auc is not None:
                        per_track_aucs[(sname, th, p)].append(auc)
                if th == 0.05:
                    rec[f"{sname}_pos_rate"] = ev["gt_positive_rate"]
                    for p in predictors:
                        rec[f"{sname}_{p}_auc"] = ev[f"{p}_roc_auc"]
        track_records.append(rec)

    elapsed = time.perf_counter() - t0
    print(f"Completed {len(tracks)} tracks in {elapsed:.1f} s\n")
    print(
        f"{'Scale':<12} {'Share':>5} {'Predictor':<28} "
        f"{'PoolAUC':>7} {'PoolAP':>7} {'TrkMean':>7} {'TrkStd':>6} {'TrkP25':>7}"
    )
    summary_rows = []
    for sname, _ in scales:
        for th in thresholds:
            gt_all = np.concatenate(pooled[(sname, th)]["gt"])
            for p in predictors:
                sc_all = np.concatenate(pooled[(sname, th)]["scores"][p])
                p_auc = roc_auc_exact(gt_all, sc_all)
                p_ap = pr_auc_exact(gt_all, sc_all)
                t_list = per_track_aucs[(sname, th, p)]
                t_mean = float(np.mean(t_list)) if t_list else 0.0
                t_std = float(np.std(t_list)) if t_list else 0.0
                t_p25 = float(np.percentile(t_list, 25)) if t_list else 0.0
                print(
                    f"{sname:<12} {th*100:>4.0f}% {p:<28} "
                    f"{(p_auc or 0.0):>7.4f} {(p_ap or 0.0):>7.4f} "
                    f"{t_mean:>7.4f} {t_std:>6.4f} {t_p25:>7.4f}"
                )
                summary_rows.append(
                    {
                        "scale": sname,
                        "vocal_share_thresh": th,
                        "predictor": p,
                        "pooled_roc_auc": p_auc,
                        "pooled_pr_auc": p_ap,
                        "per_track_mean_auc": t_mean,
                        "per_track_std_auc": t_std,
                        "per_track_p25_auc": t_p25,
                        "valid_tracks": len(t_list),
                    }
                )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "musdb_root": str(args.musdb_root),
                    "split": args.split,
                    "num_tracks": len(tracks),
                    "summary": summary_rows,
                    "per_track": track_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved vocal audit JSON to {args.out}")


# ─── Pillar B.2b: MUSDB18-HQ Ground-Truth Stem Overlap Audit ─────────────────


def _slice_resampled_stem(
    stereo: np.ndarray, sr: int, start_s: float, dur_s: float, rate: float
) -> np.ndarray:
    """Slice [start_s, start_s + dur_s * rate] and linearly map to exact dur_s length."""
    out_frames = max(1, int(round(dur_s * sr)))
    src_frames = len(stereo)
    t_src = start_s + (np.arange(out_frames, dtype=np.float64) / sr) * max(rate, 0.25)
    pos = t_src * sr
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, max(0, src_frames - 1))
    i1 = np.clip(i0 + 1, 0, max(0, src_frames - 1))
    frac = (pos - i0)[:, None]
    out_of_bounds = (pos < 0.0) | (pos >= src_frames)
    seg = stereo[i0] * (1.0 - frac) + stereo[i1] * frac
    seg[out_of_bounds] = 0.0
    return seg.astype(np.float64)


def compute_gt_stem_overlap(
    voc_a: np.ndarray,
    voc_b: np.ndarray,
    bass_a: np.ndarray,
    bass_b: np.ndarray,
    sr: int,
    start_a_s: float,
    entry_b_s: float,
    fade_s: float,
    rate_a: float = 1.0,
    rate_b: float = 1.0,
    incoming_gain: float = 1.0,
    has_bass_swap: bool = False,
) -> Dict[str, float]:
    """Compute exact ground-truth simultaneous vocal clash & sub-220 Hz bass clash offline."""
    if fade_s <= 0.1:
        return {
            "gt_vocal_clash_secs": 0.0,
            "gt_vocal_clash_ratio": 0.0,
            "gt_bass_clash_secs": 0.0,
            "gt_bass_clash_ratio": 0.0,
        }

    va = _slice_resampled_stem(voc_a, sr, start_a_s, fade_s, rate_a)
    vb = _slice_resampled_stem(voc_b, sr, entry_b_s, fade_s, rate_b) * incoming_gain
    ba = _slice_resampled_stem(bass_a, sr, start_a_s, fade_s, rate_a)
    bb = _slice_resampled_stem(bass_b, sr, entry_b_s, fade_s, rate_b) * incoming_gain

    n = len(va)
    p = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
    g_a = np.cos(0.5 * math.pi * p)
    g_b = np.sin(0.5 * math.pi * p)

    va_w = va * g_a
    vb_w = vb * g_b
    if has_bass_swap:
        # Honor bass swap: outgoing low-end swaps out across [0.40, 0.60], incoming enters after 0.40
        sw_a = np.clip((0.60 - p) / 0.20, 0.0, 1.0)
        sw_b = np.clip((p - 0.40) / 0.20, 0.0, 1.0)
        ba_w = ba * g_a * sw_a
        bb_w = bb * g_b * sw_b
    else:
        ba_w = ba * g_a
        bb_w = bb * g_b

    # Evaluate in 100 ms windows
    win_s = 0.1
    va_db, _ = window_rms_energy(va_w, sr, win_s)
    vb_db, _ = window_rms_energy(vb_w, sr, win_s)
    ba_db, _ = window_rms_energy(ba_w, sr, win_s)
    bb_db, _ = window_rms_energy(bb_w, sr, win_s)

    n_w = len(va_db)
    if n_w == 0:
        return {
            "gt_vocal_clash_secs": 0.0,
            "gt_vocal_clash_ratio": 0.0,
            "gt_bass_clash_secs": 0.0,
            "gt_bass_clash_ratio": 0.0,
        }

    voc_both = (va_db > -38.0) & (vb_db > -38.0)
    bass_both = (ba_db > -34.0) & (bb_db > -34.0)
    return {
        "gt_vocal_clash_secs": float(np.sum(voc_both) * win_s),
        "gt_vocal_clash_ratio": float(np.mean(voc_both)),
        "gt_bass_clash_secs": float(np.sum(bass_both) * win_s),
        "gt_bass_clash_ratio": float(np.mean(bass_both)),
    }


def cmd_audit_stems(args: argparse.Namespace) -> None:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pair_dirs = {
        e["pair_id"]: (Path(e["track_a_path"]).parent, Path(e["track_b_path"]).parent)
        for e in manifest["pairs"]
    }

    stem_cache: Dict[Path, Tuple[np.ndarray, np.ndarray, int]] = {}

    def _get_stems(tdir: Path) -> Tuple[np.ndarray, np.ndarray, int]:
        if tdir not in stem_cache:
            voc, sr_v, _ = load_wav_stereo(tdir / "vocals.wav")
            bass, sr_b, _ = load_wav_stereo(tdir / "bass.wav")
            if sr_v != sr_b:
                raise ValueError(f"Stem SR mismatch in {tdir}")
            stem_cache[tdir] = (voc, bass, sr_v)
        return stem_cache[tdir]

    results = []
    for c in report["blind_clips"]:
        pid = c["pair_id"]
        if pid not in pair_dirs:
            continue
        dir_a, dir_b = pair_dirs[pid]
        voc_a, bass_a, sr_a = _get_stems(dir_a)
        voc_b, bass_b, sr_b = _get_stems(dir_b)
        if sr_a != sr_b:
            raise ValueError(f"Pair SR mismatch {pid}: {sr_a} vs {sr_b}")
        m = compute_gt_stem_overlap(
            voc_a,
            voc_b,
            bass_a,
            bass_b,
            sr_a,
            start_a_s=float(c.get("plan_start_a_secs", 0.0)),
            entry_b_s=float(c.get("plan_entry_b_secs", 0.0)),
            fade_s=float(c["fade_secs"]),
            rate_a=float(c.get("plan_outgoing_rate", 1.0)),
            rate_b=float(c.get("plan_incoming_rate", 1.0)),
            incoming_gain=float(c.get("plan_incoming_gain", 1.0)),
            has_bass_swap=bool(c.get("plan_has_bass_swap", False)),
        )
        results.append(
            {
                "pair_id": pid,
                "method": c["method"],
                "fade_secs": c["fade_secs"],
                **m,
            }
        )

    by_method = defaultdict(list)
    for r in results:
        by_method[r["method"]].append(r)

    print("=== Offline MUSDB18-HQ Ground-Truth Stem Clash Audit (Pillar B.2b) ===")
    print(
        f"{'Method':<19} {'N':>3} "
        f"{'GTVocS':>7} {'VocP90':>7} {'Voc%':>6} "
        f"{'GTBasS':>7} {'BasP90':>7} {'Bas%':>6}"
    )
    summary = []
    for m, rows in sorted(by_method.items()):
        avg = lambda k: float(np.mean([r[k] for r in rows]))
        p90 = lambda k: float(np.percentile([r[k] for r in rows], 90))
        print(
            f"{m:<19} {len(rows):>3} "
            f"{avg('gt_vocal_clash_secs'):>7.2f} {p90('gt_vocal_clash_secs'):>7.2f} "
            f"{avg('gt_vocal_clash_ratio')*100:>5.1f}% "
            f"{avg('gt_bass_clash_secs'):>7.2f} {p90('gt_bass_clash_secs'):>7.2f} "
            f"{avg('gt_bass_clash_ratio')*100:>5.1f}%"
        )
        summary.append(
            {
                "method": m,
                "count": len(rows),
                "mean_gt_vocal_clash_secs": avg("gt_vocal_clash_secs"),
                "p90_gt_vocal_clash_secs": p90("gt_vocal_clash_secs"),
                "mean_gt_vocal_clash_ratio": avg("gt_vocal_clash_ratio"),
                "mean_gt_bass_clash_secs": avg("gt_bass_clash_secs"),
                "p90_gt_bass_clash_secs": p90("gt_bass_clash_secs"),
                "mean_gt_bass_clash_ratio": avg("gt_bass_clash_ratio"),
            }
        )

    out_path = args.out or (args.report.parent / "musdb_gt_stem_audit.json")
    out_path.write_text(
        json.dumps({"summary": summary, "per_clip": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved ground-truth stem audit JSON to {out_path}")


# ─── MUSDB18-HQ Zero-Shot Holdout Manifest Builder ───────────────────────────


def cmd_build_musdb_manifest(args: argparse.Namespace) -> None:
    tracks = discover_musdb_tracks(args.musdb_root, args.split)
    if len(tracks) < 2:
        raise SystemExit(f"Need at least 2 MUSDB18-HQ tracks under {args.musdb_root}")

    rng = random.Random(args.seed)
    items = []
    for d in tracks:
        artist = d.name.split(" - ")[0].strip().lower()
        items.append((artist, d))
    rng.shuffle(items)

    used_tracks = set()
    used_artists = set()
    pairs = []
    for i in range(len(items)):
        if len(pairs) >= args.pairs:
            break
        art_a, dir_a = items[i]
        if dir_a in used_tracks:
            continue
        for j in range(i + 1, len(items)):
            art_b, dir_b = items[j]
            if dir_b in used_tracks or art_a == art_b:
                continue
            if art_a in used_artists and art_b in used_artists:
                continue
            used_tracks.add(dir_a)
            used_tracks.add(dir_b)
            used_artists.add(art_a)
            used_artists.add(art_b)
            pid = f"musdb_{len(pairs) + 1:02d}_zeroshot"
            pairs.append(
                {
                    "pair_id": pid,
                    "stratum": "musdb_zeroshot_general",
                    "artist_family": f"{art_a}__to__{art_b}",
                    # Strictly holdout by default to forbid tuning/NKD leakage on MUSDB18-HQ.
                    "split": "holdout",
                    "track_a_path": str((dir_a / "mixture.wav").resolve()),
                    "track_b_path": str((dir_b / "mixture.wav").resolve()),
                }
            )
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": f"musdb18hq_zeroshot_{args.split}_v1",
        "pairs": pairs,
    }
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Built {len(pairs)} artist-disjoint zero-shot MUSDB18-HQ holdout pairs "
        f"(mixture.wav ONLY, stems hidden) -> {args.out}"
    )


# ─── Deterministic Synthetic Self-Test Suite ─────────────────────────────────


def cmd_self_test(_args: argparse.Namespace) -> None:
    print("Running deterministic synthetic verification tests for musdb_physical_audit.py...")
    sr = 48000
    dur = 16.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    # Test 1: Stereo collapse detection (wide context -> mono seam vs clean wide seam)
    sig_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) + 0.15 * np.sin(2.0 * math.pi * 880.0 * t)
    sig_r = 0.25 * np.sin(2.0 * math.pi * 330.0 * t + 0.7) + 0.15 * np.sin(2.0 * math.pi * 1320.0 * t)
    clean_wide = np.stack([sig_l, sig_r], axis=1).astype(np.float32)

    collapsed = clean_wide.copy()
    seam_s, seam_e = int(6.0 * sr), int(10.0 * sr)
    mono_seam = 0.5 * (collapsed[seam_s:seam_e, 0] + collapsed[seam_s:seam_e, 1])
    collapsed[seam_s:seam_e, 0] = mono_seam
    collapsed[seam_s:seam_e, 1] = mono_seam

    m_clean = eval_clip_stereo_dynamics(clean_wide, sr, 6.0, 4.0)
    m_coll = eval_clip_stereo_dynamics(collapsed, sr, 6.0, 4.0)
    assert m_coll["stereo_collapse_drop"] > 0.20, f"Expected stereo collapse drop, got {m_coll}"
    assert m_clean["stereo_collapse_drop"] < 0.02, f"Clean stereo should have ~0 drop, got {m_clean}"
    assert m_coll["excess_ms_width_jump"] > m_clean["excess_ms_width_jump"]

    # Test 2: Dynamic crest-factor squashing detection (impulsive drums -> hard-clipped seam)
    rng = np.random.default_rng(42)
    pulse_env = np.zeros(n, dtype=np.float64)
    for k in range(0, n, sr // 4):
        L = min(sr // 20, n - k)
        pulse_env[k : k + L] = np.exp(-np.arange(L) / (0.01 * sr))
    dyn_base = (0.04 * rng.standard_normal((n, 2)) + 0.65 * pulse_env[:, None] * np.sin(2.0 * math.pi * 120.0 * t)[:, None])
    squashed = dyn_base.copy()
    squashed[seam_s:seam_e] = np.tanh(squashed[seam_s:seam_e] * 12.0) * 0.35
    m_dyn = eval_clip_stereo_dynamics(dyn_base.astype(np.float32), sr, 6.0, 4.0)
    m_sq = eval_clip_stereo_dynamics(squashed.astype(np.float32), sr, 6.0, 4.0)
    assert m_sq["excess_crest_drop_db"] > 4.0, f"Expected crest drop > 4 dB, got {m_sq}"
    assert m_dyn["excess_crest_drop_db"] < 1.0, f"Clean dynamic should have ~0 drop, got {m_dyn}"

    # Test 3: Exact Mann-Whitney U ROC-AUC & PR-AUC (with ties)
    assert abs(roc_auc_exact(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-9
    assert abs(roc_auc_exact(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9
    assert abs(pr_auc_exact(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-9

    # Test 4: Ground-truth stem overlap & bass-swap reduction
    voc_a = np.zeros((n, 2), dtype=np.float32)
    voc_b = np.zeros((n, 2), dtype=np.float32)
    bass_a = np.zeros((n, 2), dtype=np.float32)
    bass_b = np.zeros((n, 2), dtype=np.float32)
    # Vocals active across [6s..10s] in A and [0s..4s] in B -> full overlap
    voc_a[seam_s:seam_e] = 0.2 * np.sin(2.0 * math.pi * 440.0 * t[seam_s:seam_e])[:, None]
    voc_b[: 4 * sr] = 0.2 * np.sin(2.0 * math.pi * 554.0 * t[: 4 * sr])[:, None]
    bass_a[seam_s:seam_e] = 0.3 * np.sin(2.0 * math.pi * 80.0 * t[seam_s:seam_e])[:, None]
    bass_b[: 4 * sr] = 0.3 * np.sin(2.0 * math.pi * 90.0 * t[: 4 * sr])[:, None]

    ov_noswap = compute_gt_stem_overlap(voc_a, voc_b, bass_a, bass_b, sr, 6.0, 0.0, 4.0, has_bass_swap=False)
    ov_swap = compute_gt_stem_overlap(voc_a, voc_b, bass_a, bass_b, sr, 6.0, 0.0, 4.0, has_bass_swap=True)
    assert ov_noswap["gt_vocal_clash_secs"] >= 3.2, f"Expected heavy vocal clash, got {ov_noswap}"
    assert ov_noswap["gt_bass_clash_secs"] >= 3.2, f"Expected heavy bass clash, got {ov_noswap}"
    assert ov_swap["gt_bass_clash_secs"] < 1.2, f"Bass swap should cut bass clash, got {ov_swap}"

    # Test 5: 16-bit WAV round-trip via temp dir
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.wav"
        write_wav_16bit(p, clean_wide[:sr], sr)
        loaded, lsr, is_st = load_wav_stereo(p)
        assert lsr == sr and is_st and loaded.shape == (sr, 2)
        assert float(np.max(np.abs(loaded - clean_wide[:sr]))) < 1e-4

    print("ALL 5 SELF-TESTS PASSED:")
    print(f"  1. Stereo collapse drop: clean={m_clean['stereo_collapse_drop']:.3f} vs collapsed={m_coll['stereo_collapse_drop']:.3f}")
    print(f"  2. Dynamic crest drop:   clean={m_dyn['excess_crest_drop_db']:.2f} dB vs squashed={m_sq['excess_crest_drop_db']:.2f} dB")
    print("  3. Exact Mann-Whitney U ROC-AUC / PR-AUC verified")
    print(
        f"  4. Ground-truth stem clash: no_swap_bass={ov_noswap['gt_bass_clash_secs']:.2f}s "
        f"-> bass_swap={ov_swap['gt_bass_clash_secs']:.2f}s"
    )
    print("  5. Stereo WAV I/O verified")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Independent Physical & MUSDB18-HQ Ground-Truth Audit (Eval v2 Pillar B)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_clips = sub.add_parser("audit-clips", help="Blinded waveform-only stereo & dynamics audit")
    p_clips.add_argument("--report", type=Path, required=True, help="Path to simple_comparison.json")
    p_clips.add_argument("--out", type=Path, default=None)

    p_voc = sub.add_parser("audit-vocals", help="Zero-shot MUSDB18-HQ 0 MB vocal/lead ROC-AUC audit")
    p_voc.add_argument("--musdb-root", type=Path, required=True, help="Path to MUSDB18-HQ root")
    p_voc.add_argument("--split", choices=["test", "train", "all"], default="test")
    p_voc.add_argument(
        "--uuz-bin",
        type=Path,
        default=None,
        help="Override the uuz executable (default searches this workspace, then PATH)",
    )
    p_voc.add_argument("--cache-dir", type=Path, default=None)
    p_voc.add_argument("--max-tracks", type=int, default=0)
    p_voc.add_argument("--out", type=Path, default=None)

    p_stems = sub.add_parser("audit-stems", help="Offline MUSDB18-HQ GT vocal/bass transition overlap")
    p_stems.add_argument("--report", type=Path, required=True, help="Path to simple_comparison.json")
    p_stems.add_argument("--manifest", type=Path, required=True, help="Path to MUSDB manifest JSON")
    p_stems.add_argument("--out", type=Path, default=None)

    p_man = sub.add_parser("build-musdb-manifest", help="Build artist-disjoint holdout MUSDB18-HQ manifest")
    p_man.add_argument("--musdb-root", type=Path, required=True)
    p_man.add_argument("--split", choices=["test", "train", "all"], default="test")
    p_man.add_argument("--pairs", type=int, default=20)
    p_man.add_argument("--seed", type=int, default=20261215)
    p_man.add_argument("--out", type=Path, required=True)

    sub.add_parser("self-test", help="Run synthetic unit verification tests")

    args = ap.parse_args()
    if args.cmd == "audit-clips":
        cmd_audit_clips(args)
    elif args.cmd == "audit-vocals":
        cmd_audit_vocals(args)
    elif args.cmd == "audit-stems":
        cmd_audit_stems(args)
    elif args.cmd == "build-musdb-manifest":
        cmd_build_musdb_manifest(args)
    elif args.cmd == "self-test":
        cmd_self_test(args)


if __name__ == "__main__":
    main()
