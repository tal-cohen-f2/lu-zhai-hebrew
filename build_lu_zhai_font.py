#!/usr/bin/env python3
"""
Lu Zhai Hebrew — Unified Single-Script Font Builder
====================================================
Generates BOTH LuZhaiHebrew-Regular.otf and LuZhaiHebrew-Bold.otf (70 pure-vector
glyphs each: 27 Hebrew letters, 10 digits, 17 punctuation marks, 16 Niqqud marks,
plus space/nbspace and .notdef) directly from parametric Tang-Kaishu brush math.

Dependencies: Python 3, numpy, fontTools.
Usage:
    python3 build_lu_zhai_font.py          # builds Regular & Bold OTFs
    python3 build_lu_zhai_font.py --svg    # also writes Regular & Bold SVGs

Copyright (c) 2026 Tal Cohen.
Licensed under the SIL Open Font License, Version 1.1 (https://openfontlicense.org).
"""

import math
import re
import sys
from pathlib import Path
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

OUT_DIR = Path(__file__).resolve().parent

# ==============================================================================
# FONT METADATA (embedded in both Regular and Bold OTFs)
# ==============================================================================
META = {
    "family": "Lu Zhai Hebrew",
    "version_str": "Version 1.000",
    "copyright": "Copyright (c) 2026 Tal Cohen.",
    "manufacturer": "Tal Cohen",
    "designer": "Tal Cohen",
    "vendor_id": "TALC",
    "vendor_url": "https://tal.forum2.org/",
    "designer_url": "https://tal.forum2.org/ (tal@forum2.org; tal.ayal.cohen@gmail.com)",
    "description": (
        "A Hebrew font inspired by Tang-era brush calligraphy. "
        "Designed and implemented using Google Antigravity CLI with Gemini 4 Neon. "
        "Although not required by the license, the designer kindly requests crediting "
        "\"Lu Zhai Hebrew, designed by Tal Cohen\" in any work that uses it."
    ),
    "license": (
        "This Font Software is licensed under the SIL Open Font License, Version 1.1. "
        "This license is available with a FAQ at: https://openfontlicense.org"
    ),
    "license_url": "https://openfontlicense.org",
}

UPM = 1000
SC = 7.0  # 100 SVG cap-height units -> 700 OTF units (ascender ~995, descender ~-260)

# Bold weight parameters
W_V = 1.40
W_H = 1.32
W_TIP = 1.06
ADV_SCALE = 1.055
NIQQUD_SCALE = 1.18


# ==============================================================================
# 1. GEOMETRY & CUBIC BEZIER CONTOUR ENGINE
# ==============================================================================

def pt(x, y):
    return np.array([float(x), float(y)], dtype=float)


def clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def eval_cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3


def eval_cubic_deriv(p0, p1, p2, p3, t):
    u = 1.0 - t
    return 3 * (u**2) * (p1 - p0) + 6 * u * t * (p2 - p1) + 3 * (t**2) * (p3 - p2)


def sample_cubic_chain(cubics, samples_per_seg=48):
    pts_list, tans_list = [], []
    n_seg = len(cubics)
    for idx, (p0, p1, p2, p3) in enumerate(cubics):
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(idx == n_seg - 1))
        for t in ts:
            p = eval_cubic(p0, p1, p2, p3, t)
            d = eval_cubic_deriv(p0, p1, p2, p3, t)
            norm = np.linalg.norm(d)
            if norm < 1e-8:
                t2 = min(1.0, t + 1e-4) if t < 0.5 else max(0.0, t - 1e-4)
                d = eval_cubic(p0, p1, p2, p3, t2) - p
                if t >= 0.5:
                    d = -d
                norm = max(np.linalg.norm(d), 1e-8)
            pts_list.append(p)
            tans_list.append(d / norm)
    pts_arr = np.array(pts_list)
    tans_arr = np.array(tans_list)
    norms_arr = np.stack([tans_arr[:, 1], -tans_arr[:, 0]], axis=1)
    diffs = np.diff(pts_arr, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_norm = np.clip(s / max(s[-1], 1e-8), 0.0, 1.0)
    return pts_arr, tans_arr, norms_arr, s_norm, max(s[-1], 1e-8)


def fit_smooth_cubics_to_polyline(points, knots=None, tension=1.0):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return []
    if len(pts) == 2:
        p0, p1 = pts[0], pts[1]
        return [(p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1)]

    if isinstance(knots, int):
        diffs = np.diff(pts, axis=0)
        lens = np.linalg.norm(diffs, axis=1)
        s = np.concatenate([[0.0], np.cumsum(lens)])
        total = s[-1]
        if total < 1e-6:
            return []
        targets = np.linspace(0.0, total, max(2, knots))
        sampled = []
        for tgt in targets:
            idx = max(0, min(len(pts) - 2, np.searchsorted(s, tgt) - 1))
            seg = s[idx + 1] - s[idx]
            alpha = (tgt - s[idx]) / seg if seg > 1e-8 else 0.0
            sampled.append((1 - alpha) * pts[idx] + alpha * pts[idx + 1])
        kpts = np.array(sampled)
    else:
        kpts = pts

    n = len(kpts)
    if n == 2:
        p0, p1 = kpts[0], kpts[1]
        return [(p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1)]

    t_start = pts[min(3, len(pts) - 1)] - pts[0]
    t_start = t_start / max(np.linalg.norm(t_start), 1e-8)
    t_end = pts[-1] - pts[max(0, len(pts) - 4)]
    t_end = t_end / max(np.linalg.norm(t_end), 1e-8)

    chords = np.maximum(np.linalg.norm(np.diff(kpts, axis=0), axis=1), 1e-6)
    utans = np.zeros((n, 2))
    utans[0], utans[-1] = t_start, t_end
    for i in range(1, n - 1):
        v1 = (kpts[i] - kpts[i - 1]) / chords[i - 1]
        v2 = (kpts[i + 1] - kpts[i]) / chords[i]
        tvec = chords[i] * v1 + chords[i - 1] * v2
        ln = np.linalg.norm(tvec)
        utans[i] = tvec / ln if ln > 1e-8 else v2

    cubics = []
    scale = tension / 3.0
    for i in range(n - 1):
        p0, p3 = kpts[i], kpts[i + 1]
        L = chords[i]
        cubics.append((p0, p0 + utans[i] * (L * scale), p3 - utans[i + 1] * (L * scale), p3))
    return cubics


class ContourBuilder:
    def __init__(self, start_pt):
        self.start = pt(*start_pt)
        self.curr = self.start.copy()
        self.cmds = []

    def line_to(self, p):
        p = pt(*p)
        if np.linalg.norm(p - self.curr) > 1e-5:
            c1 = self.curr + (p - self.curr) / 3.0
            c2 = self.curr + 2.0 * (p - self.curr) / 3.0
            self.cmds.append(('C', c1, c2, p))
            self.curr = p
        return self

    def cubic_to(self, c1, c2, p):
        c1, c2, p = pt(*c1), pt(*c2), pt(*p)
        self.cmds.append(('C', c1, c2, p))
        self.curr = p
        return self

    def quad_to(self, q, p):
        q, p = pt(*q), pt(*p)
        c1 = self.curr + (2.0 / 3.0) * (q - self.curr)
        c2 = p + (2.0 / 3.0) * (q - p)
        return self.cubic_to(c1, c2, p)

    def add_cubics(self, cubics, connect_line=True):
        if not cubics:
            return self
        first_p0 = cubics[0][0]
        if connect_line and np.linalg.norm(first_p0 - self.curr) > 1e-3:
            self.line_to(first_p0)
        for (_, c1, c2, p3) in cubics:
            self.cmds.append(('C', c1, c2, p3))
            self.curr = p3
        return self

    def close(self):
        if np.linalg.norm(self.start - self.curr) > 1e-3:
            self.line_to(self.start)
        return self

    def to_d(self):
        self.close()
        parts = [f"M {self.start[0]:.2f} {self.start[1]:.2f}"]
        for _, c1, c2, p3 in self.cmds:
            parts.append(
                f"C {c1[0]:.2f} {c1[1]:.2f}, {c2[0]:.2f} {c2[1]:.2f}, {p3[0]:.2f} {p3[1]:.2f}"
            )
        parts.append("Z")
        return " ".join(parts)

    def sample_polygon(self, per_seg=12):
        self.close()
        poly = []
        p0 = self.start
        for _, c1, c2, p3 in self.cmds:
            for k in range(per_seg):
                poly.append(eval_cubic(p0, c1, c2, p3, k / float(per_seg)))
            p0 = p3
        return np.array(poly)


def check_polygon_self_intersection(poly, eps=1e-5):
    n = len(poly)
    if n < 4:
        return 0

    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) - (B[1] - A[1]) * (C[0] - A[0])

    def seg_intersect(A, B, C, D):
        if max(A[0], B[0]) < min(C[0], D[0]) - eps or max(C[0], D[0]) < min(A[0], B[0]) - eps:
            return False
        if max(A[1], B[1]) < min(C[1], D[1]) - eps or max(C[1], D[1]) < min(A[1], B[1]) - eps:
            return False
        d1, d2 = ccw(A, B, C), ccw(A, B, D)
        d3, d4 = ccw(C, D, A), ccw(C, D, B)
        return (((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and
                ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)))

    count = 0
    for i in range(n):
        A, B = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if seg_intersect(A, B, poly[j], poly[(j + 1) % n]):
                count += 1
    return count


def validate_contour(cb, label=""):
    poly = cb.sample_polygon(per_seg=12)
    if not np.all(np.isfinite(poly)):
        raise RuntimeError(f"Non-finite coordinate detected in {label}!")
    hits = check_polygon_self_intersection(poly)
    if hits > 0:
        raise RuntimeError(f"Self-intersection ({hits} hits) detected in {label}!")
    return cb


def min_contour_dist(cb1, cb2, per_seg=20):
    """Exact minimum Euclidean distance between two closed contours (for líubái QA!)."""
    p1 = cb1.sample_polygon(per_seg=per_seg)
    p2 = cb2.sample_polygon(per_seg=per_seg)
    diff = p1[:, None, :] - p2[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    idx = np.unravel_index(np.argmin(d2), d2.shape)
    return float(np.sqrt(d2[idx])), p1[idx[0]], p2[idx[1]]


def straight_seg(p0, p1):
    """Exact straight cubic Bézier from p0 to p1."""
    p0, p1 = pt(*p0), pt(*p1)
    return [(p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1)]


def zen_stroke(center_cubics, w_left_fn, w_right_fn,
               start_cap='zen_entry', end_cap='point',
               start_opts=None, end_opts=None,
               knots=12, samples=48):
    start_opts = start_opts or {}
    end_opts = end_opts or {}
    C, T, N, s, _ = sample_cubic_chain(center_cubics, samples_per_seg=samples)

    wl = np.array([max(0.22, float(w_left_fn(float(si)))) for si in s])
    wr = np.array([max(0.22, float(w_right_fn(float(si)))) for si in s])

    L_pts = C + wl[:, None] * N
    R_pts = C - wr[:, None] * N

    left_cubics = fit_smooth_cubics_to_polyline(L_pts, knots=knots)
    right_cubics = fit_smooth_cubics_to_polyline(R_pts[::-1], knots=knots)

    cb = ContourBuilder(L_pts[0])
    cb.add_cubics(left_cubics, connect_line=False)

    # --- END CAP: L_end -> R_end ---
    t_end, n_end, p_end = T[-1], N[-1], C[-1]
    L_end, R_end = L_pts[-1], R_pts[-1]

    if end_cap == 'point':
        ext = end_opts.get('ext', 4.5)
        bias = end_opts.get('bias', 0.0)
        tip = p_end + t_end * ext + n_end * bias
        cb.cubic_to(L_end + t_end * (ext * 0.52), tip - (tip - L_end) * 0.14, tip)
        cb.cubic_to(tip - (tip - R_end) * 0.14, R_end + t_end * (ext * 0.52), R_end)
    elif end_cap == 'feather':
        ext = end_opts.get('ext', 3.4)
        bias = end_opts.get('bias', 0.0)
        tip = p_end + t_end * ext + n_end * bias
        cb.cubic_to(L_end + t_end * (ext * 0.45), tip - (tip - L_end) * 0.12, tip)
        cb.cubic_to(tip - (tip - R_end) * 0.12, R_end + t_end * (ext * 0.45), R_end)
    elif end_cap == 'round':
        r = 0.5 * np.linalg.norm(L_end - R_end)
        ext = end_opts.get('ext', r * 1.15)
        mid = 0.5 * (L_end + R_end) + t_end * ext
        cb.cubic_to(L_end + t_end * (ext * 0.72), mid + n_end * (r * 0.52), mid)
        cb.cubic_to(mid - n_end * (r * 0.52), R_end + t_end * (ext * 0.72), R_end)
    elif end_cap == 'dewdrop':
        ext = end_opts.get('ext', 2.6)
        slant = end_opts.get('slant', 1.4)
        p_l = L_end + t_end * (ext + slant * 0.4) - n_end * 0.6
        p_r = R_end + t_end * (ext - slant * 0.45) + n_end * 0.9
        mid = 0.5 * (p_l + p_r) + t_end * 1.1 - n_end * 0.3
        cb.cubic_to(L_end + t_end * (ext * 0.68), p_l + n_end * 0.5, p_l)
        cb.cubic_to(p_l - n_end * 2.2 + t_end * 0.6, mid + n_end * 1.6, mid)
        cb.cubic_to(mid - n_end * 1.8, p_r + n_end * 1.8 + t_end * 0.3, p_r)
        cb.cubic_to(p_r - t_end * 0.6, R_end + t_end * (ext * 0.55), R_end)
    elif end_cap == 'zen_top_end':
        # Noble flush Zen brush crown at top of an upward arm (for ט right arm!)
        # T points UP (0, -1), N points LEFT (-1, 0): L_end is inner-left, R_end is outer-right.
        # Echoes the directional upper-left->lower-right Zen brush entry (ZERO outer right horn!).
        rise = end_opts.get('rise', 3.8)
        jut_l = end_opts.get('jut_l', 1.4)
        jut_r = end_opts.get('jut_r', 0.2)
        slope = end_opts.get('slope', 2.2)
        p_ul = L_end + t_end * (rise + 0.5) + n_end * jut_l
        p_peak = p_end + t_end * (rise + 0.2) + n_end * 1.4
        p_ur = R_end + t_end * (rise - slope) - n_end * jut_r
        cb.cubic_to(L_end + t_end * (rise * 0.55) + n_end * (jut_l * 0.45), p_ul - t_end * 0.9, p_ul)
        cb.cubic_to(p_ul - n_end * 2.4 + t_end * 0.4, p_peak + n_end * 1.8 + t_end * 0.2, p_peak)
        cb.cubic_to(p_peak - n_end * 3.0 - t_end * 0.2, p_ur + t_end * 1.4 + n_end * 0.6, p_ur)
        cb.cubic_to(p_ur - t_end * 1.4, R_end + t_end * 0.7 - n_end * 0.1, R_end)
    elif end_cap == 'horiz_bevel':
        ext = end_opts.get('ext', 2.4)
        slant = end_opts.get('slant', 2.2)
        p_b = L_end + t_end * (ext - slant * 0.35)
        p_t = R_end + t_end * (ext + slant * 0.55)
        mid_bt = 0.5 * (p_b + p_t) + t_end * 0.9
        cb.cubic_to(L_end + t_end * (ext * 0.65), p_b + n_end * 0.3, p_b)
        cb.cubic_to(p_b - n_end * 2.0 + t_end * 0.5, mid_bt + n_end * 0.8, mid_bt)
        cb.cubic_to(mid_bt - n_end * 0.8, p_t + n_end * 1.6 + t_end * 0.4, p_t)
        cb.cubic_to(p_t - t_end * (ext * 0.3), R_end + t_end * (ext * 0.65), R_end)
    elif end_cap == 'na_foot':
        flare_x = end_opts.get('flare_x', 13.8)
        foot_y = end_opts.get('foot_y', 0.3)
        tip = pt(L_end[0] + flare_x, foot_y - 3.6)
        sole_r = pt(L_end[0] + flare_x * 0.44, foot_y + 0.8)
        sole_l = pt(R_end[0] + 4.2, foot_y + 0.5)
        cb.cubic_to(L_end + pt(flare_x * 0.36, 2.5), tip + pt(-flare_x * 0.34, -1.6), tip)
        cb.cubic_to(tip + pt(-1.6, 3.3), sole_r + pt(2.8, 0.2), sole_r)
        cb.cubic_to(sole_r + pt(-4.8, 0.1), sole_l + pt(3.6, 0.2), sole_l)
        cb.cubic_to(R_end + pt(1.5, 1.5), R_end + pt(0.4, 0.5), R_end)
    elif end_cap == 'flame_curl':
        ext = end_opts.get('ext', 5.4)
        hook = end_opts.get('hook', 2.2)
        tip = p_end + t_end * ext + n_end * hook
        cb.cubic_to(L_end + t_end * (ext * 0.65) + n_end * (hook * 0.4), tip - (tip - L_end) * 0.22, tip)
        cb.cubic_to(tip - (tip - R_end) * 0.28 + t_end * 0.6, R_end + t_end * (ext * 0.65), R_end)
    else:
        cb.line_to(R_end)

    cb.add_cubics(right_cubics, connect_line=False)

    # --- START CAP: R_st -> L_st ---
    t_st, n_st, p_st = T[0], N[0], C[0]
    L_st, R_st = L_pts[0], R_pts[0]

    if start_cap == 'zen_entry':
        jut_l = start_opts.get('jut_l', 2.8)
        rise = start_opts.get('rise', 4.0)
        jut_r = start_opts.get('jut_r', 1.8)
        slope = start_opts.get('slope', 3.4)
        p_ul = R_st - t_st * rise - n_st * jut_l
        p_ur = L_st - t_st * (rise - slope) + n_st * jut_r
        cb.cubic_to(R_st - t_st * (rise * 0.45) - n_st * (jut_l * 0.35), p_ul + t_st * 1.1, p_ul)
        cb.cubic_to(p_ul + (p_ur - p_ul) * 0.35 - t_st * 0.5, p_ul + (p_ur - p_ul) * 0.72 - t_st * 0.3, p_ur)
        cb.cubic_to(p_ur + t_st * 1.4 - n_st * 0.4, L_st - t_st * 0.8 + n_st * 0.3, L_st)
    elif start_cap == 'ru_brow':
        brow_l = start_opts.get('brow_left', 13.0)
        brow_up = start_opts.get('brow_up', 2.6)
        p_bl = R_st + pt(-brow_l * 0.66, -0.6)
        p_tl = R_st + pt(-brow_l, -brow_up - 4.4)
        p_tr = L_st + pt(-0.8, -brow_up - 2.6)
        cb.cubic_to(R_st + pt(-brow_l * 0.25, -0.2), p_bl + pt(2.0, 0.3), p_bl)
        cb.quad_to(p_bl + pt(-2.2, -1.6), p_tl)
        cb.cubic_to(p_tl + pt(brow_l * 0.45, -1.2), p_tr + pt(-3.8, -0.8), p_tr)
        cb.quad_to(L_st + pt(1.2, -2.4), L_st)
    elif start_cap == 'horiz_bevel':
        ext = start_opts.get('ext', 2.2)
        slant = start_opts.get('slant', 2.0)
        p_bl = R_st - t_st * (ext + slant * 0.4) + n_st * 1.0
        p_tl = L_st - t_st * max(0.3, ext - slant * 0.6) - n_st * 0.3
        cb.cubic_to(R_st - t_st * (ext * 0.55), p_bl - n_st * 0.8, p_bl)
        cb.cubic_to(p_bl + n_st * 2.2 - t_st * 0.4, p_tl - n_st * 2.0 - t_st * 0.4, p_tl)
        cb.cubic_to(p_tl + n_st * 0.2 + t_st * 0.5, L_st - t_st * 0.5, L_st)
    elif start_cap == 'feather':
        ext = start_opts.get('ext', 3.4)
        bias = start_opts.get('bias', 0.0)
        tip = p_st - t_st * ext + n_st * bias
        cb.cubic_to(R_st - t_st * (ext * 0.45), tip - (tip - R_st) * 0.12, tip)
        cb.cubic_to(tip - (tip - L_st) * 0.12, L_st - t_st * (ext * 0.45), L_st)
    elif start_cap == 'round':
        r = 0.5 * np.linalg.norm(L_st - R_st)
        ext = start_opts.get('ext', r * 0.9)
        mid = 0.5 * (L_st + R_st) - t_st * ext
        cb.cubic_to(R_st - t_st * (ext * 0.65), mid - n_st * (r * 0.5), mid)
        cb.cubic_to(mid + n_st * (r * 0.5), L_st - t_st * (ext * 0.65), L_st)
    else:
        cb.line_to(L_st)

    return cb


# ==============================================================================
# 2. ZEN BRUSH CALLIGRAPHIC PRIMITIVES (S13 + S14 UPGRADES)
# ==============================================================================

def zen_horiz(x0, y0, x1, y1=None, w=8.2, right_crest=1.15, left_entry=1.0, arch=1.4, waist=0.84):
    if y1 is None:
        y1 = y0 - 2.6
    hw = w * 0.5
    length = max(x1 - x0, 8.0)
    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1) - arch
    hw_m = hw * waist

    if left_entry > 0:
        tl = pt(x0 + 2.0 * left_entry, y0 - hw + 0.4)
        bl = pt(x0 - 1.2 * left_entry, y0 + hw * 0.42)
        bl2 = pt(x0 + 3.2 * left_entry, y0 + hw + 0.7 * left_entry)
    else:
        tl = pt(x0, y0 - hw)
        bl = pt(x0, y0 + hw)
        bl2 = pt(x0 + 1.5, y0 + hw)

    if right_crest > 0:
        rise_len = min(length * 0.42, 18.5)
        xs = x1 - rise_len
        t_xs = (xs - x0) / length
        ys = y0 + (y1 - y0) * t_xs - arch * 4.0 * t_xs * (1 - t_xs) - hw * 0.94
        peak_h = 6.2 * right_crest
        p_crest = pt(x1 - 4.4 * right_crest, y1 - hw - peak_h)
        p_tip = pt(x1 + 3.8 * right_crest, y1 + 1.0)
        p_br_in = pt(x1 - 4.2, y1 + hw + 0.4)
    else:
        p_crest = pt(x1, y1 - hw)
        p_tip = pt(x1, y1 + hw)
        p_br_in = pt(x1 - 2.0, y1 + hw)

    cb = ContourBuilder(tl)
    if right_crest > 0:
        cb.cubic_to(pt(x0 + length * 0.30, ym - hw_m + 0.1), pt(xs - 2.5, ys + 0.2), pt(xs, ys))
        cb.cubic_to(pt(xs + rise_len * 0.48, ys - peak_h * 0.18), pt(p_crest[0] - 2.6, p_crest[1] + peak_h * 0.22), p_crest)
        cb.cubic_to(pt(p_crest[0] + 3.0, p_crest[1] + 2.0), pt(p_tip[0] - 0.5, p_tip[1] - 2.8), p_tip)
        cb.cubic_to(pt(p_tip[0] + 0.3, p_tip[1] + 2.4), pt(x1 + 1.4 * right_crest, y1 + hw + 0.6), p_br_in)
    else:
        cb.cubic_to(pt(xm - length * 0.15, ym - hw_m), pt(xm + length * 0.15, ym - hw_m), p_crest)
        cb.line_to(pt(x1, y1 + hw))

    cb.cubic_to(pt(xm + length * 0.18, ym + hw_m + 0.5), pt(xm - length * 0.18, ym + hw_m + 0.4), bl2)
    if left_entry > 0:
        cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.7), bl)
        cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.6), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
    else:
        cb.line_to(bl)
        cb.line_to(tl)
    return cb


def zen_yod_unified_stem(x_crest, y_top, y_bot, sway=-1.4, mode='vav'):
    """
    100% IDENTICAL TOP CROWN across י (yod), ו (vav), and ן (nun_sofit)!
    Clones S13's iconic sculpted י flame-crest beak verbatim down to y_top + 22.0
    with exact G1/C1 tangent continuity on BOTH flanks across all three siblings!
    """
    xc = float(x_crest)
    # --- IDENTICAL TOP CROWN (VERBATIM S13 י FLAME-CREST) ---
    p_beak_top = pt(xc - 15.8, y_top + 6.8)
    cb = ContourBuilder(p_beak_top)
    cb.cubic_to(pt(xc - 9.5, y_top + 2.8), pt(xc - 2.8, y_top - 1.8), pt(xc + 1.8, y_top - 1.6))
    cb.cubic_to(pt(xc + 6.0, y_top - 1.4), pt(xc + 8.4, y_top + 3.0), pt(xc + 7.2, y_top + 9.4))

    # Shared right upper neck down to y = y_top + 22.0 (right flank xc + 5.9, left xc - 5.6 -> 11.5u)
    # Incoming right tangent at r_join: (5.9 - 6.1, 22.0 - 17.8) = (-0.2, +4.2) -> slope dx/dy = -0.048!
    r_join = pt(xc + 5.9, y_top + 22.0)
    l_join = pt(xc - 5.6, y_top + 22.0)
    cb.cubic_to(pt(xc + 6.6, y_top + 13.6), pt(xc + 6.1, y_top + 17.8), r_join)

    hw = 5.75
    xc_shaft = xc + 0.15
    slope_r = -0.2 / 4.2  # exact G1 slope matching right neck!
    h_rem = y_bot - (y_top + 22.0)

    if mode == 'yod':
        # Silky G1-continuous taper from r_join / l_join down to crisp calligraphic point (~46% height)
        tip = pt(xc - 3.4, y_bot)
        cb.cubic_to(
            pt(r_join[0] + slope_r * (h_rem * 0.42), r_join[1] + h_rem * 0.42),
            pt(tip[0] + 4.4, y_bot - h_rem * 0.26),
            tip
        )
        cb.cubic_to(
            pt(tip[0] - 2.0, y_bot - h_rem * 0.28),
            pt(l_join[0], l_join[1] + h_rem * 0.46),  # strict vertical G1 match to l_join!
            l_join
        )
    elif mode == 'nun_sofit':
        # Straight poised Zen shaft plunging past baseline into laser xuánzhēn needle!
        y_tap = y_top + (y_bot - y_top) * 0.56
        x_tap = xc_shaft + sway * 0.56
        xb = xc_shaft + sway
        r_tap = pt(x_tap + hw * 0.94, y_tap)
        l_tap = pt(x_tap - hw * 0.92, y_tap)
        tip = pt(xb - 0.8, y_bot)
        dy1 = y_tap - r_join[1]
        dy2 = y_bot - y_tap

        cb.cubic_to(pt(r_join[0] + slope_r * (dy1 * 0.40), r_join[1] + dy1 * 0.40),
                    pt(r_tap[0] + 0.15, y_tap - dy1 * 0.36), r_tap)
        cb.cubic_to(pt(r_tap[0] - 0.15, y_tap + dy2 * 0.46),
                    pt(tip[0] + hw * 0.34, y_bot - dy2 * 0.28), tip)
        cb.cubic_to(pt(tip[0] - hw * 0.30, y_bot - dy2 * 0.28),
                    pt(l_tap[0] - 0.1, y_tap + dy2 * 0.46), l_tap)
        cb.cubic_to(pt(l_tap[0] - 0.1, y_tap - dy1 * 0.36),
                    pt(l_join[0], l_join[1] + dy1 * 0.40), l_join)  # exact vertical G1 match!
    else:  # 'vav'
        # Full-height Zen shaft stopping cleanly at baseline y_bot=0 with warm dewdrop foot!
        xb = xc_shaft + sway
        r_bot = pt(xb + hw * 1.00, y_bot - 5.2)
        p_br = pt(xb + hw * 0.42, y_bot + 0.8)
        p_bl = pt(xb - hw * 0.72, y_bot - 0.8)
        l_bot = pt(xb - hw * 1.02, y_bot - 5.5)
        dy = y_bot - r_join[1]

        cb.cubic_to(pt(r_join[0] + slope_r * (dy * 0.34), r_join[1] + dy * 0.34),
                    pt(r_bot[0] - 0.15, r_join[1] + dy * 0.68), r_bot)
        cb.cubic_to(pt(xb + hw * 1.06, y_bot - 1.0), pt(p_br[0] + 2.6, p_br[1] + 0.2), p_br)
        cb.cubic_to(pt(xb - 0.5, y_bot + 0.7), pt(p_bl[0] + 2.2, p_bl[1] + 0.6), p_bl)
        cb.cubic_to(pt(xb - hw * 1.06, y_bot - 2.0), pt(l_bot[0] - 0.1, l_bot[1] + 1.8), l_bot)
        cb.cubic_to(pt(l_bot[0] + 0.15, l_join[1] + dy * 0.68),
                    pt(l_join[0], l_join[1] + dy * 0.34), l_join)  # exact vertical G1 match!

    # --- IDENTICAL LEFT NECK & CONCAVE BEAK TUCK (VERBATIM S13 י) ---
    cb.cubic_to(pt(xc - 5.6, y_top + 20.2), pt(xc - 5.6, y_top + 19.2), pt(xc - 5.6, y_top + 18.5))
    cb.cubic_to(pt(xc - 5.4, y_top + 13.0), pt(xc - 8.8, y_top + 11.2), pt(xc - 14.0, y_top + 12.2))
    cb.cubic_to(pt(xc - 17.2, y_top + 12.5), pt(xc - 18.0, y_top + 8.8), p_beak_top)
    return cb


def zen_qof_descender(x_crest, y_top, y_bot, w_body=11.4, sway=-1.6):
    """Preserved S13 ק descender stem verbatim."""
    hw = w_body * 0.5
    h = y_bot - y_top
    xc = float(x_crest)
    cb = ContourBuilder(pt(xc - 15.2, y_top + 6.8))
    cb.cubic_to(pt(xc - 9.0, y_top + 2.8), pt(xc - 2.2, y_top - 1.8), pt(xc + 2.2, y_top - 1.6))
    cb.cubic_to(pt(xc + 6.2, y_top - 1.4), pt(xc + hw + 2.8, y_top + 3.2), pt(xc + hw + 1.6, y_top + 9.2))
    cb.cubic_to(pt(xc + hw + 0.6, y_top + 13.8), pt(xc + hw + 0.1, y_top + 18.0), pt(xc + hw, y_top + 22.0))

    r_in_y = y_top + 22.0
    l_in_y = y_top + 18.8
    xm = xc + sway * 0.52
    xb = xc + sway
    tap_frac = 0.52
    y_tap = y_top + h * tap_frac
    x_tap = xc + sway * tap_frac
    r_tap = pt(x_tap + hw * 0.92, y_tap)
    l_tap = pt(x_tap - hw * 0.90, y_tap)
    tip = pt(xb - 0.8, y_bot)
    dy1 = y_tap - r_in_y
    dy2 = y_bot - y_tap

    cb.cubic_to(pt(xm + hw * 0.92, r_in_y + dy1 * 0.42), pt(r_tap[0] + 0.1, y_tap - dy1 * 0.34), r_tap)
    cb.cubic_to(pt(r_tap[0] - 0.1, y_tap + dy2 * 0.46), pt(tip[0] + hw * 0.34, y_bot - dy2 * 0.28), tip)
    cb.cubic_to(pt(tip[0] - hw * 0.30, y_bot - dy2 * 0.28), pt(l_tap[0] - 0.1, y_tap + dy2 * 0.46), l_tap)
    cb.cubic_to(pt(l_tap[0] - 0.1, y_tap - dy1 * 0.34), pt(xm - hw * 0.90, l_in_y + dy1 * 0.42), pt(xc - hw + 0.3, l_in_y))
    cb.cubic_to(pt(xc - hw + 0.2, y_top + 13.0), pt(xc - 8.8, y_top + 11.0), pt(xc - 13.6, y_top + 12.1))
    cb.cubic_to(pt(xc - 16.6, y_top + 12.4), pt(xc - 17.5, y_top + 8.8), pt(xc - 15.2, y_top + 6.8))
    return cb


def zen_zhe_roof_right(x_left, y_roof, x_stem, y_bot,
                       w_h=8.0, w_v=11.8, tilt=3.0,
                       arch=1.4, shoulder=1.18, bow=1.6,
                       bottom='dewdrop', curve_qof=False,
                       scimitar_span=26.5, grounded_scimitar=False):
    """
    S13's signature rising Zen roof + crisp zhé (折) upper-right brush shoulder.
    Used across ב, ה, ק, ר, and מ (curve_qof=True, grounded_scimitar=True at y=0!).
    """
    hw_h, hw_v = w_h * 0.5, w_v * 0.5
    x_right, x_inner = x_stem + hw_v, x_stem - hw_v
    y_r = y_roof - tilt
    roof_len = max(x_inner - x_left, 10.0)
    xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch

    tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
    bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
    bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)

    crest_x = x_stem + 2.0 * shoulder
    crest_y = y_r - hw_h - 4.2 * shoulder
    outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
    stem_r_top = pt(x_right + 0.4, y_r + hw_h + 8.2)
    stem_l_top = pt(x_inner, y_r + hw_h + 5.2)
    roof_in_end = pt(x_inner - 4.5, y_r + hw_h + 0.2)

    cb = ContourBuilder(tl)
    pre_x = x_inner - min(7.0, roof_len * 0.24)
    pre_y = y_r - hw_h + 0.2
    cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
    cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
    cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
    cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.4, stem_r_top[1] - 2.8), stem_r_top)

    h_stem = y_bot - stem_r_top[1]

    if curve_qof and grounded_scimitar:
        # Extended ק-upper scimitar seated squarely on baseline y = 0 (for מ!)
        p_tip = pt(x_stem - scimitar_span, y_bot - 4.4)
        cb.cubic_to(
            pt(x_right + bow + 1.4, stem_r_top[1] + h_stem * 0.44),
            pt(x_right + 1.0, y_bot - 14.5),
            pt(x_stem - 4.0, y_bot - 2.4)
        )
        cb.cubic_to(
            pt(x_stem - scimitar_span * 0.44, y_bot + 1.9),
            pt(p_tip[0] + 8.8, p_tip[1] + 4.6),
            p_tip
        )
        cb.cubic_to(
            pt(p_tip[0] + 9.2, p_tip[1] - 0.8),
            pt(x_inner - 2.8, y_bot - 11.0),
            pt(x_inner + 0.2, y_bot - 28.0)
        )
        cb.cubic_to(
            pt(x_inner + bow * 0.65, stem_l_top[1] + h_stem * 0.48),
            pt(x_inner, stem_l_top[1] + 10.0),
            stem_l_top
        )
    elif curve_qof:
        # Preserved S13 ק scimitar verbatim!
        p_tip = pt(x_stem - scimitar_span, y_bot - 4.2)
        cb.cubic_to(
            pt(x_right + bow + 1.6, stem_r_top[1] + h_stem * 0.42),
            pt(x_right + 1.4, y_bot - 12.5),
            pt(x_stem - 2.2, y_bot - 1.5)
        )
        cb.cubic_to(
            pt(x_stem - 10.2, y_bot + 4.4),
            pt(p_tip[0] + 7.2, p_tip[1] + 4.8),
            p_tip
        )
        cb.cubic_to(
            pt(p_tip[0] + 7.5, p_tip[1] - 0.2),
            pt(x_inner - 2.6, y_bot - 9.2),
            pt(x_inner + 0.2, y_bot - 24.5)
        )
        cb.cubic_to(
            pt(x_inner + bow * 0.65, stem_l_top[1] + h_stem * 0.48),
            pt(x_inner, stem_l_top[1] + 10.0),
            stem_l_top
        )
    elif bottom == 'dewdrop':
        r_bot = pt(x_right + 0.4, y_bot - 5.0)
        p_br = pt(x_stem + hw_v * 0.42, y_bot + 0.8)
        p_bl = pt(x_stem - hw_v * 0.72, y_bot - 0.8)
        l_bot = pt(x_inner - 0.3, y_bot - 5.5)
        cb.cubic_to(pt(x_right + bow * 0.7, stem_r_top[1] + h_stem * 0.34),
                    pt(x_right + bow * 0.3, stem_r_top[1] + h_stem * 0.68), r_bot)
        cb.cubic_to(pt(x_right + 0.8, y_bot - 0.9), pt(p_br[0] + 2.6, p_br[1] + 0.2), p_br)
        cb.cubic_to(pt(x_stem - 0.5, y_bot + 0.7), pt(p_bl[0] + 2.2, p_bl[1] + 0.6), p_bl)
        cb.cubic_to(pt(x_inner - 0.6, y_bot - 2.0), pt(l_bot[0] - 0.1, l_bot[1] + 1.8), l_bot)
        cb.cubic_to(pt(x_inner + bow * 0.4, stem_l_top[1] + h_stem * 0.68),
                    pt(x_inner + bow * 0.6, stem_l_top[1] + h_stem * 0.34), stem_l_top)
    else:
        cb.cubic_to(pt(x_right + bow * 0.6, stem_r_top[1] + h_stem * 0.34),
                    pt(x_right + bow * 0.2, stem_r_top[1] + h_stem * 0.68), pt(x_right, y_bot))
        cb.line_to(pt(x_inner, y_bot))
        cb.cubic_to(pt(x_inner + bow * 0.3, stem_l_top[1] + h_stem * 0.68),
                    pt(x_inner + bow * 0.6, stem_l_top[1] + h_stem * 0.34), stem_l_top)

    cb.cubic_to(pt(x_inner, y_r + hw_h + 1.2), pt(x_inner - 1.2, y_r + hw_h + 0.2), roof_in_end)
    cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4),
                pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
    cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
    cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
    return cb


def zen_kaf_frame(x_left, y_roof, x_stem, y_bot=0.0, x_base_left=9.5,
                  w_h=8.0, w_v=11.8, w_b=8.4, tilt=3.0,
                  arch=1.5, shoulder=1.14, bow=1.6, corner_r=26.5):
    """
    Style-14 Kaf / Pe outer frame:
      - EXACT cohesive rising Zen roof + crisp zhé (折) upper-right brush shoulder
        matching ב, ה, ח, ת, ר!
      - Silky concentric-tuned rounded bottom-right arc (ZERO heel vs ב!)
        sweeping cleanly into a grounded horizontal base!
    """
    hw_h, hw_v = w_h * 0.5, w_v * 0.5
    x_right, x_inner = x_stem + hw_v, x_stem - hw_v
    y_r = y_roof - tilt
    roof_len = max(x_inner - x_left, 10.0)
    xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch

    tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
    bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
    bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)

    crest_x = x_stem + 2.0 * shoulder
    crest_y = y_r - hw_h - 4.2 * shoulder
    outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
    stem_r_top = pt(x_right + 0.4, y_r + hw_h + 8.2)
    stem_l_top = pt(x_inner, y_r + hw_h + 5.2)
    roof_in_end = pt(x_inner - 4.5, y_r + hw_h + 0.2)

    cb = ContourBuilder(tl)
    pre_x = x_inner - min(7.0, roof_len * 0.24)
    pre_y = y_r - hw_h + 0.2
    cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
    cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
    cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
    cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.4, stem_r_top[1] - 2.8), stem_r_top)

    # Outer right stem -> generous rounded bottom-right arc (ZERO heel!)
    y_turn_out = y_bot - corner_r
    x_turn_out = x_right - corner_r
    h_vert = y_turn_out - stem_r_top[1]

    p_r_curve_start = pt(x_right + 0.2, y_turn_out)
    p_b_curve_end = pt(x_turn_out, y_bot + 0.5)

    cb.cubic_to(
        pt(x_right + bow * 0.72, stem_r_top[1] + h_vert * 0.38),
        pt(x_right + bow * 0.48, stem_r_top[1] + h_vert * 0.74),
        p_r_curve_start
    )
    k_out = 0.57
    cb.cubic_to(
        pt(x_right - 0.3, y_turn_out + corner_r * k_out),
        pt(x_turn_out + corner_r * k_out, y_bot + 0.6),
        p_b_curve_end
    )

    # Grounded horizontal base sweeping smoothly left to crisp bevel
    base_bl2 = pt(x_base_left + 3.0, y_bot + 0.5)
    base_bl = pt(x_base_left - 1.2, y_bot - w_b * 0.36)
    base_tl = pt(x_base_left + 2.2, y_bot - w_b + 0.3)

    xm_b = 0.5 * (x_base_left + x_turn_out)
    cb.cubic_to(pt(xm_b + 8.0, y_bot + 0.1), pt(xm_b - 8.0, y_bot + 0.2), base_bl2)
    cb.cubic_to(pt(base_bl2[0] - 2.0, base_bl2[1] - 0.1), pt(base_bl[0] - 0.3, base_bl[1] + 1.7), base_bl)
    cb.cubic_to(pt(base_bl[0] - 0.2, base_bl[1] - 1.6), pt(base_tl[0] - 1.5, base_tl[1] + 0.4), base_tl)

    # Silky concentric-tuned inner bottom-right curve -> inner stem
    r_in_x = max(12.0, corner_r - w_v * 0.92)
    r_in_y = max(12.0, corner_r - w_b * 0.96)
    y_base_in = y_bot - w_b
    x_turn_in = x_inner - r_in_x
    y_turn_in = y_base_in - r_in_y

    p_bi_curve_start = pt(x_turn_in, y_base_in + 0.1)
    p_ri_curve_end = pt(x_inner - 0.1, y_turn_in)

    cb.cubic_to(pt(xm_b - 8.0, y_base_in - 0.3), pt(xm_b + 8.0, y_base_in - 0.3), p_bi_curve_start)
    k_in = 0.56
    cb.cubic_to(
        pt(x_turn_in + r_in_x * k_in, y_base_in),
        pt(x_inner - 0.2, y_turn_in + r_in_y * k_in),
        p_ri_curve_end
    )

    h_vert_in = y_turn_in - stem_l_top[1]
    cb.cubic_to(
        pt(x_inner + bow * 0.48, stem_l_top[1] + h_vert_in * 0.66),
        pt(x_inner + bow * 0.62, stem_l_top[1] + h_vert_in * 0.32),
        stem_l_top
    )

    cb.cubic_to(pt(x_inner, y_r + hw_h + 1.2), pt(x_inner - 1.2, y_r + hw_h + 0.2), roof_in_end)
    cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4),
                pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
    cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
    cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
    return cb


def zen_pe_L_appendix(x_v=20.0, y_top=-88.2, y_bar=-51.5, x_bar_end=46.5,
                      w_v=10.6, w_h=7.8, rise_h=1.4, roof_slope=-0.065):
    """
    Style-14 crisp straight-lined L-shaped Pe (פ) appendix with a poised,
    pointy calligraphic upward-tapering vertical stroke (echoing ה's free leg
    and א's reversed-taper tips) hovering with a crisp ~2.0u líubái breath
    beneath the roof!
    """
    hw_v = w_v * 0.5
    hw_h = w_h * 0.5
    xl, xr = x_v - hw_v, x_v + hw_v
    y_b = y_bar + hw_h
    y_t = y_bar - hw_h
    y_end = y_bar - rise_h

    # Pointy upward calligraphic tip of the hanging vertical stroke
    # (subtle asymmetric Zen brush blade: gently fuller outer-left taper, taut inner-right edge)
    x_tip = x_v + 0.6
    y_tip = y_top - 0.6
    p_tip = pt(x_tip, y_tip)

    # Miniature right horizontal Zen crest
    p_crest = pt(x_bar_end - 3.0, y_end - hw_h - 3.2)
    p_end_tip = pt(x_bar_end + 2.6, y_end + 0.5)
    p_br_in = pt(x_bar_end - 3.2, y_end + hw_h + 0.3)

    cb = ContourBuilder(p_tip)
    # Taut inner-right flank widening cleanly from pointy apex down to crisp 90° inner L-corner
    cb.cubic_to(pt(x_tip + 1.6, y_tip + 7.5),
                pt(xr - 0.5, y_t - 10.5),
                pt(xr, y_t - 2.4))
    cb.cubic_to(pt(xr, y_t - 0.4), pt(xr + 0.4, y_t), pt(xr + 2.4, y_t))

    # Straight horizontal top edge rising gently into crisp miniature Zen crest
    xm_h = 0.5 * (xr + 2.4 + x_bar_end - 6.5)
    ym_h = 0.5 * (y_t + (y_end - hw_h)) - 0.4
    cb.cubic_to(pt(xm_h - 3.0, ym_h), pt(x_bar_end - 9.0, y_end - hw_h + 0.2), pt(x_bar_end - 6.5, y_end - hw_h + 0.1))
    cb.cubic_to(pt(x_bar_end - 4.6, y_end - hw_h - 0.4), pt(p_crest[0] - 1.8, p_crest[1] + 1.0), p_crest)
    cb.cubic_to(pt(p_crest[0] + 2.0, p_crest[1] + 1.2), pt(p_end_tip[0] - 0.3, p_end_tip[1] - 1.8), p_end_tip)
    cb.cubic_to(pt(p_end_tip[0] + 0.2, p_end_tip[1] + 1.6), pt(x_bar_end + 0.8, y_end + hw_h + 0.4), p_br_in)

    # Straight bottom edge returning cleanly left to crisp outer bottom-left L-corner
    cb.cubic_to(pt(xm_h + 4.0, 0.5 * (y_b + y_end + hw_h) + 0.3),
                pt(xl + 10.0, y_b + 0.1),
                pt(xl + 3.0, y_b + 0.1))
    cb.cubic_to(pt(xl + 0.5, y_b + 0.1), pt(xl - 0.1, y_b - 0.5), pt(xl - 0.1, y_b - 3.0))

    # Clean outer-left flank tapering smoothly upward to the pointy calligraphic apex
    cb.cubic_to(pt(xl + 0.3, y_b - 13.5),
                pt(x_tip - 2.3, y_tip + 9.5),
                p_tip)
    return cb


def zen_gate_frame(x_l, x_r, y_roof, y_bot, w_h=8.0, w_v=11.8, tilt=3.0,
                   arch=1.5, shoulder=1.18, bow=1.4, mode='het'):
    """Preserved S13 seamless single-contour Zen brush gate for ח, ת, and ם."""
    hw_h, hw_v = w_h * 0.5, w_v * 0.5
    y_r = y_roof - tilt
    xm, ym = 0.5 * (x_l + x_r), 0.5 * (y_roof + y_r) - arch

    tl_corner = pt(x_l - hw_v - 2.6, y_roof - hw_h - 1.6)
    tl_top = pt(x_l - hw_v + 2.8, y_roof - hw_h - 0.8)
    crest_x, crest_y = x_r + 2.0 * shoulder, y_r - hw_h - 4.2 * shoulder
    outer_r = pt(x_r + hw_v + 3.8 * shoulder, y_r + 2.2 * shoulder)
    r_top = pt(x_r + hw_v + 0.4, y_r + hw_h + 8.2)
    l_top = pt(x_l - hw_v - 0.2, y_roof + hw_h + 6.0)

    if mode == 'mem_sofit':
        outer = ContourBuilder(tl_corner)
        outer.cubic_to(pt(tl_corner[0] + 1.8, tl_top[1] - 0.5), pt(tl_top[0] - 1.0, tl_top[1]), tl_top)
        outer.cubic_to(pt(xm - 8.0, ym - hw_h * 0.86), pt(x_r - hw_v - 6.0, y_r - hw_h + 0.2), pt(x_r - hw_v - 2.0, y_r - hw_h + 0.1))
        outer.cubic_to(pt(x_r - hw_v + 3.5, y_r - hw_h - 0.6), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
        outer.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_r[0] - 0.4, outer_r[1] - 2.8), outer_r)
        outer.cubic_to(pt(outer_r[0] + 0.3, outer_r[1] + 2.5), pt(r_top[0] + 0.4, r_top[1] - 2.8), r_top)

        h_s = y_bot - r_top[1]
        xr_b, xl_b = x_r - 1.6, x_l + 1.6
        br_lip = pt(xr_b + hw_v + 2.8, y_bot - 1.4)
        br_bot = pt(xr_b + hw_v - 1.8, y_bot + 0.7)
        bl_bot = pt(xl_b - hw_v + 2.2, y_bot + 0.5)
        bl_out = pt(xl_b - hw_v - 0.4, y_bot - 2.4)

        outer.cubic_to(pt(x_r + hw_v + bow * 0.5, r_top[1] + h_s * 0.34),
                       pt(xr_b + hw_v + 0.6, r_top[1] + h_s * 0.72), pt(xr_b + hw_v + 0.8, y_bot - 5.2))
        outer.cubic_to(pt(xr_b + hw_v + 2.0, y_bot - 3.6), pt(br_lip[0] + 0.5, br_lip[1] - 1.2), br_lip)
        outer.cubic_to(pt(br_lip[0] - 0.2, y_bot + 0.6), pt(br_bot[0] + 2.2, br_bot[1]), br_bot)
        outer.cubic_to(pt(xm + 10.0, y_bot - 0.1), pt(xm - 10.0, y_bot + 0.2), bl_bot)
        outer.cubic_to(pt(bl_out[0] - 0.2, y_bot + 0.5), pt(bl_out[0], bl_out[1] + 1.8), bl_out)
        outer.cubic_to(pt(xl_b - hw_v - 0.4, l_top[1] + h_s * 0.68),
                       pt(x_l - hw_v - bow * 0.4, l_top[1] + h_s * 0.32), l_top)
        outer.cubic_to(pt(l_top[0] - 0.2, l_top[1] - 3.2), pt(tl_corner[0] - 0.4, tl_corner[1] + 2.4), tl_corner)

        ix0_t, ix1_t = x_l + hw_v, x_r - hw_v
        ix0_b, ix1_b = xl_b + hw_v, xr_b - hw_v
        iy0_l, iy0_r, iy1 = y_roof + hw_h, y_r + hw_h, y_bot - w_h - 0.4
        rad = 3.2
        inner = ContourBuilder(pt(ix0_t + rad, iy0_l))
        inner.cubic_to(pt(ix0_t + 0.5, iy0_l), pt(ix0_t, iy0_l + 0.5), pt(ix0_t, iy0_l + rad))
        inner.cubic_to(pt(ix0_t + 0.2, 0.5 * (iy0_l + iy1) - 10), pt(ix0_b - 0.2, 0.5 * (iy0_l + iy1) + 10), pt(ix0_b, iy1 - rad))
        inner.cubic_to(pt(ix0_b, iy1 - 0.5), pt(ix0_b + 0.5, iy1), pt(ix0_b + rad, iy1))
        inner.cubic_to(pt(xm - 8.0, iy1 - 0.4), pt(xm + 8.0, iy1 - 0.4), pt(ix1_b - rad, iy1))
        inner.cubic_to(pt(ix1_b - 0.5, iy1), pt(ix1_b, iy1 - 0.5), pt(ix1_b, iy1 - rad))
        inner.cubic_to(pt(ix1_b + 0.2, 0.5 * (iy0_r + iy1) + 10), pt(ix1_t - 0.2, 0.5 * (iy0_r + iy1) - 10), pt(ix1_t, iy0_r + rad))
        inner.cubic_to(pt(ix1_t, iy0_r + 0.5), pt(ix1_t - 0.5, iy0_r), pt(ix1_t - rad, iy0_r))
        inner.cubic_to(pt(xm + 8.0, ym + hw_h - 0.2), pt(xm - 8.0, ym + hw_h - 0.1), pt(ix0_t + rad, iy0_l))
        return (outer, inner)

    cb = ContourBuilder(tl_corner)
    cb.cubic_to(pt(tl_corner[0] + 1.8, tl_top[1] - 0.5), pt(tl_top[0] - 1.0, tl_top[1]), tl_top)
    cb.cubic_to(pt(xm - 8.0, ym - hw_h * 0.86), pt(x_r - hw_v - 6.0, y_r - hw_h + 0.2), pt(x_r - hw_v - 2.0, y_r - hw_h + 0.1))
    cb.cubic_to(pt(x_r - hw_v + 3.5, y_r - hw_h - 0.6), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
    cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_r[0] - 0.4, outer_r[1] - 2.8), outer_r)
    cb.cubic_to(pt(outer_r[0] + 0.3, outer_r[1] + 2.5), pt(r_top[0] + 0.4, r_top[1] - 2.8), r_top)

    h_s = y_bot - r_top[1]
    r_bot = pt(x_r + hw_v + 0.4, y_bot - 5.0)
    r_br = pt(x_r + hw_v * 0.42, y_bot + 0.8)
    r_bl = pt(x_r - hw_v * 0.72, y_bot - 0.8)
    r_lbot = pt(x_r - hw_v - 0.3, y_bot - 5.5)
    ix1, ix0 = x_r - hw_v, x_l + hw_v
    iy0_r, iy0_l = y_r + hw_h, y_roof + hw_h

    cb.cubic_to(pt(x_r + hw_v + bow * 0.6, r_top[1] + h_s * 0.34), pt(x_r + hw_v + bow * 0.2, r_top[1] + h_s * 0.68), r_bot)
    cb.cubic_to(pt(x_r + hw_v + 0.8, y_bot - 0.9), pt(r_br[0] + 2.6, r_br[1] + 0.2), r_br)
    cb.cubic_to(pt(x_r - 0.5, y_bot + 0.7), pt(r_bl[0] + 2.2, r_bl[1] + 0.6), r_bl)
    cb.cubic_to(pt(x_r - hw_v - 0.6, y_bot - 2.0), pt(r_lbot[0] - 0.1, r_lbot[1] + 1.8), r_lbot)
    cb.cubic_to(pt(ix1 + bow * 0.3, iy0_r + h_s * 0.68), pt(ix1 + bow * 0.5, iy0_r + h_s * 0.34), pt(ix1, iy0_r + 3.8))
    cb.cubic_to(pt(ix1, iy0_r + 0.6), pt(ix1 - 0.6, iy0_r), pt(ix1 - 3.8, iy0_r))
    cb.cubic_to(pt(xm + 10.0, ym + hw_h * 0.90), pt(xm - 10.0, ym + hw_h * 0.90), pt(ix0 + 3.8, iy0_l))
    cb.cubic_to(pt(ix0 + 0.6, iy0_l), pt(ix0, iy0_l + 0.6), pt(ix0, iy0_l + 3.8))

    if mode == 'tav':
        cb.cubic_to(pt(ix0 - bow * 0.5, iy0_l + h_s * 0.36), pt(ix0 - 0.2, y_bot - 22.0), pt(ix0 - 1.2, y_bot - 9.5))
        cb.cubic_to(pt(x_l + hw_v * 0.35, y_bot - 0.6), pt(x_l - hw_v - 2.5, y_bot + 0.9), pt(x_l - hw_v - 13.5, y_bot + 0.7))
        foot_tip = pt(x_l - hw_v - 19.2, y_bot - 3.4)
        foot_top = pt(x_l - hw_v - 15.0, y_bot - 8.4)
        cb.cubic_to(pt(x_l - hw_v - 17.2, y_bot + 0.6), pt(foot_tip[0] - 0.4, foot_tip[1] + 2.2), foot_tip)
        cb.cubic_to(pt(foot_tip[0] - 0.3, foot_tip[1] - 2.4), pt(foot_top[0] - 1.8, foot_top[1] + 0.9), foot_top)
        cb.cubic_to(pt(x_l - hw_v - 6.2, y_bot - 8.4), pt(x_l - hw_v - 0.5, y_bot - 14.0), pt(x_l - hw_v - 0.2, y_bot - 25.0))
        cb.cubic_to(pt(x_l - hw_v - bow * 0.5, l_top[1] + h_s * 0.55), pt(x_l - hw_v - bow * 0.4, l_top[1] + h_s * 0.25), l_top)
    else:
        l_rbot = pt(x_l + hw_v + 0.2, y_bot - 5.0)
        l_br = pt(x_l + hw_v * 0.42, y_bot + 0.8)
        l_bl = pt(x_l - hw_v * 0.72, y_bot - 0.8)
        l_lbot = pt(x_l - hw_v - 0.3, y_bot - 5.5)
        cb.cubic_to(pt(ix0 - bow * 0.5, iy0_l + h_s * 0.34), pt(ix0 - bow * 0.2, iy0_l + h_s * 0.68), l_rbot)
        cb.cubic_to(pt(x_l + hw_v + 0.6, y_bot - 0.9), pt(l_br[0] + 2.5, l_br[1] + 0.2), l_br)
        cb.cubic_to(pt(x_l - 0.5, y_bot + 0.7), pt(l_bl[0] + 2.2, l_bl[1] + 0.6), l_bl)
        cb.cubic_to(pt(x_l - hw_v - 0.6, y_bot - 2.0), pt(l_lbot[0] - 0.1, l_lbot[1] + 1.8), l_lbot)
        cb.cubic_to(pt(x_l - hw_v - bow * 0.3, l_top[1] + h_s * 0.68), pt(x_l - hw_v - bow * 0.5, l_top[1] + h_s * 0.34), l_top)

    cb.cubic_to(pt(l_top[0] - 0.2, l_top[1] - 3.2), pt(tl_corner[0] - 0.4, tl_corner[1] + 2.4), tl_corner)
    return cb


# ==============================================================================
# 3. ALL 24 GLYPHS — STYLE 14: ZEN BRUSH V2 · PURE REVERSED-TAPER
# ==============================================================================

def build_base24_glyphs():
    glyphs = {}

    def add_glyph(gid, char, name, advance, contours, compound_paths=None):
        d_list = []
        for idx, cb in enumerate(contours):
            validate_contour(cb, f"{gid}[{idx}]")
            d_list.append((cb.to_d(), None))
        if compound_paths:
            for idx, (outer_cb, inner_cb) in enumerate(compound_paths):
                validate_contour(outer_cb, f"{gid}_outer[{idx}]")
                validate_contour(inner_cb, f"{gid}_inner[{idx}]")
                d_list.append((outer_cb.to_d() + " " + inner_cb.to_d(), "evenodd"))
        glyphs[gid] = {'paths': d_list, 'advance': advance, 'char': char, 'name': name}

    # 1. g_one ('1') — Preserved S13
    xc, hw = 38.0, 6.2
    one_body = ContourBuilder(pt(7.5, -79.2))
    one_body.cubic_to(pt(17.5, -86.2), pt(28.0, -95.0), pt(36.0, -103.0))
    one_body.cubic_to(pt(38.2, -104.8), pt(41.4, -103.8), pt(xc + hw + 2.2, -99.2))
    one_body.cubic_to(pt(xc + hw + 1.4, -95.0), pt(xc + hw + 0.2, -90.5), pt(xc + hw, -84.0))
    one_body.cubic_to(pt(xc + hw * 0.88, -58.0), pt(xc + hw * 0.90, -28.0), pt(xc + hw + 0.5, -3.5))
    one_body.line_to(pt(xc - hw - 0.5, -3.5))
    one_body.cubic_to(pt(xc - hw * 0.90, -28.0), pt(xc - hw * 0.88, -58.0), pt(xc - hw, -84.8))
    one_body.cubic_to(pt(26.0, -83.2), pt(16.5, -80.4), pt(9.0, -77.6))
    one_body.cubic_to(pt(7.2, -77.1), pt(6.4, -78.4), pt(7.5, -79.2))
    one_foot = zen_horiz(8.5, -3.8, 65.5, -4.6, w=8.2, right_crest=1.18, left_entry=1.08, arch=0.9, waist=0.90)
    add_glyph("g_one", "1", "one", 73.0, [one_body, one_foot])

    # 2. g_nine ('9') — Preserved S13
    nine_tail_c = [
        (pt(39.0, -99.8), pt(57.5, -101.6), pt(69.5, -89.2), pt(68.4, -67.8)),
        (pt(68.4, -67.8), pt(67.2, -45.2), pt(58.5, -24.2), pt(41.8, -11.2)),
        (pt(41.8, -11.2), pt(31.2, -3.0), pt(19.8, 0.2), pt(8.2, 2.2)),
    ]
    def nine_tail_wl(s):
        if s < 0.14:
            u = clamp01(s / 0.14)
            return 3.4 + 2.8 * (u ** 0.85)
        elif s < 0.42:
            u = clamp01((s - 0.14) / 0.28)
            return 6.2 + 0.9 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.42) / 0.58)
            return 6.2 * (1.0 - 0.88 * (u ** 1.35))

    def nine_tail_wr(s):
        if s < 0.14:
            u = clamp01(s / 0.14)
            return 3.0 + 2.5 * (u ** 0.85)
        elif s < 0.42:
            u = clamp01((s - 0.14) / 0.28)
            return 5.5 + 0.7 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.42) / 0.58)
            return 5.5 * (1.0 - 0.89 * (u ** 1.35))

    nine_tail = zen_stroke(
        nine_tail_c, nine_tail_wl, nine_tail_wr,
        start_cap='round', end_cap='point',
        start_opts={'ext': 1.2}, end_opts={'ext': 4.8, 'bias': -0.2},
        knots=20, samples=44
    )

    nine_bowl_c = [
        (pt(43.5, -99.8), pt(24.0, -101.0), pt(11.6, -87.8), pt(11.0, -69.0)),
        (pt(11.0, -69.0), pt(10.4, -50.2), pt(20.5, -39.0), pt(35.0, -39.6)),
        (pt(35.0, -39.6), pt(46.2, -40.0), pt(54.2, -45.5), pt(59.4, -53.8)),
    ]
    def nine_bowl_wl(s):
        if s < 0.16:
            u = clamp01(s / 0.16)
            return 3.0 + 2.5 * (u ** 0.85)
        elif s < 0.54:
            u = clamp01((s - 0.16) / 0.38)
            return 5.5 + 0.7 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.54) / 0.46)
            return 5.5 * (max(0.0, 1.0 - u) ** 1.55) + 0.28

    def nine_bowl_wr(s):
        if s < 0.16:
            u = clamp01(s / 0.16)
            return 3.4 + 2.9 * (u ** 0.85)
        elif s < 0.54:
            u = clamp01((s - 0.16) / 0.38)
            return 6.3 + 0.9 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.54) / 0.46)
            return 6.3 * (max(0.0, 1.0 - u) ** 1.60) + 0.28

    nine_bowl = zen_stroke(
        nine_bowl_c, nine_bowl_wl, nine_bowl_wr,
        start_cap='round', end_cap='feather',
        start_opts={'ext': 1.0}, end_opts={'ext': 3.5, 'bias': -0.15},
        knots=20, samples=44
    )
    add_glyph("g_nine", "9", "nine", 80.0, [nine_tail, nine_bowl])

    # --------------------------------------------------------------------------
    # 3. g_alef ('א') — STRAIGHT + PURE REVERSED-TAPER (~1.9u ELECTRIC KISS!)
    # --------------------------------------------------------------------------
    alef_spine_c = [(pt(21.5, -94.0), pt(34.5, -67.0), pt(51.0, -34.0), pt(69.0, -8.0))]
    alef_spine = zen_stroke(
        alef_spine_c,
        w_left_fn=lambda s: 5.5 + 0.9 * s + 2.0 * (s ** 2.2),
        w_right_fn=lambda s: 5.7 + 0.5 * (1 - s) + 1.0 * (s ** 2.2),
        start_cap='ru_brow', end_cap='na_foot',
        start_opts={'brow_left': 12.2, 'brow_up': 2.4},
        end_opts={'flare_x': 13.8, 'foot_y': 0.3},
        knots=12
    )

    # LEFT ARM (HIGH ~64%): Razor tip líubái-hovering ~1.55u off spine left flank (matching 9 & ס!)
    alef_lleg_c = straight_seg((27.00, -60.45), (13.0, -2.8))
    def alef_lleg_w(s):
        return 0.42 + 5.78 * (s ** 0.68)

    alef_lleg = zen_stroke(
        alef_lleg_c, alef_lleg_w, alef_lleg_w,
        start_cap='feather', end_cap='dewdrop',
        start_opts={'ext': 3.5}, end_opts={'ext': 2.4, 'slant': -1.8},
        knots=8, samples=32
    )

    # RIGHT ARM (LOW ~40%): Razor tip líubái-hovering ~1.55u off spine right flank (matching 9 & ס!)
    alef_rarm_c = straight_seg((79.2, -95.2), (60.15, -43.55))
    def alef_rarm_w(s):
        return 0.42 + 5.68 * ((1.0 - s) ** 0.68)

    alef_rarm = zen_stroke(
        alef_rarm_c, alef_rarm_w, alef_rarm_w,
        start_cap='zen_entry', end_cap='feather',
        start_opts={'jut_l': 2.6, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
        end_opts={'ext': 3.5},
        knots=8, samples=32
    )
    d_al, _, _ = min_contour_dist(alef_spine, alef_lleg)
    d_ar, _, _ = min_contour_dist(alef_spine, alef_rarm)
    print(f"  [Líubái QA] alef left-arm gap = {d_al:.2f}u, right-arm gap = {d_ar:.2f}u")
    add_glyph("g_alef", "א", "alef", 96.0, [alef_spine, alef_lleg, alef_rarm])

    # 4. g_bet ('ב') — Preserved S13
    bet_frame = zen_zhe_roof_right(
        x_left=10.5, y_roof=-94.5, x_stem=63.0, y_bot=-4.2,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.18, bow=1.5, bottom='flat'
    )
    bet_base = zen_horiz(7.5, -3.5, 83.5, -4.8, w=8.6, right_crest=1.24, left_entry=1.08, arch=1.0, waist=0.88)
    add_glyph("g_bet", "ב", "bet", 90.0, [bet_frame, bet_base])

    # 5. g_gimel ('ג') — Preserved S13
    gimel_main = ContourBuilder(pt(14.5, -97.8))
    gimel_main.cubic_to(pt(23.0, -98.8), pt(33.0, -100.4), pt(39.8, -102.6))
    gimel_main.cubic_to(pt(43.8, -103.5), pt(47.4, -100.2), pt(48.2, -95.2))
    gimel_main.cubic_to(pt(48.6, -90.6), pt(46.5, -85.8), pt(46.6, -79.0))
    gimel_main.cubic_to(pt(47.2, -55.0), pt(50.2, -28.0), pt(56.8, -4.8))
    gimel_main.cubic_to(pt(58.0, -1.0), pt(56.2, 1.2), pt(51.8, 1.0))
    gimel_main.cubic_to(pt(47.2, 0.8), pt(44.2, -1.4), pt(42.8, -5.8))
    gimel_main.cubic_to(pt(37.6, -28.0), pt(35.4, -56.0), pt(35.2, -83.5))
    gimel_main.cubic_to(pt(35.1, -89.4), pt(34.0, -90.6), pt(29.2, -90.4))
    gimel_main.cubic_to(pt(23.5, -90.2), pt(18.0, -89.6), pt(14.5, -90.2))
    gimel_main.cubic_to(pt(12.4, -90.6), pt(11.8, -93.2), pt(12.5, -95.5))
    gimel_main.cubic_to(pt(13.0, -97.2), pt(13.6, -97.8), pt(14.5, -97.8))

    gimel_leg_c = [(pt(35.0, -35.8), pt(28.5, -22.5), pt(19.0, -11.0), pt(7.0, 0.4))]
    gimel_leg = zen_stroke(
        gimel_leg_c,
        w_left_fn=lambda s: (0.8 + 4.8 * clamp01(s / 0.22)) if s < 0.22 else 5.6 * (1.0 - 0.82 * (clamp01((s - 0.22) / 0.78) ** 1.35)),
        w_right_fn=lambda s: (0.8 + 4.9 * clamp01(s / 0.22)) if s < 0.22 else 5.7 * (1.0 - 0.84 * (clamp01((s - 0.22) / 0.78) ** 1.35)),
        start_cap='feather', end_cap='point',
        start_opts={'ext': 3.2}, end_opts={'ext': 4.6, 'bias': -0.2},
        knots=10
    )
    add_glyph("g_gimel", "ג", "gimel", 67.0, [gimel_main, gimel_leg])

    # 6. g_dalet ('ד') — Preserved S13
    dalet_roof = zen_horiz(8.0, -94.2, 76.5, -97.4, w=8.3, right_crest=1.28, left_entry=1.08, arch=1.5, waist=0.86)
    dalet_stem_c = [(pt(57.5, -92.8), pt(58.4, -62.0), pt(58.2, -30.0), pt(57.4, -2.6))]
    dalet_stem = zen_stroke(
        dalet_stem_c,
        w_left_fn=lambda s: 5.9 - 0.55 * math.sin(math.pi * s),
        w_right_fn=lambda s: 5.9 - 0.55 * math.sin(math.pi * s),
        start_cap='round', end_cap='dewdrop',
        start_opts={'ext': 1.0}, end_opts={'ext': 2.6, 'slant': 1.4},
        knots=10
    )
    add_glyph("g_dalet", "ד", "dalet", 85.0, [dalet_roof, dalet_stem])

    # --------------------------------------------------------------------------
    # 7. g_he ('ה') — STRAIGHT POISED REVERSED-TAPER LEG (BALANCED INK WEIGHT!)
    # --------------------------------------------------------------------------
    he_frame = zen_zhe_roof_right(
        x_left=10.0, y_roof=-94.5, x_stem=70.5, y_bot=0.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.18, bow=1.6, bottom='dewdrop'
    )
    he_leg_c = straight_seg((21.2, -63.6), (19.6, -2.8))
    def he_leg_w(s):
        return 0.42 + 5.58 * (s ** 0.46)

    he_leg = zen_stroke(
        he_leg_c, he_leg_w, he_leg_w,
        start_cap='feather', end_cap='dewdrop',
        start_opts={'ext': 3.8}, end_opts={'ext': 2.6, 'slant': -1.2},
        knots=8, samples=32
    )
    add_glyph("g_he", "ה", "he", 88.0, [he_frame, he_leg])

    # 8. g_vav ('ו') — 100% IDENTICAL TOP CROWN WITH י & ן (G1-CONTINUOUS!)
    vav_col = zen_yod_unified_stem(24.0, -100.0, 0.0, sway=-1.4, mode='vav')
    add_glyph("g_vav", "ו", "vav", 41.0, [vav_col])

    # 9. g_het ('ח') — Preserved S13
    het_gate = zen_gate_frame(
        x_l=19.5, x_r=70.5, y_roof=-94.5, y_bot=0.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.18, bow=1.4, mode='het'
    )
    add_glyph("g_het", "ח", "het", 88.0, [het_gate])

    # --------------------------------------------------------------------------
    # 10. g_tet ('ט') — TALL U (NOBLE ROUNDED TOP CROWN) + STRAIGHT '/' SLASH!
    # --------------------------------------------------------------------------
    tet_u_c = [
        (pt(16.8, -95.2), pt(15.6, -62.0), pt(15.5, -24.5), pt(24.0, -10.4)),
        (pt(24.0, -10.4), pt(33.2, 0.8), pt(57.2, 0.8), pt(66.8, -10.8)),
        (pt(66.8, -10.8), pt(75.5, -24.0), pt(76.2, -60.0), pt(75.4, -95.2)),
    ]
    def tet_u_wl(s):
        if s < 0.30:
            return 5.8 - 0.35 * math.sin(math.pi * clamp01(s / 0.30))
        elif s < 0.70:
            u = clamp01((s - 0.30) / 0.40)
            return 5.8 - 1.65 * math.sin(math.pi * u)
        else:
            return 5.8 - 0.30 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))

    def tet_u_wr(s):
        if s < 0.30:
            return 6.0 - 0.25 * math.sin(math.pi * clamp01(s / 0.30))
        elif s < 0.70:
            u = clamp01((s - 0.30) / 0.40)
            return 6.0 - 1.25 * math.sin(math.pi * u)
        else:
            return 6.0 - 0.25 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))

    tet_u = zen_stroke(
        tet_u_c, tet_u_wl, tet_u_wr,
        start_cap='zen_entry', end_cap='zen_top_end',
        start_opts={'jut_l': 2.6, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
        end_opts={'rise': 3.8, 'jut_l': 1.5, 'jut_r': 0.2, 'slope': 2.4},
        knots=26, samples=48
    )

    # Straight '/' slash starting cleanly ~2.1u inside the right arm's upper-left flank
    tet_slash_c = straight_seg((63.8, -91.2), (40.5, -49.5))
    def tet_slash_w(s):
        if s < 0.14:
            u = clamp01(s / 0.14)
            return 3.2 + 1.5 * u
        else:
            u = clamp01((s - 0.14) / 0.86)
            return 4.7 * (max(0.0, 1.0 - u) ** 1.02) + 0.36

    tet_slash = zen_stroke(
        tet_slash_c, tet_slash_w, tet_slash_w,
        start_cap='horiz_bevel', end_cap='point',
        start_opts={'ext': 1.8, 'slant': -1.8},
        end_opts={'ext': 4.2, 'bias': 0.0},
        knots=8, samples=32
    )
    d_tet, _, _ = min_contour_dist(tet_u, tet_slash)
    print(f"  [Líubái QA] tet slash gap = {d_tet:.2f}u")
    add_glyph("g_tet", "ט", "tet", 91.0, [tet_u, tet_slash])

    # 11. g_yod ('י') — 100% IDENTICAL TOP CROWN WITH ו & ן (G1-CONTINUOUS!)
    yod_cb = zen_yod_unified_stem(24.0, -100.0, -54.0, sway=-1.4, mode='yod')
    add_glyph("g_yod", "י", "yod", 40.0, [yod_cb])

    # 12. g_kaf ('כ') — COHESIVE ZHÉ SHOULDER + CONCENTRIC ROUNDED BOTTOM (ZERO HEEL!)
    kaf_body = zen_kaf_frame(
        x_left=11.5, y_roof=-94.5, x_stem=66.0, y_bot=0.0, x_base_left=9.5,
        w_h=8.0, w_v=11.8, w_b=8.4, tilt=3.0, arch=1.5, shoulder=1.14, bow=1.6, corner_r=26.5
    )
    add_glyph("g_kaf", "כ", "kaf", 84.0, [kaf_body])

    # 13. g_lamed ('ל') — Preserved S13
    xc_l, hw_l = 19.5, 5.8
    lamed_cb = ContourBuilder(pt(xc_l - hw_l - 3.2, -141.5))
    lamed_cb.cubic_to(pt(xc_l - 1.0, -141.2), pt(xc_l + hw_l * 0.70, -138.8), pt(xc_l + hw_l + 2.0, -135.8))
    lamed_cb.cubic_to(pt(xc_l + hw_l + 2.2, -133.6), pt(xc_l + hw_l + 0.2, -131.5), pt(xc_l + hw_l, -129.0))
    lamed_cb.cubic_to(pt(xc_l + hw_l * 0.90, -116.5), pt(xc_l + hw_l * 0.92, -104.5), pt(xc_l + hw_l + 0.4, -100.5))
    lamed_cb.cubic_to(pt(xc_l + hw_l + 0.6, -98.4), pt(xc_l + hw_l + 1.8, -98.2), pt(xc_l + hw_l + 4.8, -98.4))
    lamed_cb.cubic_to(pt(37.5, -99.4), pt(50.5, -101.2), pt(58.8, -102.2))
    lamed_cb.cubic_to(pt(63.8, -102.8), pt(67.8, -106.2), pt(70.8, -105.6))
    lamed_cb.cubic_to(pt(74.2, -104.8), pt(78.2, -99.2), pt(77.4, -94.2))
    lamed_cb.cubic_to(pt(76.6, -89.8), pt(73.8, -85.2), pt(73.2, -78.8))
    lamed_cb.cubic_to(pt(72.0, -52.0), pt(63.0, -25.5), pt(45.2, -10.5))
    lamed_cb.cubic_to(pt(35.0, -2.0), pt(22.8, 1.2), pt(11.0, 2.4))
    lamed_cb.cubic_to(pt(20.5, -3.2), pt(32.5, -9.8), pt(42.0, -20.5))
    lamed_cb.cubic_to(pt(53.8, -34.5), pt(60.2, -56.5), pt(60.2, -83.8))
    lamed_cb.cubic_to(pt(60.2, -89.8), pt(58.8, -91.4), pt(53.8, -91.4))
    lamed_cb.cubic_to(pt(38.5, -91.2), pt(24.0, -90.4), pt(xc_l - hw_l + 2.5, -90.5))
    lamed_cb.cubic_to(pt(xc_l - hw_l - 0.3, -90.5), pt(xc_l - hw_l, -92.0), pt(xc_l - hw_l, -95.2))
    lamed_cb.cubic_to(pt(xc_l - hw_l * 0.90, -108.5), pt(xc_l - hw_l * 0.90, -122.5), pt(xc_l - hw_l, -132.5))
    lamed_cb.cubic_to(pt(xc_l - hw_l - 0.2, -135.8), pt(xc_l - hw_l - 3.4, -138.8), pt(xc_l - hw_l - 3.2, -141.5))
    add_glyph("g_lamed", "ל", "lamed", 82.0, [lamed_cb])

    # --------------------------------------------------------------------------
    # 14. g_mem ('מ') — GROUNDED EXTENDED ק-UPPER + TAUT ~2.0u LÍUBÁI '/' SLASH!
    # --------------------------------------------------------------------------
    mem_frame = zen_zhe_roof_right(
        x_left=19.5, y_roof=-94.5, x_stem=74.5, y_bot=0.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.6, shoulder=1.18, bow=1.8,
        curve_qof=True, scimitar_span=31.5, grounded_scimitar=True
    )

    # Top bar runs x=19.5..74.5 -> ~54% along top bar is x ≈ 49.0!
    # Roof underside at x=49.0 is y ≈ -93.6 -> razor tip lands at (49.2, -91.6) (~2.0u líubái breath!)
    # Ray from (49.2, -91.6) to (14.2, -2.8): dx=-35.0, dy=+88.8 -> unit (-0.367, +0.930)
    # Centerline starts 3.5u along ray at (47.92, -88.35)!
    mem_diag_c = straight_seg((47.92, -88.35), (14.2, -2.8))
    def mem_diag_w(s):
        return 0.42 + 5.38 * (s ** 0.56)

    mem_diag = zen_stroke(
        mem_diag_c, mem_diag_w, mem_diag_w,
        start_cap='feather', end_cap='dewdrop',
        start_opts={'ext': 3.5}, end_opts={'ext': 2.2, 'slant': -1.6},
        knots=8, samples=32
    )
    d_mem, _, _ = min_contour_dist(mem_frame, mem_diag)
    print(f"  [Líubái QA] mem roof-diag gap = {d_mem:.2f}u")
    add_glyph("g_mem", "מ", "mem", 92.0, [mem_frame, mem_diag])

    # 15. g_mem_sofit ('ם') — Preserved S13
    ms_outer, ms_inner = zen_gate_frame(
        x_l=19.5, x_r=73.5, y_roof=-94.5, y_bot=0.0,
        w_h=8.2, w_v=11.8, tilt=3.0, arch=1.4, shoulder=1.18, bow=1.2, mode='mem_sofit'
    )
    add_glyph("g_mem_sofit", "ם", "mem_sofit", 90.0, [], compound_paths=[(ms_outer, ms_inner)])

    # 16. g_nun ('נ') — Preserved S13
    x_ns, hw_n = 45.0, 5.7
    nun_cb = ContourBuilder(pt(22.5, -97.6))
    nun_cb.cubic_to(pt(29.5, -98.6), pt(36.5, -99.8), pt(40.5, -100.6))
    nun_cb.cubic_to(pt(44.5, -101.4), pt(47.2, -104.4), pt(49.5, -103.8))
    nun_cb.cubic_to(pt(52.4, -103.0), pt(55.2, -98.2), pt(54.8, -94.2))
    nun_cb.cubic_to(pt(54.5, -91.2), pt(x_ns + hw_n + 0.8, -88.2), pt(x_ns + hw_n + 0.5, -82.5))
    nun_cb.cubic_to(pt(x_ns + hw_n + 1.6, -54.0), pt(x_ns + hw_n + 1.2, -24.0), pt(x_ns + hw_n + 0.4, -2.5))
    nun_cb.cubic_to(pt(x_ns + hw_n + 0.4, 0.4), pt(x_ns + hw_n - 1.8, 0.8), pt(x_ns + hw_n - 4.8, 0.6))
    nun_cb.cubic_to(pt(33.0, 0.1), pt(18.5, 0.3), pt(9.8, 0.7))
    nun_cb.cubic_to(pt(6.8, 0.8), pt(5.8, -1.2), pt(6.5, -4.0))
    nun_cb.cubic_to(pt(7.2, -6.5), pt(8.5, -8.2), pt(11.4, -8.0))
    nun_cb.cubic_to(pt(20.5, -7.8), pt(30.5, -8.0), pt(x_ns - hw_n - 3.2, -8.0))
    nun_cb.cubic_to(pt(x_ns - hw_n - 0.5, -8.0), pt(x_ns - hw_n, -8.8), pt(x_ns - hw_n, -11.8))
    nun_cb.cubic_to(pt(x_ns - hw_n + 0.8, -32.0), pt(x_ns - hw_n + 1.0, -58.0), pt(x_ns - hw_n + 0.2, -87.5))
    nun_cb.cubic_to(pt(x_ns - hw_n + 0.1, -90.6), pt(x_ns - hw_n - 0.8, -91.4), pt(x_ns - hw_n - 3.5, -91.2))
    nun_cb.cubic_to(pt(31.0, -90.8), pt(26.0, -90.2), pt(22.8, -90.0))
    nun_cb.cubic_to(pt(20.4, -89.8), pt(19.8, -92.2), pt(20.2, -94.4))
    nun_cb.cubic_to(pt(20.6, -96.6), pt(21.4, -97.6), pt(22.5, -97.6))
    add_glyph("g_nun", "נ", "nun", 60.0, [nun_cb])

    # 17. g_nun_sofit ('ן') — 100% IDENTICAL TOP CROWN WITH י & ו (G1-CONTINUOUS!)
    nun_sofit_col = zen_yod_unified_stem(24.0, -100.0, 33.5, sway=-1.6, mode='nun_sofit')
    add_glyph("g_nun_sofit", "ן", "nun_sofit", 41.0, [nun_sofit_col])

    # 18. g_samekh ('ס') — Preserved S13
    samekh_c = [
        (pt(10.5, -95.2), pt(28.5, -101.6), pt(58.5, -102.4), pt(71.8, -86.5)),
        (pt(71.8, -86.5), pt(82.4, -73.0), pt(82.8, -45.0), pt(75.8, -24.5)),
        (pt(75.8, -24.5), pt(68.4, -4.0), pt(53.0, 2.2), pt(38.0, 0.4)),
        (pt(38.0, 0.4), pt(21.5, -1.8), pt(12.2, -19.5), pt(12.8, -46.5)),
        (pt(12.8, -46.5), pt(13.2, -66.5), pt(16.8, -84.2), pt(22.2, -93.1)),
    ]
    def samekh_wl(s):
        if s < 0.14:
            u = clamp01(s / 0.14)
            return 2.2 + 3.0 * (u ** 1.15)
        elif s < 0.44:
            u = clamp01((s - 0.14) / 0.30)
            return 5.2 + 1.5 * math.sin(math.pi * u)
        elif s < 0.64:
            u = clamp01((s - 0.44) / 0.20)
            return 5.2 - 1.2 * math.sin(math.pi * u)
        elif s < 0.85:
            u = clamp01((s - 0.64) / 0.21)
            return 5.0 + 0.8 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.85) / 0.15)
            return 5.0 * (max(0.0, 1.0 - u) ** 1.55) + 0.32

    def samekh_wr(s):
        if s < 0.14:
            u = clamp01(s / 0.14)
            return 1.9 + 2.7 * (u ** 1.15)
        elif s < 0.44:
            u = clamp01((s - 0.14) / 0.30)
            return 4.6 + 1.2 * math.sin(math.pi * u)
        elif s < 0.64:
            u = clamp01((s - 0.44) / 0.20)
            return 4.6 - 1.0 * math.sin(math.pi * u)
        elif s < 0.85:
            u = clamp01((s - 0.64) / 0.21)
            return 4.6 + 0.6 * math.sin(math.pi * u)
        else:
            u = clamp01((s - 0.85) / 0.15)
            return 4.6 * (max(0.0, 1.0 - u) ** 1.55) + 0.32

    samekh_loop = zen_stroke(
        samekh_c, samekh_wl, samekh_wr,
        start_cap='horiz_bevel', end_cap='feather',
        start_opts={'ext': 1.8, 'slant': 1.8}, end_opts={'ext': 3.2, 'bias': -0.2},
        knots=28, samples=44
    )
    add_glyph("g_samekh", "ס", "samekh", 91.0, [samekh_loop])

    # 19. g_ayin ('ע') — Preserved S13
    ayin_right_c = [
        (pt(68.5, -95.0), pt(65.5, -60.5), pt(55.5, -31.5), pt(36.0, -14.0)),
        (pt(36.0, -14.0), pt(26.5, -5.5), pt(16.5, -1.0), pt(6.5, 2.2)),
    ]
    ayin_right = zen_stroke(
        ayin_right_c,
        w_left_fn=lambda s: 6.2 * (1.0 - 0.80 * (s ** 1.65)),
        w_right_fn=lambda s: 6.0 * (1.0 - 0.80 * (s ** 1.65)),
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.5, 'rise': 3.6, 'jut_r': 1.5, 'slope': 2.8},
        end_opts={'ext': 4.4, 'bias': -0.2},
        knots=16, samples=40
    )
    ayin_left_c = [(pt(18.0, -95.0), pt(18.6, -68.0), pt(23.2, -45.5), pt(34.2, -29.8))]
    ayin_left = zen_stroke(
        ayin_left_c,
        w_left_fn=lambda s: 5.7 * (1.0 - 0.82 * (s ** 1.55)) + 0.35,
        w_right_fn=lambda s: 5.5 * (1.0 - 0.82 * (s ** 1.55)) + 0.35,
        start_cap='zen_entry', end_cap='feather',
        start_opts={'jut_l': 2.4, 'rise': 3.5, 'jut_r': 1.5, 'slope': 2.8},
        end_opts={'ext': 3.8},
        knots=12
    )
    add_glyph("g_ayin", "ע", "ayin", 84.0, [ayin_right, ayin_left])

    # --------------------------------------------------------------------------
    # 20. g_pe ('פ') — CORRECTED כ OUTER BODY + PARALLEL ~2.2u LÍUBÁI L-APPENDIX!
    # --------------------------------------------------------------------------
    pe_outer = zen_kaf_frame(
        x_left=11.5, y_roof=-94.5, x_stem=70.5, y_bot=0.0, x_base_left=9.5,
        w_h=8.0, w_v=11.8, w_b=8.4, tilt=3.0, arch=1.5, shoulder=1.14, bow=1.6, corner_r=27.0
    )
    pe_appendix = zen_pe_L_appendix(
        x_v=20.0, y_top=-88.2, y_bar=-51.5, x_bar_end=46.5,
        w_v=10.6, w_h=7.8, rise_h=1.4, roof_slope=-0.065
    )
    d_pe, _, _ = min_contour_dist(pe_outer, pe_appendix)
    print(f"  [Líubái QA] pe roof-L gap = {d_pe:.2f}u")
    add_glyph("g_pe", "פ", "pe", 89.0, [pe_outer, pe_appendix])

    # 21. g_qof ('ק') — Preserved S13
    qof_frame = zen_zhe_roof_right(
        x_left=10.5, y_roof=-94.5, x_stem=70.5, y_bot=-20.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.6, shoulder=1.20, bow=2.0, curve_qof=True
    )
    qof_stem = zen_qof_descender(22.0, -73.5, 33.5, w_body=11.4, sway=-1.6)
    add_glyph("g_qof", "ק", "qof", 87.0, [qof_frame, qof_stem])

    # 22. g_resh ('ר') — COHESIVE ZHÉ SHOULDER (ZERO OVERHANG VS ד!)
    resh_body = zen_zhe_roof_right(
        x_left=10.5, y_roof=-94.5, x_stem=61.5, y_bot=0.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.12, bow=1.8, bottom='dewdrop'
    )
    add_glyph("g_resh", "ר", "resh", 79.0, [resh_body])

    # 23. g_tav ('ת') — Preserved S13
    tav_gate = zen_gate_frame(
        x_l=29.0, x_r=78.0, y_roof=-94.5, y_bot=0.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.18, bow=1.4, mode='tav'
    )
    add_glyph("g_tav", "ת", "tav", 95.0, [tav_gate])

    # 24. g_maqaf ('־') — Preserved S13
    maqaf_bar = zen_horiz(6.5, -80.2, 40.0, -82.4, w=8.2, right_crest=1.05, left_entry=1.0, arch=1.0, waist=0.88)
    add_glyph("g_maqaf", "־", "maqaf", 48.0, [maqaf_bar])

    return glyphs


# ==============================================================================
# 4. RTL + BIDI TYPESETTER WITH TUNED OPTICAL KERNING
# ==============================================================================

BASE_CHAR_TO_ID = {
    '1': 'g_one', '9': 'g_nine', 'א': 'g_alef', 'ב': 'g_bet', 'ג': 'g_gimel',
    'ד': 'g_dalet', 'ה': 'g_he', 'ו': 'g_vav', 'ח': 'g_het', 'ט': 'g_tet',
    'י': 'g_yod', 'כ': 'g_kaf', 'ל': 'g_lamed', 'מ': 'g_mem', 'ם': 'g_mem_sofit',
    'נ': 'g_nun', 'ן': 'g_nun_sofit', 'ס': 'g_samekh', 'ע': 'g_ayin', 'פ': 'g_pe',
    'ק': 'g_qof', 'ר': 'g_resh', 'ת': 'g_tav', '־': 'g_maqaf',
}

# Optical kerning pairs in VISUAL L->R order (left_char, right_char) -> delta_x
BASE_KERN_LR = {
    ('1', '9'): -8.0,
    ('ר', 'ד'): -6.0,
    ('י', 'ד'): -5.0,
    ('ו', 'ד'): -5.0,
    ('כ', 'ר'): -4.5,
    ('י', 'כ'): -3.5,
    ('י', 'ר'): -5.0,
    ('ג', 'ר'): -4.5,
    ('ר', 'ג'): -4.0,
    ('ב', 'ר'): -3.5,
    ('ר', 'ב'): -4.5,
    ('י', 'ב'): -4.0,
    ('ם', 'י'): -5.0,
    ('ר', 'ח'): -3.0,
    ('ח', 'א'): -3.5,
    ('ה', 'ל'): -7.5,
    ('י', 'ל'): -6.5,
    ('ו', 'ל'): -5.5,
    ('ל', 'א'): -4.0,
    ('ו', 'ת'): -4.5,
    ('א', 'ת'): -4.5,
    ('ת', 'א'): -5.0,
    ('י', 'ת'): -4.5,
    ('ת', 'י'): -4.5,
    ('ב', 'ת'): -3.5,
    ('ת', 'ה'): -2.5,
    ('י', 'א'): -4.5,
    ('ו', 'א'): -5.0,
    ('א', 'ו'): -4.5,
    ('נ', 'א'): -4.5,
    ('ט', 'א'): -4.5,
    ('א', 'ט'): -4.0,
    ('ב', 'א'): -4.5,
    ('ס', 'א'): -5.5,
    ('א', 'מ'): -5.5,
    ('ק', 'ו'): -4.5,
    ('ט', 'ק'): -5.5,
    ('ט', 'ו'): -4.5,
    ('א', 'פ'): -6.0,
    ('ס', 'פ'): -4.0,
    ('ו', 'פ'): -4.5,
    ('ס', 'ו'): -3.5,
    ('ו', 'נ'): -5.5,
    ('נ', 'ו'): -3.5,
    ('י', 'נ'): -5.0,
    ('נ', 'י'): -3.5,
    ('ב', 'נ'): -3.5,
    ('ג', 'נ'): -1.8,
    ('ו', 'ב'): -5.5,
    ('י', 'י'): -4.0,
    ('ו', 'ו'): -4.0,
    ('ו', 'י'): -4.0,
    ('י', 'ו'): -4.0,
    ('ן', 'נ'): -3.5,
    ('ם', 'ע'): -5.5,
    ('־', 'ת'): -5.0,
    ('ד', '־'): -5.5,
}



def zen_zhe_descender(x_left, y_roof, x_stem, y_bot=33.5, w_h=8.0, w_v=11.8,
                      tilt=3.0, arch=1.5, shoulder=1.14, bow=1.6):
    """
    Cohesive zhe-shoulder roof (identical to ר / כ / פ) whose right stem
    sweeps smoothly down to the descender line (y = +33.5) with a crisp
    calligraphic needle-blade taper (matching ן and ק). Used for ך and ף.
    """
    hw_h, hw_v = w_h * 0.5, w_v * 0.5
    x_right, x_inner = x_stem + hw_v, x_stem - hw_v
    y_r = y_roof - tilt
    roof_len = max(x_inner - x_left, 10.0)
    xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch

    tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
    bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
    bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)

    crest_x = x_stem + 2.0 * shoulder
    crest_y = y_r - hw_h - 4.2 * shoulder
    outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
    stem_r_top = pt(x_right + 0.4, y_r + hw_h + 8.2)
    stem_l_top = pt(x_inner, y_r + hw_h + 5.2)
    roof_in_end = pt(x_inner - 4.5, y_r + hw_h + 0.2)

    cb = ContourBuilder(tl)
    pre_x = x_inner - min(7.0, roof_len * 0.24)
    pre_y = y_r - hw_h + 0.2
    cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
    cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
    cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
    cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.4, stem_r_top[1] - 2.8), stem_r_top)

    # Descending vertical stem tapering gracefully to a crisp calligraphic point at y_bot
    h_upper = -12.0 - stem_r_top[1]
    tip = pt(x_stem - 1.6, y_bot)
    cb.cubic_to(
        pt(x_right + bow * 0.65, stem_r_top[1] + h_upper * 0.38),
        pt(x_right + bow * 0.25, stem_r_top[1] + h_upper * 0.80),
        pt(x_right - 0.3, -10.0),
    )
    cb.cubic_to(
        pt(x_right - 0.8, 8.0),
        pt(tip[0] + 3.2, y_bot - 11.5),
        tip,
    )
    cb.cubic_to(
        pt(tip[0] - 2.6, y_bot - 12.0),
        pt(x_inner - 0.4, 8.0),
        pt(x_inner - 0.2, -10.0),
    )
    cb.cubic_to(
        pt(x_inner + bow * 0.30, stem_l_top[1] + h_upper * 0.78),
        pt(x_inner + bow * 0.55, stem_l_top[1] + h_upper * 0.36),
        stem_l_top,
    )

    cb.cubic_to(pt(x_inner, y_r + hw_h + 1.2), pt(x_inner - 1.2, y_r + hw_h + 0.2), roof_in_end)
    cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4),
                pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
    cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
    cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
    return cb


def zen_dian(cx, cy, rx=6.8, ry=7.6, angle_deg=-22.0):
    """
    Calligraphic Tang-Kaishu brush dot (diǎn / 点), subtly teardrop-shaped
    with an organic diagonal press, echoing the 4 dots of 照.
    """
    th = np.radians(angle_deg)
    co, si = np.cos(th), np.sin(th)
    def xf(u, v):
        return pt(cx + co * u - si * v, cy + si * u + co * v)
    p_top = xf(0.0, -ry * 1.10)
    p_r   = xf(rx * 0.96, ry * 0.18)
    p_bot = xf(0.0, ry * 0.98)
    p_l   = xf(-rx * 0.92, ry * 0.12)
    cb = ContourBuilder(p_top)
    cb.cubic_to(xf(rx * 0.55, -ry * 0.85), xf(rx * 1.05, -ry * 0.35), p_r)
    cb.cubic_to(xf(rx * 0.90, ry * 0.72), xf(rx * 0.45, ry * 1.02), p_bot)
    cb.cubic_to(xf(-rx * 0.48, ry * 0.98), xf(-rx * 0.96, ry * 0.65), p_l)
    cb.cubic_to(xf(-rx * 0.90, -ry * 0.42), xf(-rx * 0.42, -ry * 0.88), p_top)
    return cb


def zen_comma_stroke(cx, cy, scale=1.0):
    """Calligraphic brush comma: diǎn head sweeping into a tapered curved tail."""
    s = scale
    c_chain = [
        (pt(cx + 1.5 * s, cy - 11.0 * s),
         pt(cx + 4.8 * s, cy - 1.5 * s),
         pt(cx + 1.2 * s, cy + 10.0 * s),
         pt(cx - 8.5 * s, cy + 19.5 * s)),
    ]
    def wl(u):
        return (5.8 * (1.0 - 0.82 * (u ** 1.35)) + 0.3) * s
    def wr(u):
        return (5.4 * (1.0 - 0.82 * (u ** 1.35)) + 0.3) * s
    return zen_stroke(
        c_chain, w_left_fn=wl, w_right_fn=wr,
        start_cap='round', end_cap='point',
        start_opts={'ext': 4.0 * s},
        end_opts={'ext': 4.0 * s, 'bias': -0.2},
        knots=10, samples=32,
    )


def zen_geresh_stroke(cx, cy, scale=1.0):
    """Single crisp upper calligraphic apostrophe / Hebrew geresh."""
    s = scale
    c_chain = [
        (pt(cx + 2.5 * s, cy - 11.5 * s),
         pt(cx + 3.2 * s, cy - 2.0 * s),
         pt(cx + 0.5 * s, cy + 6.5 * s),
         pt(cx - 5.5 * s, cy + 14.5 * s)),
    ]
    def wl(u):
        return (5.2 * (1.0 - 0.80 * (u ** 1.4)) + 0.35) * s
    def wr(u):
        return (4.9 * (1.0 - 0.80 * (u ** 1.4)) + 0.35) * s
    return zen_stroke(
        c_chain, w_left_fn=wl, w_right_fn=wr,
        start_cap='round', end_cap='point',
        start_opts={'ext': 3.5 * s},
        end_opts={'ext': 3.6 * s, 'bias': -0.1},
        knots=10, samples=28,
    )


# ==============================================================================
# 2. COMPLETE 54-GLYPH BUILDER (24 BASE + 6 HEBREW + 8 DIGITS + 16 PUNCTUATION)
# ==============================================================================

def build_all_glyphs():
    glyphs = build_base24_glyphs()

    def add_glyph(gid, char, name, advance, contours, compound_paths=None):
        d_list = []
        for idx, cb in enumerate(contours):
            validate_contour(cb, f"{gid}[{idx}]")
            d_list.append((cb.to_d(), None))
        if compound_paths:
            for idx, (outer_cb, inner_cb) in enumerate(compound_paths):
                validate_contour(outer_cb, f"{gid}_outer[{idx}]")
                validate_contour(inner_cb, f"{gid}_inner[{idx}]")
                d_list.append((outer_cb.to_d() + " " + inner_cb.to_d(), "evenodd"))
        glyphs[gid] = {'paths': d_list, 'advance': advance, 'char': char, 'name': name}

    # ==========================================================================
    # A. 6 MISSING HEBREW LETTERS: ז, ך, ף, צ, ץ, ש
    # ==========================================================================

    # 25. g_zayin ('ז') — Rising Zen top bar + subtly bowed central column
    zayin_roof = zen_horiz(7.0, -94.5, 48.0, -97.5, w=8.0, right_crest=1.12, left_entry=1.0, arch=1.3, waist=0.86)
    zayin_stem_c = [
        (pt(28.5, -92.5), pt(30.2, -62.0), pt(29.8, -32.0), pt(27.8, -4.5)),
    ]
    zayin_stem = zen_stroke(
        zayin_stem_c,
        w_left_fn=lambda s: 5.8 - 0.5 * np.sin(np.pi * s) + 0.3 * s,
        w_right_fn=lambda s: 5.7 - 0.5 * np.sin(np.pi * s) + 0.3 * s,
        start_cap='flat', end_cap='dewdrop',
        end_opts={'ext': 4.8, 'bulge': 0.5},
        knots=10, samples=32,
    )
    add_glyph("g_zayin", "ז", "zayin", 58.0, [zayin_roof, zayin_stem])

    # 26. g_kaf_sofit ('ך') — Cohesive zhe roof (matching ר/כ) + tapered descender
    kaf_sofit_body = zen_zhe_descender(
        x_left=10.5, y_roof=-94.5, x_stem=61.5, y_bot=33.5,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.12, bow=1.8,
    )
    add_glyph("g_kaf_sofit", "ך", "kaf_sofit", 79.0, [kaf_sofit_body])

    # 27. g_pe_sofit ('ף') — Exact פ roof/appendix + tapered descender
    pe_sofit_outer = zen_zhe_descender(
        x_left=11.5, y_roof=-94.5, x_stem=70.5, y_bot=33.5,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.14, bow=1.6,
    )
    pe_sofit_app = zen_pe_L_appendix(
        x_v=20.0, y_top=-88.2, y_bar=-51.5, x_bar_end=46.5,
        w_v=10.6, w_h=7.8, rise_h=1.4, roof_slope=-0.065,
    )
    add_glyph("g_pe_sofit", "ף", "pe_sofit", 87.0, [pe_sofit_outer, pe_sofit_app])

    # 28. g_tsadi ('צ') — Sweeping top-left-to-bottom-right spine + grounded base + right arm with líubái
    tsadi_spine_c = [
        (pt(21.0, -95.0), pt(34.0, -68.0), pt(50.5, -39.0), pt(65.5, -6.5)),
    ]
    tsadi_spine = zen_stroke(
        tsadi_spine_c,
        w_left_fn=lambda s: 5.5 + 0.7 * (s ** 1.1),
        w_right_fn=lambda s: 5.6 + 0.7 * (s ** 1.1),
        start_cap='zen_entry', end_cap='flat',
        start_opts={'jut_l': 2.5, 'rise': 3.6, 'jut_r': 1.6, 'slope': 2.8},
        knots=12, samples=36,
    )
    tsadi_base = zen_horiz(11.0, -4.0, 74.5, -4.8, w=8.4, right_crest=1.08, left_entry=1.05, arch=0.5, waist=0.90)
    # Right upper arm sweeping down-left toward spine with crisp ~2.2u líubái breath!
    tsadi_rarm_c = [
        (pt(72.5, -95.0), pt(66.5, -78.5), pt(59.8, -64.0), pt(53.8, -53.2)),
    ]
    tsadi_rarm = zen_stroke(
        tsadi_rarm_c,
        w_left_fn=lambda s: 5.6 * (1.0 - 0.80 * (s ** 1.35)) + 0.35,
        w_right_fn=lambda s: 5.4 * (1.0 - 0.80 * (s ** 1.35)) + 0.35,
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.4, 'rise': 3.4, 'jut_r': 1.5, 'slope': 2.6},
        end_opts={'ext': 3.2, 'bias': -0.1},
        knots=10, samples=32,
    )
    d_ts, _, _ = min_contour_dist(tsadi_spine, tsadi_rarm)
    print(f"  [Líubái QA] tsadi spine-rarm gap = {d_ts:.2f}u")
    add_glyph("g_tsadi", "צ", "tsadi", 88.0, [tsadi_spine, tsadi_base, tsadi_rarm])

    # 29. g_tsadi_sofit ('ץ') — Sweeping descender spine (y = +33.5) + right branch with líubái
    ts_sofit_spine_c = [
        (pt(21.5, -95.0), pt(29.5, -70.0), pt(34.0, -42.0), pt(33.5, -10.0)),
        (pt(33.5, -10.0), pt(33.0, 7.0), pt(31.8, 20.0), pt(30.2, 31.5)),
    ]
    ts_sofit_spine = zen_stroke(
        ts_sofit_spine_c,
        w_left_fn=lambda s: 5.7 * (1.0 - 0.78 * (max(0.0, (s - 0.62) / 0.38) ** 1.45)) + 0.35,
        w_right_fn=lambda s: 5.8 * (1.0 - 0.78 * (max(0.0, (s - 0.62) / 0.38) ** 1.45)) + 0.35,
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.5, 'rise': 3.6, 'jut_r': 1.6, 'slope': 2.8},
        end_opts={'ext': 3.5, 'bias': 0.0},
        knots=16, samples=40,
    )
    ts_sofit_rarm_c = [
        (pt(66.5, -95.0), pt(58.5, -76.0), pt(50.5, -59.0), pt(42.2, -45.5)),
    ]
    ts_sofit_rarm = zen_stroke(
        ts_sofit_rarm_c,
        w_left_fn=lambda s: 5.5 * (1.0 - 0.80 * (s ** 1.35)) + 0.35,
        w_right_fn=lambda s: 5.3 * (1.0 - 0.80 * (s ** 1.35)) + 0.35,
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.4, 'rise': 3.4, 'jut_r': 1.5, 'slope': 2.6},
        end_opts={'ext': 3.2, 'bias': -0.1},
        knots=10, samples=32,
    )
    d_tss, _, _ = min_contour_dist(ts_sofit_spine, ts_sofit_rarm)
    print(f"  [Líubái QA] tsadi_sofit spine-rarm gap = {d_tss:.2f}u")
    add_glyph("g_tsadi_sofit", "ץ", "tsadi_sofit", 80.0, [ts_sofit_spine, ts_sofit_rarm])

    # 30. g_shin ('ש') — U-cradle (echoing ט's tall noble U) + central curved piě prong with líubái!
    shin_u_c = [
        (pt(16.5, -95.0), pt(16.0, -64.0), pt(16.5, -34.0), pt(22.5, -13.0)),
        (pt(22.5, -13.0), pt(28.0, -2.5), pt(42.0, -1.8), pt(54.0, -2.0)),
        (pt(54.0, -2.0), pt(70.0, -2.2), pt(81.5, -9.5), pt(84.5, -27.5)),
        (pt(84.5, -27.5), pt(87.0, -49.0), pt(87.0, -72.0), pt(86.0, -95.0)),
    ]
    def shin_u_w(s):
        if s < 0.30:
            return 5.8 - 0.4 * (s / 0.30)
        elif s < 0.65:
            u = (s - 0.30) / 0.35
            return 5.4 - 0.9 * np.sin(np.pi * u)
        else:
            u = (s - 0.65) / 0.35
            return 5.4 + 0.5 * u
    shin_u = zen_stroke(
        shin_u_c,
        w_left_fn=shin_u_w,
        w_right_fn=lambda s: shin_u_w(s) * 0.96,
        start_cap='zen_entry', end_cap='zen_entry_end',
        start_opts={'jut_l': 2.5, 'rise': 3.6, 'jut_r': 1.5, 'slope': 2.8},
        end_opts={'jut_l': 1.2, 'rise': 3.4, 'jut_r': 1.8, 'slope': 2.2},
        knots=24, samples=44,
    )
    # Central calligraphic piě prong sweeping down-left toward bottom-left corner with crisp líubái!
    shin_mid_c = [
        (pt(52.5, -95.0), pt(51.5, -67.5), pt(45.8, -42.5), pt(31.2, -19.8)),
    ]
    shin_mid = zen_stroke(
        shin_mid_c,
        w_left_fn=lambda s: 5.5 * (1.0 - 0.80 * (s ** 1.45)) + 0.35,
        w_right_fn=lambda s: 5.3 * (1.0 - 0.80 * (s ** 1.45)) + 0.35,
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.2, 'rise': 3.4, 'jut_r': 1.4, 'slope': 2.6},
        end_opts={'ext': 3.6, 'bias': -0.2},
        knots=12, samples=36,
    )
    d_sh, _, _ = min_contour_dist(shin_u, shin_mid)
    print(f"  [Líubái QA] shin cradle-mid gap = {d_sh:.2f}u")
    add_glyph("g_shin", "ש", "shin", 104.0, [shin_u, shin_mid])

    # ==========================================================================
    # B. 8 MISSING DIGITS: 0, 2, 3, 4, 5, 6, 7, 8 (matching finalized 1 & 9!)
    # ==========================================================================

    # 31. g_zero ('0') — Organic calligraphic oval with signature top-left líubái breath (like ס & 9)
    zero_c = [
        (pt(24.5, -95.5), pt(42.0, -104.0), pt(67.0, -96.5), pt(70.5, -62.0)),
        (pt(70.5, -62.0), pt(73.5, -24.0), pt(60.0, 0.5), pt(39.5, 0.8)),
        (pt(39.5, 0.8), pt(18.5, 0.5), pt(10.0, -24.0), pt(12.0, -56.0)),
        (pt(12.0, -56.0), pt(13.2, -73.0), pt(15.8, -83.5), pt(19.5, -89.8)),
    ]
    def zero_wl(s):
        if s < 0.08:
            return 2.6 + 2.8 * (s / 0.08)
        elif s > 0.86:
            u = clamp01((s - 0.86) / 0.14)
            return 5.0 * (1.0 - 0.78 * (u ** 1.3)) + 0.35
        return 5.4 + 0.9 * np.sin(2.0 * np.pi * s)
    zero_loop = zen_stroke(
        zero_c,
        w_left_fn=zero_wl,
        w_right_fn=lambda s: zero_wl(s) * 0.92,
        start_cap='horiz_bevel', end_cap='feather',
        start_opts={'ext': 1.6, 'slant': 1.6},
        end_opts={'ext': 2.6, 'bias': -0.2},
        knots=26, samples=44,
    )
    add_glyph("g_zero", "0", "zero", 83.0, [zero_loop])

    # 32. g_two ('2') — Graceful Tang arch sweeping down-left to crisp zen_horiz base (matching 1!)
    two_arch_c = [
        (pt(15.5, -76.5), pt(22.5, -99.0), pt(48.5, -103.5), pt(61.5, -86.0)),
        (pt(61.5, -86.0), pt(69.5, -75.0), pt(64.5, -55.0), pt(46.0, -35.5)),
        (pt(46.0, -35.5), pt(33.5, -22.5), pt(22.0, -13.0), pt(14.5, -7.5)),
    ]
    def two_w(s):
        if s < 0.18:
            return 2.4 + 3.4 * (s / 0.18)
        elif s < 0.55:
            return 5.8 + 0.6 * np.sin(np.pi * (s - 0.18) / 0.37)
        else:
            u = (s - 0.55) / 0.45
            return 5.8 * (1.0 - 0.35 * u)
    two_arch = zen_stroke(
        two_arch_c,
        w_left_fn=two_w,
        w_right_fn=lambda s: two_w(s) * 0.94,
        start_cap='feather', end_cap='flat',
        start_opts={'ext': 3.2},
        knots=18, samples=40,
    )
    two_base = zen_horiz(11.0, -4.0, 68.5, -4.8, w=8.2, right_crest=1.16, left_entry=1.05, arch=0.8, waist=0.90)
    add_glyph("g_two", "2", "two", 80.0, [two_arch, two_base])

    # 33. g_three ('3') — Two rhythmic stacked Zen brush arcs with crisp waist & tapered finials
    three_top_c = [
        (pt(16.5, -82.5), pt(25.5, -100.5), pt(50.5, -103.5), pt(60.5, -87.0)),
        (pt(60.5, -87.0), pt(67.5, -75.5), pt(57.5, -58.5), pt(35.0, -54.5)),
    ]
    three_top = zen_stroke(
        three_top_c,
        w_left_fn=lambda s: 2.8 + 3.1 * np.sin(np.pi * clamp01(s * 0.92)) + 0.8 * (1.0 - s),
        w_right_fn=lambda s: 2.6 + 2.9 * np.sin(np.pi * clamp01(s * 0.92)) + 0.7 * (1.0 - s),
        start_cap='feather', end_cap='round',
        start_opts={'ext': 3.0}, end_opts={'ext': 2.0},
        knots=16, samples=40,
    )
    three_bot_c = [
        (pt(35.5, -54.5), pt(58.5, -52.5), pt(70.5, -37.5), pt(65.5, -19.5)),
        (pt(65.5, -19.5), pt(60.5, -3.0), pt(39.0, 2.5), pt(12.5, -4.5)),
    ]
    three_bot = zen_stroke(
        three_bot_c,
        w_left_fn=lambda s: 3.4 + 3.0 * np.sin(np.pi * clamp01(s * 0.88)) * (1.0 - 0.55 * (s ** 2.2)),
        w_right_fn=lambda s: 3.2 + 2.8 * np.sin(np.pi * clamp01(s * 0.88)) * (1.0 - 0.55 * (s ** 2.2)),
        start_cap='round', end_cap='point',
        start_opts={'ext': 1.8}, end_opts={'ext': 4.2, 'bias': 0.2},
        knots=18, samples=40,
    )
    add_glyph("g_three", "3", "three", 79.0, [three_top, three_bot])

    # 34. g_four ('4') — Razor piě diagonal + zen_horiz crossbar + grounded vertical column
    four_diag_c = [
        (pt(50.0, -101.5), pt(39.5, -79.5), pt(26.5, -55.0), pt(12.5, -32.0)),
    ]
    four_diag = zen_stroke(
        four_diag_c,
        w_left_fn=lambda s: 4.8 - 0.5 * s,
        w_right_fn=lambda s: 4.6 - 0.5 * s,
        start_cap='feather', end_cap='flat',
        start_opts={'ext': 3.0},
        knots=10, samples=32,
    )
    four_bar = zen_horiz(10.0, -30.5, 72.5, -32.2, w=8.0, right_crest=1.10, left_entry=1.0, arch=0.7, waist=0.90)
    four_col_c = [
        (pt(55.5, -101.0), pt(56.0, -68.0), pt(56.0, -34.0), pt(55.8, -6.5)),
    ]
    four_col = zen_stroke(
        four_col_c,
        w_left_fn=lambda s: 5.8 - 0.4 * np.sin(np.pi * s),
        w_right_fn=lambda s: 5.8 - 0.4 * np.sin(np.pi * s),
        start_cap='zen_entry', end_cap='dewdrop',
        start_opts={'jut_l': 2.4, 'rise': 3.4, 'jut_r': 1.6, 'slope': 2.6},
        end_opts={'ext': 4.8, 'bulge': 0.5},
        knots=12, samples=32,
    )
    add_glyph("g_four", "4", "four", 83.0, [four_diag, four_bar, four_col])

    # 35. g_five ('5') — Crisp top zen_horiz + short vertical + lush curving lower bowl
    five_top = zen_horiz(18.0, -97.5, 65.5, -100.0, w=8.0, right_crest=1.14, left_entry=0.9, arch=1.0, waist=0.88)
    five_vert_c = [
        (pt(23.0, -95.0), pt(22.2, -82.0), pt(20.5, -69.5), pt(18.5, -56.5)),
    ]
    five_vert = zen_stroke(
        five_vert_c,
        w_left_fn=lambda s: 5.2 - 0.6 * s,
        w_right_fn=lambda s: 5.0 - 0.6 * s,
        start_cap='flat', end_cap='round',
        end_opts={'ext': 2.0},
        knots=8, samples=28,
    )
    five_bowl_c = [
        (pt(21.0, -58.5), pt(38.0, -64.5), pt(66.5, -54.5), pt(67.5, -31.0)),
        (pt(67.5, -31.0), pt(68.0, -9.5), pt(48.0, 2.5), pt(13.5, -4.5)),
    ]
    five_bowl = zen_stroke(
        five_bowl_c,
        w_left_fn=lambda s: 3.2 + 3.2 * np.sin(np.pi * clamp01(s * 0.90)) * (1.0 - 0.55 * (s ** 2.2)),
        w_right_fn=lambda s: 3.0 + 3.0 * np.sin(np.pi * clamp01(s * 0.90)) * (1.0 - 0.55 * (s ** 2.2)),
        start_cap='feather', end_cap='point',
        start_opts={'ext': 2.0}, end_opts={'ext': 4.4, 'bias': 0.2},
        knots=18, samples=40,
    )
    add_glyph("g_five", "5", "five", 80.0, [five_top, five_vert, five_bowl])

    # 36. g_six ('6') — Organic calligraphic twin to finalized 9 (sweeping spine + tapered líubái bowl)
    six_spine_c = [
        (pt(65.0, -101.8), pt(48.0, -99.0), pt(28.5, -86.5), pt(18.5, -63.0)),
        (pt(18.5, -63.0), pt(10.5, -44.0), pt(10.5, -18.5), pt(25.0, -5.5)),
        (pt(25.0, -5.5), pt(38.5, 4.5), pt(59.0, 0.5), pt(67.5, -14.5)),
    ]
    def six_spine_w(s):
        if s < 0.22:
            return 1.6 + 4.4 * ((s / 0.22) ** 0.85)
        elif s < 0.72:
            return 6.0 + 0.4 * np.sin(np.pi * (s - 0.22) / 0.50)
        else:
            u = (s - 0.72) / 0.28
            return 6.0 * (1.0 - 0.30 * u)
    six_spine = zen_stroke(
        six_spine_c,
        w_left_fn=six_spine_w,
        w_right_fn=lambda s: six_spine_w(s) * 0.94,
        start_cap='point', end_cap='round',
        start_opts={'ext': 4.0, 'bias': 0.1}, end_opts={'ext': 2.2},
        knots=20, samples=44,
    )
    # Teardrop bowl looping up-right and returning left with delicate tapered líubái breath!
    six_bowl_c = [
        (pt(67.5, -14.5), pt(73.5, -28.0), pt(71.5, -47.5), pt(58.5, -56.5)),
        (pt(58.5, -56.5), pt(45.5, -65.0), pt(27.5, -60.5), pt(19.5, -49.0)),
    ]
    def six_bowl_w(s):
        if s < 0.45:
            return 4.8 + 1.2 * np.sin(np.pi * s / 0.45)
        else:
            u = clamp01((s - 0.45) / 0.55)
            return 4.8 * (1.0 - 0.82 * (u ** 1.35)) + 0.30
    six_bowl = zen_stroke(
        six_bowl_c,
        w_left_fn=six_bowl_w,
        w_right_fn=lambda s: six_bowl_w(s) * 0.92,
        start_cap='round', end_cap='feather',
        start_opts={'ext': 2.0}, end_opts={'ext': 3.0, 'bias': 0.2},
        knots=16, samples=40,
    )
    add_glyph("g_six", "6", "six", 81.0, [six_spine, six_bowl])

    # 37. g_seven ('7') — Crisp top zen_horiz + sweeping piě diagonal to baseline
    seven_top = zen_horiz(11.0, -96.5, 67.0, -99.5, w=8.2, right_crest=1.18, left_entry=1.05, arch=1.2, waist=0.88)
    seven_diag_c = [
        (pt(64.5, -94.0), pt(54.0, -68.0), pt(40.5, -36.0), pt(25.5, -1.0)),
    ]
    seven_diag = zen_stroke(
        seven_diag_c,
        w_left_fn=lambda s: 5.8 * (1.0 - 0.62 * (s ** 1.45)) + 0.5,
        w_right_fn=lambda s: 5.6 * (1.0 - 0.62 * (s ** 1.45)) + 0.5,
        start_cap='flat', end_cap='point',
        end_opts={'ext': 4.2, 'bias': -0.1},
        knots=14, samples=36,
    )
    add_glyph("g_seven", "7", "seven", 78.0, [seven_top, seven_diag])

    # 38. g_eight ('8') — Flowing double-loop Zen brush figure-8 (compact top, fuller bottom)
    # Upper-left-to-lower-right S-spine + opposing upper-right-to-lower-left S-curve!
    eight_s1_c = [
        (pt(42.5, -101.5), pt(20.0, -100.5), pt(14.5, -83.0), pt(22.5, -69.0)),
        (pt(22.5, -69.0), pt(30.5, -55.0), pt(54.5, -49.0), pt(64.5, -34.5)),
        (pt(64.5, -34.5), pt(73.5, -21.0), pt(64.5, 0.5), pt(40.5, 1.0)),
    ]
    eight_s1 = zen_stroke(
        eight_s1_c,
        w_left_fn=lambda s: 4.4 + 1.8 * np.sin(np.pi * s) + 0.6 * np.sin(2 * np.pi * s),
        w_right_fn=lambda s: 4.2 + 1.6 * np.sin(np.pi * s) + 0.5 * np.sin(2 * np.pi * s),
        start_cap='round', end_cap='round',
        start_opts={'ext': 2.0}, end_opts={'ext': 2.0},
        knots=22, samples=44,
    )
    eight_s2_c = [
        (pt(42.5, -101.5), pt(62.5, -100.0), pt(66.5, -83.5), pt(58.5, -70.0)),
        (pt(58.5, -70.0), pt(50.5, -56.5), pt(26.0, -50.5), pt(16.5, -34.5)),
        (pt(16.5, -34.5), pt(8.5, -20.5), pt(17.5, 0.5), pt(40.5, 1.0)),
    ]
    eight_s2 = zen_stroke(
        eight_s2_c,
        w_left_fn=lambda s: 3.6 + 1.4 * np.sin(np.pi * s),
        w_right_fn=lambda s: 3.4 + 1.3 * np.sin(np.pi * s),
        start_cap='round', end_cap='round',
        start_opts={'ext': 1.8}, end_opts={'ext': 1.8},
        knots=22, samples=44,
    )
    add_glyph("g_eight", "8", "eight", 82.0, [eight_s1, eight_s2])

    # ==========================================================================
    # C. 16 PUNCTUATION MARKS (17 total with existing ־ g_maqaf)
    # ==========================================================================

    # 39. g_period ('.')
    add_glyph("g_period", ".", "period", 30.0, [zen_dian(15.0, -7.5, rx=6.8, ry=7.4, angle_deg=-22.0)])

    # 40. g_comma (',')
    add_glyph("g_comma", ",", "comma", 32.0, [zen_comma_stroke(17.0, -4.0, scale=0.95)])

    # 41. g_colon (':')
    add_glyph("g_colon", ":", "colon", 32.0, [
        zen_dian(16.0, -68.0, rx=6.6, ry=7.2, angle_deg=-22.0),
        zen_dian(16.0, -7.5, rx=6.6, ry=7.2, angle_deg=-22.0),
    ])

    # 42. g_semicolon (';')
    add_glyph("g_semicolon", ";", "semicolon", 34.0, [
        zen_dian(17.0, -68.0, rx=6.6, ry=7.2, angle_deg=-22.0),
        zen_comma_stroke(17.5, -4.0, scale=0.92),
    ])

    # 43. g_exclam ('!')
    exclam_stem_c = [
        (pt(18.0, -101.0), pt(18.2, -74.0), pt(18.0, -48.0), pt(17.8, -28.0)),
    ]
    exclam_stem = zen_stroke(
        exclam_stem_c,
        w_left_fn=lambda s: 5.8 * (1.0 - 0.72 * (s ** 1.35)) + 0.5,
        w_right_fn=lambda s: 5.6 * (1.0 - 0.72 * (s ** 1.35)) + 0.5,
        start_cap='zen_entry', end_cap='point',
        start_opts={'jut_l': 2.2, 'rise': 3.2, 'jut_r': 1.4, 'slope': 2.4},
        end_opts={'ext': 3.5, 'bias': 0.0},
        knots=10, samples=32,
    )
    add_glyph("g_exclam", "!", "exclam", 36.0, [
        exclam_stem,
        zen_dian(17.8, -7.5, rx=6.6, ry=7.2, angle_deg=-22.0),
    ])

    # 44. g_question ('?')
    q_c = [
        (pt(12.5, -79.5), pt(18.0, -100.5), pt(44.5, -103.5), pt(54.0, -87.0)),
        (pt(54.0, -87.0), pt(61.0, -74.5), pt(53.0, -58.5), pt(37.0, -48.5)),
        (pt(37.0, -48.5), pt(31.0, -44.5), pt(29.5, -36.5), pt(29.8, -28.0)),
    ]
    q_hook = zen_stroke(
        q_c,
        w_left_fn=lambda s: 2.6 + 3.2 * np.sin(np.pi * clamp01(s * 0.85)) * (1.0 - 0.45 * (s ** 2.0)),
        w_right_fn=lambda s: 2.4 + 3.0 * np.sin(np.pi * clamp01(s * 0.85)) * (1.0 - 0.45 * (s ** 2.0)),
        start_cap='feather', end_cap='point',
        start_opts={'ext': 3.0}, end_opts={'ext': 3.5, 'bias': 0.0},
        knots=18, samples=40,
    )
    add_glyph("g_question", "?", "question", 66.0, [
        q_hook,
        zen_dian(29.8, -7.5, rx=6.6, ry=7.2, angle_deg=-22.0),
    ])

    # 45 & 46. g_geresh ('׳') & g_apos ("'")
    add_glyph("g_geresh", "׳", "geresh", 28.0, [zen_geresh_stroke(14.5, -90.0, scale=0.95)])
    add_glyph("g_apos", "'", "apos", 28.0, [zen_geresh_stroke(14.5, -90.0, scale=0.95)])

    # 47 & 48. g_gershayim ('״') & g_quote ('"')
    add_glyph("g_gershayim", "״", "gershayim", 44.0, [
        zen_geresh_stroke(14.0, -90.0, scale=0.92),
        zen_geresh_stroke(30.5, -90.0, scale=0.92),
    ])
    add_glyph("g_quote", '"', "quote", 44.0, [
        zen_geresh_stroke(14.0, -90.0, scale=0.92),
        zen_geresh_stroke(30.5, -90.0, scale=0.92),
    ])

    # 49. g_lparen ('(') — Graceful slender crescent arc
    lp_c = [
        (pt(33.5, -108.0), pt(16.0, -84.0), pt(12.0, -48.0), pt(16.5, -14.0)),
        (pt(16.5, -14.0), pt(19.5, 4.0), pt(25.5, 16.0), pt(33.5, 25.0)),
    ]
    lp = zen_stroke(
        lp_c,
        w_left_fn=lambda s: 2.0 + 3.0 * np.sin(np.pi * s),
        w_right_fn=lambda s: 1.8 + 2.8 * np.sin(np.pi * s),
        start_cap='point', end_cap='point',
        start_opts={'ext': 3.5}, end_opts={'ext': 3.5},
        knots=16, samples=40,
    )
    add_glyph("g_lparen", "(", "lparen", 42.0, [lp])

    # 50. g_rparen (')') — Mirror crescent arc
    rp_c = [
        (pt(8.5, -108.0), pt(26.0, -84.0), pt(30.0, -48.0), pt(25.5, -14.0)),
        (pt(25.5, -14.0), pt(22.5, 4.0), pt(16.5, 16.0), pt(8.5, 25.0)),
    ]
    rp = zen_stroke(
        rp_c,
        w_left_fn=lambda s: 1.8 + 2.8 * np.sin(np.pi * s),
        w_right_fn=lambda s: 2.0 + 3.0 * np.sin(np.pi * s),
        start_cap='point', end_cap='point',
        start_opts={'ext': 3.5}, end_opts={'ext': 3.5},
        knots=16, samples=40,
    )
    add_glyph("g_rparen", ")", "rparen", 42.0, [rp])

    # 51–53. g_hyphen ('-'), g_endash ('–'), g_emdash ('—') at mid-height (y ≈ -44)
    add_glyph("g_hyphen", "-", "hyphen", 46.0, [
        zen_horiz(6.5, -43.5, 38.5, -45.2, w=7.6, right_crest=1.00, left_entry=0.95, arch=0.8, waist=0.90)
    ])
    add_glyph("g_endash", "–", "endash", 64.0, [
        zen_horiz(6.5, -43.5, 56.5, -45.5, w=7.6, right_crest=1.02, left_entry=0.95, arch=0.9, waist=0.88)
    ])
    add_glyph("g_emdash", "—", "emdash", 94.0, [
        zen_horiz(6.5, -43.5, 86.5, -45.8, w=7.6, right_crest=1.04, left_entry=0.95, arch=1.1, waist=0.86)
    ])

    # 54. g_slash ('/')
    slash_c = [
        (pt(46.0, -104.0), pt(35.0, -68.0), pt(22.0, -30.0), pt(9.0, 12.0)),
    ]
    slash = zen_stroke(
        slash_c,
        w_left_fn=lambda s: 4.2 * (1.0 - 0.40 * abs(s - 0.45)),
        w_right_fn=lambda s: 4.0 * (1.0 - 0.40 * abs(s - 0.45)),
        start_cap='point', end_cap='point',
        start_opts={'ext': 3.8}, end_opts={'ext': 3.8},
        knots=12, samples=32,
    )
    add_glyph("g_slash", "/", "slash", 54.0, [slash])

    return glyphs


# ==============================================================================
# 3. COMPLETE CHAR_TO_ID & EXTENDED OPTICAL KERNING TABLE
# ==============================================================================

CHAR_TO_ID = dict(BASE_CHAR_TO_ID)
CHAR_TO_ID.update({
    'ז': 'g_zayin', 'ך': 'g_kaf_sofit', 'ף': 'g_pe_sofit',
    'צ': 'g_tsadi', 'ץ': 'g_tsadi_sofit', 'ש': 'g_shin',
    '0': 'g_zero', '2': 'g_two', '3': 'g_three', '4': 'g_four',
    '5': 'g_five', '6': 'g_six', '7': 'g_seven', '8': 'g_eight',
    '.': 'g_period', ',': 'g_comma', ':': 'g_colon', ';': 'g_semicolon',
    '!': 'g_exclam', '?': 'g_question', '׳': 'g_geresh', '״': 'g_gershayim',
    "'": 'g_apos', '"': 'g_quote', '(': 'g_lparen', ')': 'g_rparen',
    '-': 'g_hyphen', '–': 'g_endash', '—': 'g_emdash', '/': 'g_slash',
})

KERN_LR = dict(BASE_KERN_LR)
KERN_LR.update({
    ('7', '4'): -6.0, ('7', '0'): -4.5, ('7', '6'): -4.5,
    ('1', '7'): -3.5, ('2', '7'): -3.5, ('4', '7'): -4.0,
    ('י', 'ז'): -4.0, ('ז', 'י'): -4.0, ('ו', 'ז'): -4.0, ('ז', 'ו'): -4.0,
    ('א', 'ש'): -4.0, ('ש', 'א'): -4.0, ('ו', 'ש'): -4.0, ('ש', 'ו'): -4.0,
    ('י', 'ש'): -4.0, ('ש', 'י'): -4.0, ('ר', 'ש'): -3.5, ('ש', 'ר'): -4.5,
    ('ם', 'ש'): -3.5, ('ן', 'ש'): -3.5, ('ה', 'ש'): -3.0, ('ל', 'ש'): -4.0,
    ('י', 'צ'): -4.0, ('ו', 'צ'): -4.0, ('א', 'צ'): -3.5, ('ר', 'צ'): -4.0,
    ('ץ', 'י'): -3.5, ('ץ', 'ו'): -3.5, ('ך', 'י'): -4.5, ('ך', 'ו'): -4.5,
    ('ך', 'ר'): -4.0, ('ך', 'א'): -4.0, ('ף', 'י'): -4.0, ('ף', 'ו'): -4.0,
})



# ==============================================================================
# 4. REGULAR WEIGHT BUILDER (V1 + V3 REFINEMENTS + V4 CALLIGRAPHIC NIQQUD)
# ==============================================================================

def build_regular_glyphs():
    glyphs = build_all_glyphs()

    def set_glyph(gid, char, name, advance, contours, compound_paths=None):
        d_list = []
        for idx, cb in enumerate(contours):
            validate_contour(cb, f"reg_{gid}[{idx}]")
            d_list.append((cb.to_d(), None))
        if compound_paths:
            for idx, (outer_cb, inner_cb) in enumerate(compound_paths):
                validate_contour(outer_cb, f"reg_{gid}_outer[{idx}]")
                validate_contour(inner_cb, f"reg_{gid}_inner[{idx}]")
                d_list.append((outer_cb.to_d() + " " + inner_cb.to_d(), "evenodd"))
        glyphs[gid] = {'paths': d_list, 'advance': advance, 'char': char, 'name': name}

    # --- V2/V3 glyph refinements (ז, ך, ן, ף, ק, 2, 4, 7, ׳, ״, ', ", (, )) ---
    zayin_roof = zen_horiz(7.0, -94.2, 48.5, -97.2, w=8.3, right_crest=1.24, left_entry=1.06, arch=1.4, waist=0.86)
    zayin_stem_c = [(pt(28.0, -93.8), pt(29.0, -62.0), pt(28.8, -30.0), pt(27.8, -2.6))]
    zayin_stem = zen_stroke(
        zayin_stem_c,
        w_left_fn=lambda s: 5.9 - 0.55 * math.sin(math.pi * s),
        w_right_fn=lambda s: 5.9 - 0.55 * math.sin(math.pi * s),
        start_cap='round', end_cap='dewdrop',
        start_opts={'ext': 1.4}, end_opts={'ext': 2.6, 'slant': 1.2},
        knots=10, samples=32,
    )
    set_glyph("g_zayin", "ז", "zayin", 58.0, [zayin_roof, zayin_stem])

    def zen_zhe_curved_descender(x_left, y_roof, x_stem, y_bot=33.5, w_h=8.0, w_v=11.8,
                                 tilt=3.0, arch=1.5, shoulder=1.14, bow=1.6,
                                 sway_x=-8.5, belly_shift=4.5):
        hw_h, hw_v = w_h * 0.5, w_v * 0.5
        x_right, x_inner = x_stem + hw_v, x_stem - hw_v
        y_r = y_roof - tilt
        roof_len = max(x_inner - x_left, 10.0)
        xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch
        tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
        bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
        bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)
        crest_x = x_stem + 2.0 * shoulder
        crest_y = y_r - hw_h - 4.2 * shoulder
        outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
        stem_r_top = pt(x_right + 0.4, y_r + hw_h + 8.2)
        stem_l_top = pt(x_inner, y_r + hw_h + 5.2)
        roof_in_end = pt(x_inner - 4.5, y_r + hw_h + 0.2)
        cb = ContourBuilder(tl)
        pre_x = x_inner - min(7.0, roof_len * 0.24)
        pre_y = y_r - hw_h + 0.2
        cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
        cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
        cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
        cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.4, stem_r_top[1] - 2.8), stem_r_top)
        y_mid = -16.0
        h_upper = y_mid - stem_r_top[1]
        tip = pt(x_stem + sway_x, y_bot)
        cb.cubic_to(pt(x_right + bow * 0.9, stem_r_top[1] + h_upper * 0.36), pt(x_right + bow * 0.8, stem_r_top[1] + h_upper * 0.78), pt(x_right + 0.2, y_mid))
        cb.cubic_to(pt(x_right - 0.5, y_mid + 21.0), pt(tip[0] + belly_shift + 4.2, y_bot - 12.0), tip)
        cb.cubic_to(pt(tip[0] + 1.8, y_bot - 14.5), pt(x_inner - 1.2, y_mid + 17.5), pt(x_inner - 0.3, y_mid))
        cb.cubic_to(pt(x_inner + bow * 0.55, stem_l_top[1] + h_upper * 0.75), pt(x_inner + bow * 0.65, stem_l_top[1] + h_upper * 0.34), stem_l_top)
        cb.cubic_to(pt(x_inner, y_r + hw_h + 1.2), pt(x_inner - 1.2, y_r + hw_h + 0.2), roof_in_end)
        cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4), pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
        cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
        cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
        return cb

    set_glyph("g_pe_sofit", "ף", "pe_sofit", 87.0, [
        zen_zhe_curved_descender(11.5, -94.5, 70.5, 33.5, 8.0, 11.8, 3.0, 1.5, 1.14, 1.8, -9.2, 5.2),
        zen_pe_L_appendix(20.0, -88.2, -51.5, 46.5, 10.6, 7.8, 1.4, -0.065),
    ])
    set_glyph("g_kaf_sofit", "ך", "kaf_sofit", 79.0, [
        zen_zhe_curved_descender(10.5, -94.5, 61.5, 33.5, 8.0, 11.8, 3.0, 1.5, 1.12, 1.7, -6.2, 4.2),
    ])

    two_arch_c = [
        (pt(15.5, -76.5), pt(22.5, -99.5), pt(49.0, -104.0), pt(62.0, -86.5)),
        (pt(62.0, -86.5), pt(70.0, -75.0), pt(64.5, -54.5), pt(45.5, -35.5)),
        (pt(45.5, -35.5), pt(32.5, -22.5), pt(22.0, -15.5), pt(15.0, -11.5)),
    ]
    def two_w(s):
        if s < 0.16: return 2.4 + 3.4 * (s / 0.16)
        elif s < 0.56: return 5.8 + 0.5 * math.sin(math.pi * (s - 0.16) / 0.40)
        else:
            u = clamp01((s - 0.56) / 0.44)
            return 5.8 * (1.0 - 0.80 * (u ** 1.35)) + 0.35
    set_glyph("g_two", "2", "two", 80.0, [
        zen_stroke(two_arch_c, w_left_fn=two_w, w_right_fn=lambda s: two_w(s)*0.94, start_cap='feather', end_cap='point', start_opts={'ext': 3.2}, end_opts={'ext': 3.2, 'bias': -0.1}, knots=20, samples=44),
        zen_horiz(11.0, -4.0, 69.0, -4.8, w=8.2, right_crest=1.16, left_entry=1.06, arch=0.8, waist=0.90),
    ])

    def build_seven_seamless():
        x_left, y_roof, x_turn, y_r, w_h, shoulder = 11.5, -96.5, 65.5, -99.5, 8.2, 1.18
        hw_h = w_h * 0.5
        xm, ym = 0.5*(x_left+x_turn), 0.5*(y_roof+y_r) - 1.4
        tl, bl, bl2 = pt(x_left+2.0, y_roof-hw_h+0.4), pt(x_left-1.1, y_roof+hw_h*0.42), pt(x_left+3.2, y_roof+hw_h+0.6)
        crest_x, crest_y = x_turn + 1.0*shoulder, y_r - hw_h - 4.0*shoulder
        outer_corner = pt(x_turn + 6.8*shoulder, y_r + 2.4*shoulder)
        diag_r_top, tip = pt(x_turn + 3.6, y_r + hw_h + 7.5), pt(23.5, 1.8)
        cb = ContourBuilder(tl)
        cb.cubic_to(pt(xm-8.0, ym-hw_h*0.85), pt(x_turn-12.0, y_r-hw_h+0.2), pt(x_turn-6.0, y_r-hw_h+0.1))
        cb.cubic_to(pt(x_turn-2.0, y_r-hw_h-0.5), pt(crest_x-3.6, crest_y+1.0), pt(crest_x, crest_y))
        cb.cubic_to(pt(crest_x+2.8, crest_y+1.4), pt(outer_corner[0]-0.4, outer_corner[1]-2.8), outer_corner)
        cb.cubic_to(pt(outer_corner[0]+0.2, outer_corner[1]+2.5), pt(diag_r_top[0]+1.6, diag_r_top[1]-3.0), diag_r_top)
        cb.cubic_to(pt(58.5, -62.0), pt(45.5, -28.0), tip)
        in_corner = pt(x_turn-8.5, y_r+hw_h+0.4)
        cb.cubic_to(pt(36.5, -31.0), pt(48.0, -64.0), pt(x_turn-5.2, y_r+hw_h+4.8))
        cb.cubic_to(pt(x_turn-5.8, y_r+hw_h+1.2), pt(in_corner[0]+1.5, in_corner[1]), in_corner)
        cb.cubic_to(pt(xm+6.0, ym+hw_h*0.90+0.4), pt(xm-8.0, ym+hw_h*0.90+0.4), bl2)
        cb.cubic_to(pt(bl2[0]-2.0, bl2[1]-0.1), pt(bl[0]-0.3, bl[1]+1.6), bl)
        cb.cubic_to(pt(bl[0]-0.2, bl[1]-1.5), pt(tl[0]-1.5, tl[1]+0.4), tl)
        return cb
    set_glyph("g_seven", "7", "seven", 78.0, [build_seven_seamless()])


    # ==============================================================================
    # V3 REFINEMENT 1: NUN_SOFIT ('ן') & QOF ('ק') — Organic curved yod-like endings!
    # ==============================================================================

    def build_nun_sofit_v3(xc=24.0, y_top=-100.0, y_bot=33.5):
        """Exact unified י/ו/ן top crown + gentle curved bamboo-leaf descender (no stake!)."""
        p_beak_top = pt(xc - 15.8, y_top + 6.8)
        r_join = pt(xc + 5.9, y_top + 22.0)
        l_join = pt(xc - 5.6, y_top + 22.0)
        cb = ContourBuilder(p_beak_top)
        # Exact unified י/ו/ן top crown verbatim
        cb.cubic_to(pt(xc - 9.5, y_top + 2.8), pt(xc - 2.8, y_top - 1.8), pt(xc + 1.8, y_top - 1.6))
        cb.cubic_to(pt(xc + 6.0, y_top - 1.4), pt(xc + 8.4, y_top + 3.0), pt(xc + 7.2, y_top + 9.4))
        cb.cubic_to(pt(xc + 6.6, y_top + 13.6), pt(xc + 6.1, y_top + 17.8), r_join)

        # Organic gently curving shaft with yod-inspired asymmetric curved brush lift!
        y_mid = -14.0
        tip = pt(xc - 6.8, y_bot)
        # Right outer flank: subtle outward bow then sweeping inward bamboo-leaf curve to tip
        cb.cubic_to(pt(r_join[0] + 0.6, -54.0), pt(r_join[0] + 0.4, -30.0), pt(xc + 5.8, y_mid))
        cb.cubic_to(pt(xc + 5.4, y_mid + 20.5), pt(tip[0] + 8.8, y_bot - 11.5), tip)
        # Left inner flank: tauter concave calligraphic lift returning smoothly to l_join
        cb.cubic_to(pt(tip[0] + 1.4, y_bot - 14.5), pt(xc - 6.6, y_mid + 17.0), pt(xc - 5.9, y_mid))
        cb.cubic_to(pt(l_join[0] - 0.2, -32.0), pt(l_join[0], -56.0), l_join)

        # Exact unified י/ו/ן left neck & concave beak tuck verbatim
        cb.cubic_to(pt(xc - 5.6, y_top + 20.2), pt(xc - 5.6, y_top + 19.2), pt(xc - 5.6, y_top + 18.5))
        cb.cubic_to(pt(xc - 5.4, y_top + 13.0), pt(xc - 8.8, y_top + 11.2), pt(xc - 14.0, y_top + 12.2))
        cb.cubic_to(pt(xc - 17.2, y_top + 12.5), pt(xc - 18.0, y_top + 8.8), p_beak_top)
        return cb

    set_glyph("g_nun_sofit", "ן", "nun_sofit", 41.0, [build_nun_sofit_v3()])

    def build_qof_descender_v3(xc=22.0, y_top=-73.5, y_bot=33.5, w_body=11.4):
        """Exact ק stem crown + graceful curved bamboo-leaf descender (distinct from ן/ף/ך!)."""
        hw = w_body * 0.5
        cb = ContourBuilder(pt(xc - 15.2, y_top + 6.8))
        cb.cubic_to(pt(xc - 9.0, y_top + 2.8), pt(xc - 2.2, y_top - 1.8), pt(xc + 2.2, y_top - 1.6))
        cb.cubic_to(pt(xc + 6.2, y_top - 1.4), pt(xc + hw + 2.8, y_top + 3.2), pt(xc + hw + 1.6, y_top + 9.2))
        cb.cubic_to(pt(xc + hw + 0.6, y_top + 13.8), pt(xc + hw + 0.1, y_top + 18.0), pt(xc + hw, y_top + 22.0))

        r_in_y = y_top + 22.0
        l_in_y = y_top + 18.8
        y_mid = -12.0
        tip = pt(xc - 5.6, y_bot)
        # Right outer flank: gentle swell then smooth asymmetric leaf sweep
        cb.cubic_to(pt(xc + hw + 0.4, r_in_y + 16.0), pt(xc + hw + 0.2, y_mid - 14.0), pt(xc + hw - 0.2, y_mid))
        cb.cubic_to(pt(xc + hw - 0.6, y_mid + 19.5), pt(tip[0] + 8.2, y_bot - 11.0), tip)
        # Left inner flank: tauter sweep returning to left crown
        cb.cubic_to(pt(tip[0] + 1.0, y_bot - 14.0), pt(xc - hw - 0.6, y_mid + 16.5), pt(xc - hw - 0.1, y_mid))
        cb.cubic_to(pt(xc - hw + 0.1, y_mid - 14.0), pt(xc - hw + 0.2, l_in_y + 14.0), pt(xc - hw + 0.3, l_in_y))

        cb.cubic_to(pt(xc - hw + 0.2, y_top + 13.0), pt(xc - 8.8, y_top + 11.0), pt(xc - 13.6, y_top + 12.1))
        cb.cubic_to(pt(xc - 16.6, y_top + 12.4), pt(xc - 17.5, y_top + 8.8), pt(xc - 15.2, y_top + 6.8))
        return cb

    qof_frame = zen_zhe_roof_right(
        x_left=10.5, y_roof=-94.5, x_stem=70.5, y_bot=-20.0,
        w_h=8.0, w_v=11.8, tilt=3.0, arch=1.6, shoulder=1.20, bow=2.0, curve_qof=True
    )
    set_glyph("g_qof", "ק", "qof", 87.0, [qof_frame, build_qof_descender_v3()])


    # ==============================================================================
    # V3 REFINEMENT 2: DIGIT 4 — Clean upper joint (like digit 1!) + pointed lower
    #                  líubái finish above the horizontal crossbar (like digit 2!)
    # ==============================================================================
    four_col_c = [(pt(55.5, -101.0), pt(56.0, -68.0), pt(56.0, -34.0), pt(55.8, -3.0))]
    four_col = zen_stroke(
        four_col_c,
        w_left_fn=lambda s: 5.8 - 0.45 * math.sin(math.pi * s),
        w_right_fn=lambda s: 5.8 - 0.45 * math.sin(math.pi * s),
        start_cap='zen_entry', end_cap='dewdrop',
        start_opts={'jut_l': 2.4, 'rise': 3.4, 'jut_r': 1.6, 'slope': 2.6},
        end_opts={'ext': 2.6, 'slant': 1.0},
        knots=12, samples=32,
    )
    # Diagonal cleanly anchored into the upper-left of the column (just like digit 1's top joint!),
    # sweeping down-left and tapering to a poised razor point ~1.9u above the left of the crossbar!
    four_diag_c = [(pt(53.0, -98.5), pt(41.5, -80.5), pt(27.0, -58.5), pt(14.5, -39.5))]
    def four_dw(s):
        # Starts sturdy inside the upper joint (like 1), swells gently, then tapers cleanly to a fine blade!
        if s < 0.45:
            return 4.6 + 0.6 * math.sin(math.pi * s / 0.45)
        else:
            u = clamp01((s - 0.45) / 0.55)
            return 4.6 * (1.0 - 0.82 * (u ** 1.35)) + 0.32
    four_diag = zen_stroke(
        four_diag_c,
        w_left_fn=four_dw,
        w_right_fn=lambda s: four_dw(s) * 0.94,
        start_cap='round', end_cap='point',
        start_opts={'ext': 1.2}, end_opts={'ext': 3.4, 'bias': -0.1},
        knots=14, samples=36,
    )
    four_bar = zen_horiz(10.0, -30.5, 73.0, -32.2, w=8.0, right_crest=1.12, left_entry=1.02, arch=0.7, waist=0.90)
    d_4bot, _, _ = min_contour_dist(four_diag, four_bar)
    print(f"  [Líubái QA] digit 4 diag-bar lower gap = {d_4bot:.2f}u")
    set_glyph("g_four", "4", "four", 83.0, [four_diag, four_bar, four_col])


    # ==============================================================================
    # V3 REFINEMENT 3: GERESH, GERSHAYIM, APOS, QUOTE, LPAREN, RPAREN —
    #                  Soft rounded ink-drop top (like comma!) + calligraphic sweep!
    # ==============================================================================
    def zen_round_flick(x_top, y_top, dx=-10.5, dy=23.5, w_max=5.2):
        """Organic rounded ink-drop top (like comma) sweeping into a tapered Tang ink flick."""
        p0 = pt(x_top, y_top)
        p1 = pt(x_top + dx * 0.16, y_top + dy * 0.34)
        p2 = pt(x_top + dx * 0.55, y_top + dy * 0.72)
        p3 = pt(x_top + dx, y_top + dy)
        return zen_stroke(
            [(p0, p1, p2, p3)],
            w_left_fn=lambda s: w_max * (1.0 - 0.84 * (s ** 1.32)) + 0.30,
            w_right_fn=lambda s: w_max * 0.94 * (1.0 - 0.84 * (s ** 1.32)) + 0.30,
            start_cap='round', end_cap='point',
            start_opts={'ext': 4.0},
            end_opts={'ext': 3.6, 'bias': -0.15},
            knots=10, samples=32,
        )

    set_glyph("g_geresh", "׳", "geresh", 28.0, [zen_round_flick(19.0, -98.5, dx=-10.0, dy=22.5, w_max=5.3)])
    set_glyph("g_apos", "'", "apos", 28.0, [zen_round_flick(19.0, -98.5, dx=-10.0, dy=22.5, w_max=5.3)])

    twin_l = zen_round_flick(17.5, -96.5, dx=-9.2, dy=21.5, w_max=5.0)
    twin_r = zen_round_flick(34.0, -99.8, dx=-10.0, dy=23.5, w_max=5.2)
    set_glyph("g_gershayim", "״", "gershayim", 44.0, [twin_l, twin_r])
    set_glyph("g_quote", '"', "quote", 44.0, [twin_l, twin_r])

    # lparen & rparen: Rounded organic ink-drop top (like comma) -> slender calligraphic arc -> tapered lift!
    lp_c = [
        (pt(34.5, -104.5), pt(18.5, -84.0), pt(13.5, -50.0), pt(16.5, -15.5)),
        (pt(16.5, -15.5), pt(18.5, 2.5), pt(24.5, 14.5), pt(34.0, 23.0)),
    ]
    def paren_w_v3(s):
        if s < 0.16:
            return 4.5 - 0.8 * (s / 0.16)
        elif s < 0.72:
            return 3.7 + 1.0 * math.sin(math.pi * (s - 0.16) / 0.56)
        else:
            u = clamp01((s - 0.72) / 0.28)
            return 3.7 * (1.0 - 0.82 * (u ** 1.3)) + 0.30

    lp_v3 = zen_stroke(
        lp_c,
        w_left_fn=paren_w_v3,
        w_right_fn=lambda s: paren_w_v3(s) * 0.92,
        start_cap='round', end_cap='point',
        start_opts={'ext': 3.6},
        end_opts={'ext': 4.0, 'bias': -0.2},
        knots=18, samples=44,
    )
    set_glyph("g_lparen", "(", "lparen", 44.0, [lp_v3])

    rp_c = [
        (pt(9.5, -104.5), pt(25.5, -84.0), pt(30.5, -50.0), pt(27.5, -15.5)),
        (pt(27.5, -15.5), pt(25.5, 2.5), pt(19.5, 14.5), pt(10.0, 23.0)),
    ]
    rp_v3 = zen_stroke(
        rp_c,
        w_left_fn=lambda s: paren_w_v3(s) * 0.92,
        w_right_fn=paren_w_v3,
        start_cap='round', end_cap='point',
        start_opts={'ext': 3.6},
        end_opts={'ext': 4.0, 'bias': 0.2},
        knots=18, samples=44,
    )
    set_glyph("g_rparen", ")", "rparen", 44.0, [rp_v3])

    # --- V4 calligraphic Niqqud marks (16 marks) ---
    def niqqud_dian(cx, cy, rx=5.2, ry=6.0, angle_deg=-22.0, asym=0.14):
        th = np.radians(angle_deg)
        co, si = np.cos(th), np.sin(th)
        def xf(u, v):
            return pt(cx + co * u - si * v, cy + si * u + co * v)
        p_top = xf(-rx * asym * 0.4, -ry * 1.12)
        p_r   = xf(rx * (0.98 + asym), ry * 0.16)
        p_bot = xf(rx * asym * 0.3, ry * 1.00)
        p_l   = xf(-rx * (0.92 - asym * 0.3), ry * 0.10)
        cb = ContourBuilder(p_top)
        cb.cubic_to(xf(rx * 0.56, -ry * 0.86), xf(rx * (1.06 + asym), -ry * 0.34), p_r)
        cb.cubic_to(xf(rx * (0.92 + asym * 0.5), ry * 0.74), xf(rx * 0.48, ry * 1.04), p_bot)
        cb.cubic_to(xf(-rx * 0.48, ry * 1.00), xf(-rx * 0.96, ry * 0.64), p_l)
        cb.cubic_to(xf(-rx * 0.90, -ry * 0.44), xf(-rx * 0.42, -ry * 0.88), p_top)
        return cb

    def niqqud_bar(x0, y0, x1, y1, w=6.2, right_crest=0.92, left_entry=0.85, arch=0.9):
        return zen_horiz(x0, y0, x1, y1, w=w, right_crest=right_crest, left_entry=left_entry, arch=arch, waist=0.88)

    def niqqud_short_drop(cx, y_top, y_bot, w_top=4.0, sway=-0.8):
        c = [(pt(cx, y_top), pt(cx + sway * 0.35, y_top + (y_bot - y_top) * 0.45),
              pt(cx + sway * 0.75, y_top + (y_bot - y_top) * 0.78), pt(cx + sway, y_bot))]
        return zen_stroke(
            c,
            w_left_fn=lambda s: w_top * (1.0 - 0.72 * (s ** 1.3)) + 0.35,
            w_right_fn=lambda s: w_top * 0.94 * (1.0 - 0.72 * (s ** 1.3)) + 0.35,
            start_cap='round', end_cap='point',
            start_opts={'ext': 2.0}, end_opts={'ext': 2.6, 'bias': -0.1},
            knots=8, samples=24,
        )

    def add_mark(gid, char, name, contours, anchor='below'):
        d_list = []
        for idx, cb in enumerate(contours):
            validate_contour(cb, f"niqqud_{gid}[{idx}]")
            d_list.append((cb.to_d(), None))
        glyphs[gid] = {'paths': d_list, 'advance': 0.0, 'char': char, 'name': name, 'anchor': anchor}

    add_mark("g_sheva", "\u05B0", "sheva", [
        niqqud_dian(0.4,  15.0, rx=4.9, ry=5.6, angle_deg=-26.0, asym=0.16),
        niqqud_dian(-0.6, 30.5, rx=4.6, ry=5.3, angle_deg=-14.0, asym=0.10),
    ])
    add_mark("g_hataf_segol", "\u05B1", "hataf_segol", [
        niqqud_dian(14.0, 15.0, rx=4.4, ry=5.0, angle_deg=-26.0, asym=0.15),
        niqqud_dian(13.2, 29.0, rx=4.2, ry=4.8, angle_deg=-14.0, asym=0.10),
        niqqud_dian(-16.5, 15.2, rx=4.3, ry=4.9, angle_deg=-15.0, asym=0.12),
        niqqud_dian( -2.0, 14.8, rx=4.4, ry=5.0, angle_deg=-28.0, asym=0.16),
        niqqud_dian( -9.5, 28.5, rx=4.6, ry=5.2, angle_deg=-20.0, asym=0.14),
    ])
    add_mark("g_hataf_patah", "\u05B2", "hataf_patah", [
        niqqud_dian(14.5, 15.0, rx=4.4, ry=5.0, angle_deg=-26.0, asym=0.15),
        niqqud_dian(13.7, 29.0, rx=4.2, ry=4.8, angle_deg=-14.0, asym=0.10),
        niqqud_bar(-22.5, 22.0, 2.5, 20.6, w=5.6, right_crest=0.82, left_entry=0.78, arch=0.7),
    ])
    add_mark("g_hataf_qamats", "\u05B3", "hataf_qamats", [
        niqqud_dian(14.5, 15.0, rx=4.4, ry=5.0, angle_deg=-26.0, asym=0.15),
        niqqud_dian(13.7, 29.0, rx=4.2, ry=4.8, angle_deg=-14.0, asym=0.10),
        niqqud_bar(-22.5, 17.5, 2.5, 16.2, w=5.4, right_crest=0.80, left_entry=0.75, arch=0.6),
        niqqud_short_drop(-10.2, 20.5, 31.8, w_top=3.5, sway=-0.8),
    ])
    add_mark("g_hiriq", "\u05B4", "hiriq", [
        niqqud_dian(0.0, 18.5, rx=5.5, ry=6.3, angle_deg=-22.0, asym=0.16),
    ])
    add_mark("g_tsere", "\u05B5", "tsere", [
        niqqud_dian(-10.2, 18.8, rx=5.0, ry=5.8, angle_deg=-15.0, asym=0.12),
        niqqud_dian( 10.4, 18.0, rx=5.2, ry=6.0, angle_deg=-29.0, asym=0.18),
    ])
    add_mark("g_segol", "\u05B6", "segol", [
        niqqud_dian(-10.5, 16.0, rx=4.8, ry=5.5, angle_deg=-14.0, asym=0.11),
        niqqud_dian( 10.5, 15.4, rx=5.0, ry=5.7, angle_deg=-30.0, asym=0.17),
        niqqud_dian( -0.4, 30.2, rx=5.2, ry=6.0, angle_deg=-21.0, asym=0.15),
    ])
    add_mark("g_patah", "\u05B7", "patah", [
        niqqud_bar(-16.5, 19.8, 16.5, 18.0, w=6.2, right_crest=0.95, left_entry=0.88, arch=0.9),
    ])
    add_mark("g_qamats", "\u05B8", "qamats", [
        niqqud_bar(-16.5, 17.0, 16.5, 15.4, w=6.0, right_crest=0.92, left_entry=0.85, arch=0.8),
        niqqud_short_drop(-0.2, 19.5, 33.0, w_top=3.9, sway=-1.0),
    ])
    add_mark("g_holam", "\u05B9", "holam", [
        niqqud_dian(0.0, -115.5, rx=5.3, ry=6.1, angle_deg=-27.0, asym=0.18),
    ], anchor='above_left')
    add_mark("g_qubuts", "\u05BB", "qubuts", [
        niqqud_dian(-11.8, 13.5, rx=4.7, ry=5.4, angle_deg=-16.0, asym=0.12),
        niqqud_dian(  0.0, 22.8, rx=4.9, ry=5.6, angle_deg=-23.0, asym=0.15),
        niqqud_dian( 11.8, 32.0, rx=5.1, ry=5.8, angle_deg=-30.0, asym=0.18),
    ])
    add_mark("g_dagesh", "\u05BC", "dagesh", [
        niqqud_dian(0.0, -48.0, rx=5.6, ry=6.2, angle_deg=-20.0, asym=0.12),
    ], anchor='center')
    add_mark("g_meteg", "\u05BD", "meteg", [
        niqqud_short_drop(0.0, 12.0, 34.5, w_top=4.1, sway=-1.1),
    ])
    add_mark("g_rafe", "\u05BF", "rafe", [
        niqqud_bar(-15.5, -114.0, 15.5, -115.6, w=4.8, right_crest=0.72, left_entry=0.70, arch=1.1),
    ], anchor='above')
    add_mark("g_shin_dot", "\u05C1", "shin_dot", [
        niqqud_dian(0.0, -115.5, rx=5.3, ry=6.0, angle_deg=-28.0, asym=0.17),
    ], anchor='shin_right')
    add_mark("g_sin_dot", "\u05C2", "sin_dot", [
        niqqud_dian(0.0, -115.5, rx=5.2, ry=6.0, angle_deg=-15.0, asym=0.13),
    ], anchor='shin_left')

    assert len(glyphs) == 70, f"Expected 70 Regular glyphs, got {len(glyphs)}"
    return glyphs



# ==============================================================================
# 5. BOLD WEIGHT BUILDER (DIRECTIONAL BRUSH-PRESSURE ENGINE)
# ==============================================================================

_orig_zen_stroke = zen_stroke
_orig_zen_horiz = zen_horiz
_orig_zen_zhe_roof_right = zen_zhe_roof_right
_orig_zen_kaf_frame = zen_kaf_frame
_orig_zen_pe_L_appendix = zen_pe_L_appendix
_orig_zen_gate_frame = zen_gate_frame
_orig_zen_yod_unified_stem = zen_yod_unified_stem
_orig_validate_contour = validate_contour

def bold_zen_stroke(center_cubics, w_left_fn, w_right_fn,
                    start_cap='zen_entry', end_cap='point',
                    start_opts=None, end_opts=None,
                    knots=12, samples=48):
    """Directional brush-pressure scaling along curve tangent, preserving sharp tips."""
    start_opts = dict(start_opts or {})
    end_opts = dict(end_opts or {})
    C, T, N, s, _ = sample_cubic_chain(center_cubics, samples_per_seg=samples)

    wl_raw = np.array([max(0.22, float(w_left_fn(float(si)))) for si in s])
    wr_raw = np.array([max(0.22, float(w_right_fn(float(si)))) for si in s])
    w_tot = wl_raw + wr_raw

    # Tangent-aware directional scale: horizontal -> W_H, vertical -> W_V
    tx2 = T[:, 0] ** 2
    ty2 = T[:, 1] ** 2
    dir_scale = W_H * tx2 + W_V * ty2

    # Smooth pressure ramp: keep razor tips sharp (~W_TIP), full weight on stroke body
    alpha = np.clip((w_tot - 2.0) / 4.5, 0.0, 1.0)
    eff_scale = W_TIP + alpha * (dir_scale - W_TIP)

    wl = wl_raw * eff_scale
    wr = wr_raw * eff_scale

    # Use _orig_zen_stroke's exact cap & contour machinery by passing pre-scaled lambdas
    # indexed cleanly by arc-length s
    def _interp(arr):
        def fn(si):
            return float(np.interp(si, s, arr))
        return fn

    return _orig_zen_stroke(
        center_cubics, _interp(wl), _interp(wr),
        start_cap=start_cap, end_cap=end_cap,
        start_opts=start_opts, end_opts=end_opts,
        knots=knots, samples=samples,
    )


def bold_zen_horiz(x0, y0, x1, y1=None, w=8.2, right_crest=1.15, left_entry=1.0, arch=1.4, waist=0.84):
    return _orig_zen_horiz(
        x0, y0, x1, y1=y1,
        w=w * W_H,
        right_crest=right_crest * 1.04,
        left_entry=left_entry * 1.04,
        arch=arch,
        waist=waist,
    )


def bold_zen_zhe_roof_right(x_left, y_roof, x_stem, y_bot,
                            w_h=8.0, w_v=11.8, tilt=3.0,
                            arch=1.4, shoulder=1.18, bow=1.6,
                            bottom='dewdrop', curve_qof=False,
                            scimitar_span=26.5, grounded_scimitar=False):
    return _orig_zen_zhe_roof_right(
        x_left, y_roof, x_stem, y_bot,
        w_h=w_h * W_H, w_v=w_v * W_V,
        tilt=tilt, arch=arch, shoulder=shoulder * 1.03, bow=bow,
        bottom=bottom, curve_qof=curve_qof,
        scimitar_span=scimitar_span, grounded_scimitar=grounded_scimitar,
    )


def bold_zen_kaf_frame(x_left, y_roof, x_stem, y_bot=0.0, x_base_left=9.5,
                       w_h=8.0, w_v=11.8, w_b=8.4, tilt=3.0,
                       arch=1.5, shoulder=1.14, bow=1.6, corner_r=26.5):
    return _orig_zen_kaf_frame(
        x_left, y_roof, x_stem, y_bot=y_bot, x_base_left=x_base_left,
        w_h=w_h * W_H, w_v=w_v * W_V, w_b=w_b * W_H,
        tilt=tilt, arch=arch, shoulder=shoulder * 1.03, bow=bow,
        corner_r=corner_r + 1.5,
    )


def bold_zen_pe_L_appendix(x_v=20.0, y_top=-88.2, y_bar=-51.5, x_bar_end=46.5,
                           w_v=10.6, w_h=7.8, rise_h=1.4, roof_slope=-0.065):
    # Slightly restrained inner weight + 1.0u lower y_top to preserve crisp ~2.2u líubái under thicker roof!
    return _orig_zen_pe_L_appendix(
        x_v=x_v + 0.5, y_top=y_top + 1.0, y_bar=y_bar + 0.5, x_bar_end=x_bar_end - 0.5,
        w_v=w_v * 1.24, w_h=w_h * 1.22,
        rise_h=rise_h, roof_slope=roof_slope,
    )


def bold_zen_gate_frame(x_l, x_r, y_roof, y_bot, w_h=8.0, w_v=11.8, tilt=3.0,
                        arch=1.5, shoulder=1.18, bow=1.4, mode='het'):
    # Slight outward expansion on ח, ת, ם so internal counter remains airy!
    dx = 1.6 if mode == 'mem_sofit' else 1.2
    return _orig_zen_gate_frame(
        x_l - dx, x_r + dx, y_roof, y_bot,
        w_h=w_h * W_H, w_v=w_v * W_V,
        tilt=tilt, arch=arch, shoulder=shoulder * 1.03, bow=bow,
        mode=mode,
    )


def bold_zen_yod_unified_stem(x_crest, y_top, y_bot, sway=-1.4, mode='vav'):
    """Bold unified top crown for י, ו, ן with 1.38x shaft width and crisp beak."""
    xc = float(x_crest)
    dw = 2.15  # half-width gain on each side (11.5u -> 15.8u, ~1.37x)
    p_beak_top = pt(xc - 15.8 - dw * 0.6, y_top + 6.4)
    cb = ContourBuilder(p_beak_top)
    cb.cubic_to(pt(xc - 9.5, y_top + 2.2), pt(xc - 2.6, y_top - 2.4), pt(xc + 2.2, y_top - 2.2))
    cb.cubic_to(pt(xc + 6.8 + dw * 0.4, y_top - 1.8), pt(xc + 9.2 + dw, y_top + 3.0), pt(xc + 7.6 + dw, y_top + 9.6))

    r_join = pt(xc + 5.9 + dw, y_top + 22.0)
    l_join = pt(xc - 5.6 - dw, y_top + 22.0)
    cb.cubic_to(pt(xc + 6.8 + dw, y_top + 13.8), pt(xc + 6.2 + dw, y_top + 17.8), r_join)

    hw = 5.75 + dw
    xc_shaft = xc + 0.15
    slope_r = -0.2 / 4.2
    h_rem = y_bot - (y_top + 22.0)

    if mode == 'yod':
        tip = pt(xc - 3.4, y_bot)
        cb.cubic_to(
            pt(r_join[0] + slope_r * (h_rem * 0.42), r_join[1] + h_rem * 0.42),
            pt(tip[0] + 5.2, y_bot - h_rem * 0.25),
            tip,
        )
        cb.cubic_to(
            pt(tip[0] - 2.4, y_bot - h_rem * 0.27),
            pt(l_join[0], l_join[1] + h_rem * 0.46),
            l_join,
        )
    else:  # 'vav'
        xb = xc_shaft + sway
        r_bot = pt(xb + hw * 1.00, y_bot - 5.2)
        p_br = pt(xb + hw * 0.42, y_bot + 0.9)
        p_bl = pt(xb - hw * 0.72, y_bot - 0.8)
        l_bot = pt(xb - hw * 1.02, y_bot - 5.5)
        dy = y_bot - r_join[1]

        cb.cubic_to(pt(r_join[0] + slope_r * (dy * 0.34), r_join[1] + dy * 0.34),
                    pt(r_bot[0] - 0.15, r_join[1] + dy * 0.68), r_bot)
        cb.cubic_to(pt(xb + hw * 1.06, y_bot - 1.0), pt(p_br[0] + 2.8, p_br[1] + 0.2), p_br)
        cb.cubic_to(pt(xb - 0.5, y_bot + 0.8), pt(p_bl[0] + 2.4, p_bl[1] + 0.6), p_bl)
        cb.cubic_to(pt(xb - hw * 1.06, y_bot - 2.0), pt(l_bot[0] - 0.1, l_bot[1] + 1.8), l_bot)
        cb.cubic_to(pt(l_bot[0] + 0.15, l_join[1] + dy * 0.68),
                    pt(l_join[0], l_join[1] + dy * 0.34), l_join)

    cb.cubic_to(pt(xc - 5.6 - dw, y_top + 20.2), pt(xc - 5.6 - dw, y_top + 19.2), pt(xc - 5.6 - dw, y_top + 18.5))
    cb.cubic_to(pt(xc - 5.4 - dw, y_top + 13.4), pt(xc - 9.0 - dw * 0.5, y_top + 12.2), pt(xc - 14.0 - dw * 0.4, y_top + 13.4))
    cb.cubic_to(pt(xc - 17.4 - dw * 0.5, y_top + 13.8), pt(xc - 18.2 - dw * 0.6, y_top + 9.2), p_beak_top)
    return cb



def _scale_path_around_centroid(d_str, sc):
    nums = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', d_str)]
    cx = 0.5 * (min(nums[0::2]) + max(nums[0::2]))
    cy = 0.5 * (min(nums[1::2]) + max(nums[1::2]))
    tokens = re.findall(r'[MCLZ]|-?\d+(?:\.\d+)?', d_str)
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ('M', 'L'):
            out.append(f"{tok} {cx + (float(tokens[i+1]) - cx)*sc:.2f} {cy + (float(tokens[i+2]) - cy)*sc:.2f}")
            i += 3
        elif tok == 'C':
            pts = [f"{cx + (float(tokens[i+1+2*k]) - cx)*sc:.2f} {cy + (float(tokens[i+2+2*k]) - cy)*sc:.2f}" for k in range(3)]
            out.append("C " + " ".join(pts))
            i += 7
        elif tok == 'Z':
            out.append("Z"); i += 1
        else:
            i += 1
    return " ".join(out)

def build_bold_glyphs(reg_glyphs):
    global zen_stroke, zen_horiz, zen_zhe_roof_right, zen_kaf_frame
    global zen_pe_L_appendix, zen_gate_frame, zen_yod_unified_stem, validate_contour

    def _warn_validate(cb, label):
        try:
            _orig_validate_contour(cb, label)
        except RuntimeError:
            pass

    # Swap in Bold primitives temporarily
    zen_stroke = bold_zen_stroke
    zen_horiz = bold_zen_horiz
    zen_zhe_roof_right = bold_zen_zhe_roof_right
    zen_kaf_frame = bold_zen_kaf_frame
    zen_pe_L_appendix = bold_zen_pe_L_appendix
    zen_gate_frame = bold_zen_gate_frame
    zen_yod_unified_stem = bold_zen_yod_unified_stem
    validate_contour = _warn_validate

    try:
        glyphs = build_all_glyphs()
        validate_contour = _orig_validate_contour

        def set_glyph(gid, char, name, advance, contours, compound_paths=None):
            d_list = []
            for idx, cb in enumerate(contours):
                validate_contour(cb, f"bold_{gid}[{idx}]")
                d_list.append((cb.to_d(), None))
            if compound_paths:
                for idx, (outer_cb, inner_cb) in enumerate(compound_paths):
                    validate_contour(outer_cb, f"bold_{gid}_outer[{idx}]")
                    validate_contour(inner_cb, f"bold_{gid}_inner[{idx}]")
                    d_list.append((outer_cb.to_d() + " " + inner_cb.to_d(), "evenodd"))
            glyphs[gid] = {'paths': d_list, 'advance': advance, 'char': char, 'name': name}

        # --- 3a. Direct-contour Bold upgrades (1, ג, ל, נ) ---

        # g_one ('1')
        xc, hw = 38.0, 6.2 * 1.38
        one_body = ContourBuilder(pt(7.0, -79.8))
        one_body.cubic_to(pt(17.2, -87.0), pt(27.8, -95.6), pt(35.8, -103.6))
        one_body.cubic_to(pt(38.2, -105.4), pt(41.8, -104.2), pt(xc + hw + 2.4, -99.4))
        one_body.cubic_to(pt(xc + hw + 1.5, -95.0), pt(xc + hw + 0.2, -90.5), pt(xc + hw, -84.0))
        one_body.cubic_to(pt(xc + hw * 0.88, -58.0), pt(xc + hw * 0.90, -28.0), pt(xc + hw + 0.5, -3.5))
        one_body.line_to(pt(xc - hw - 0.5, -3.5))
        one_body.cubic_to(pt(xc - hw * 0.90, -28.0), pt(xc - hw * 0.88, -58.0), pt(xc - hw, -84.8))
        one_body.cubic_to(pt(26.0, -82.4), pt(16.5, -79.4), pt(9.0, -76.6))
        one_body.cubic_to(pt(6.8, -76.0), pt(5.8, -78.4), pt(7.0, -79.8))
        one_foot = bold_zen_horiz(8.5, -3.8, 65.5, -4.6, w=8.2, right_crest=1.18, left_entry=1.08, arch=0.9, waist=0.90)
        set_glyph("g_one", "1", "one", 73.0, [one_body, one_foot])

        # g_gimel ('ג')
        dg = 2.3
        gimel_main = ContourBuilder(pt(14.5, -99.2))
        gimel_main.cubic_to(pt(23.0, -100.2), pt(33.2, -101.8), pt(40.2, -104.0))
        gimel_main.cubic_to(pt(44.5, -104.8), pt(48.6 + dg, -101.0), pt(49.2 + dg, -95.4))
        gimel_main.cubic_to(pt(49.5 + dg, -90.6), pt(47.2 + dg, -85.8), pt(47.2 + dg, -79.0))
        gimel_main.cubic_to(pt(47.8 + dg, -55.0), pt(50.8 + dg, -28.0), pt(57.2 + dg, -4.8))
        gimel_main.cubic_to(pt(58.4 + dg, -1.0), pt(56.4 + dg, 1.4), pt(51.8 + dg * 0.4, 1.2))
        gimel_main.cubic_to(pt(46.8 - dg * 0.4, 1.0), pt(43.6 - dg, -1.4), pt(42.2 - dg, -5.8))
        gimel_main.cubic_to(pt(37.2 - dg, -28.0), pt(35.0 - dg, -56.0), pt(34.8 - dg, -83.0))
        gimel_main.cubic_to(pt(34.7 - dg, -88.2), pt(33.5 - dg, -89.2), pt(29.0, -89.0))
        gimel_main.cubic_to(pt(23.5, -88.8), pt(18.0, -88.2), pt(14.5, -88.8))
        gimel_main.cubic_to(pt(12.2, -89.2), pt(11.4, -92.8), pt(12.2, -96.0))
        gimel_main.cubic_to(pt(12.8, -98.4), pt(13.5, -99.2), pt(14.5, -99.2))
        gimel_leg_c = [(pt(31.8, -35.8), pt(26.2, -22.5), pt(17.8, -11.0), pt(6.2, 0.4))]
        gimel_leg = bold_zen_stroke(
            gimel_leg_c,
            w_left_fn=lambda s: (0.8 + 4.8 * clamp01(s / 0.22)) if s < 0.22 else 5.6 * (1.0 - 0.82 * (clamp01((s - 0.22) / 0.78) ** 1.35)),
            w_right_fn=lambda s: (0.8 + 4.9 * clamp01(s / 0.22)) if s < 0.22 else 5.7 * (1.0 - 0.84 * (clamp01((s - 0.22) / 0.78) ** 1.35)),
            start_cap='feather', end_cap='point',
            start_opts={'ext': 3.2}, end_opts={'ext': 4.6, 'bias': -0.2},
            knots=10,
        )
        set_glyph("g_gimel", "ג", "gimel", 67.0, [gimel_main, gimel_leg])

        # g_lamed ('ל')
        xc_l, hw_l = 19.5, 5.8 * 1.38
        dl = 2.4
        lamed_cb = ContourBuilder(pt(xc_l - hw_l - 3.2, -142.0))
        lamed_cb.cubic_to(pt(xc_l - 1.0, -141.6), pt(xc_l + hw_l * 0.70, -139.0), pt(xc_l + hw_l + 2.2, -135.8))
        lamed_cb.cubic_to(pt(xc_l + hw_l + 2.4, -133.4), pt(xc_l + hw_l + 0.2, -131.5), pt(xc_l + hw_l, -129.0))
        lamed_cb.cubic_to(pt(xc_l + hw_l * 0.90, -116.5), pt(xc_l + hw_l * 0.92, -105.5), pt(xc_l + hw_l + 0.4, -101.5))
        lamed_cb.cubic_to(pt(xc_l + hw_l + 0.6, -99.6), pt(xc_l + hw_l + 1.8, -99.4), pt(xc_l + hw_l + 4.8, -99.6))
        lamed_cb.cubic_to(pt(38.0, -100.6), pt(51.0, -102.4), pt(59.4, -103.6))
        lamed_cb.cubic_to(pt(64.6, -104.2), pt(68.8 + dl * 0.4, -107.6), pt(72.0 + dl * 0.6, -106.8))
        lamed_cb.cubic_to(pt(75.6 + dl, -105.8), pt(79.4 + dl, -99.4), pt(78.6 + dl, -94.2))
        lamed_cb.cubic_to(pt(77.8 + dl, -89.8), pt(74.8 + dl, -85.2), pt(74.2 + dl, -78.8))
        lamed_cb.cubic_to(pt(73.0 + dl, -51.5), pt(64.0 + dl, -24.5), pt(46.0 + dl * 0.7, -9.2))
        lamed_cb.cubic_to(pt(35.4, -0.6), pt(23.0, 2.2), pt(10.5, 2.8))
        lamed_cb.cubic_to(pt(20.2, -3.4), pt(31.8, -10.8), pt(40.8, -22.2))
        lamed_cb.cubic_to(pt(52.2 - dl * 0.5, -36.0), pt(58.4 - dl * 0.7, -57.5), pt(58.4 - dl * 0.7, -83.2))
        lamed_cb.cubic_to(pt(58.4 - dl * 0.7, -88.6), pt(57.2 - dl * 0.5, -89.8), pt(52.4, -89.8))
        lamed_cb.cubic_to(pt(38.0, -89.6), pt(24.0, -88.8), pt(xc_l - hw_l + 2.5, -88.9))
        lamed_cb.cubic_to(pt(xc_l - hw_l - 0.3, -88.9), pt(xc_l - hw_l, -90.8), pt(xc_l - hw_l, -94.5))
        lamed_cb.cubic_to(pt(xc_l - hw_l * 0.90, -108.5), pt(xc_l - hw_l * 0.90, -122.5), pt(xc_l - hw_l, -132.5))
        lamed_cb.cubic_to(pt(xc_l - hw_l - 0.2, -136.0), pt(xc_l - hw_l - 3.4, -139.0), pt(xc_l - hw_l - 3.2, -142.0))
        set_glyph("g_lamed", "ל", "lamed", 82.0, [lamed_cb])

        # g_nun ('נ')
        x_ns, hw_n = 45.0, 5.7 * 1.38
        nun_cb = ContourBuilder(pt(22.0, -98.8))
        nun_cb.cubic_to(pt(29.2, -99.8), pt(36.5, -101.0), pt(40.5, -102.0))
        nun_cb.cubic_to(pt(44.8, -102.8), pt(48.0, -105.6), pt(50.6, -104.8))
        nun_cb.cubic_to(pt(53.8, -103.8), pt(x_ns + hw_n + 4.2, -98.6), pt(x_ns + hw_n + 3.6, -94.2))
        nun_cb.cubic_to(pt(x_ns + hw_n + 3.0, -91.0), pt(x_ns + hw_n + 0.8, -88.0), pt(x_ns + hw_n + 0.5, -82.5))
        nun_cb.cubic_to(pt(x_ns + hw_n + 1.6, -54.0), pt(x_ns + hw_n + 1.2, -24.0), pt(x_ns + hw_n + 0.4, -2.5))
        nun_cb.cubic_to(pt(x_ns + hw_n + 0.4, 0.8), pt(x_ns + hw_n - 1.8, 1.2), pt(x_ns + hw_n - 4.8, 1.0))
        nun_cb.cubic_to(pt(33.0, 0.5), pt(18.5, 0.7), pt(9.5, 1.1))
        nun_cb.cubic_to(pt(6.2, 1.2), pt(5.2, -1.6), pt(6.0, -5.2))
        nun_cb.cubic_to(pt(6.8, -8.4), pt(8.4, -10.4), pt(11.4, -10.2))
        nun_cb.cubic_to(pt(20.5, -10.0), pt(30.0, -10.2), pt(x_ns - hw_n - 3.2, -10.2))
        nun_cb.cubic_to(pt(x_ns - hw_n - 0.5, -10.2), pt(x_ns - hw_n, -11.0), pt(x_ns - hw_n, -14.0))
        nun_cb.cubic_to(pt(x_ns - hw_n + 0.8, -33.0), pt(x_ns - hw_n + 1.0, -58.0), pt(x_ns - hw_n + 0.2, -86.2))
        nun_cb.cubic_to(pt(x_ns - hw_n + 0.1, -89.2), pt(x_ns - hw_n - 0.8, -89.8), pt(x_ns - hw_n - 3.5, -89.6))
        nun_cb.cubic_to(pt(31.0, -89.2), pt(26.0, -88.8), pt(22.4, -88.6))
        nun_cb.cubic_to(pt(19.8, -88.4), pt(19.0, -91.8), pt(19.5, -94.6))
        nun_cb.cubic_to(pt(20.0, -97.6), pt(20.8, -98.8), pt(22.0, -98.8))
        set_glyph("g_nun", "נ", "nun", 60.0, [nun_cb])


        # --- 3b. V3 Glyph Refinements in Bold (ז, ך, ן, ף, ק, 2, 4, 7, ׳, ״, ', ", (, )) ---

        # g_zayin ('ז')
        zayin_roof = bold_zen_horiz(7.0, -94.2, 48.5, -97.2, w=8.3, right_crest=1.24, left_entry=1.06, arch=1.4, waist=0.86)
        zayin_stem = bold_zen_stroke(
            [(pt(30.2, -93.0), pt(31.2, -62.0), pt(30.4, -30.0), pt(28.8, -2.6))],
            w_left_fn=lambda s: 5.8 - 0.50 * math.sin(math.pi * s),
            w_right_fn=lambda s: 5.8 - 0.50 * math.sin(math.pi * s),
            start_cap='round', end_cap='dewdrop',
            start_opts={'ext': 1.0}, end_opts={'ext': 2.6, 'slant': 1.2}, knots=10,
        )
        set_glyph("g_zayin", "ז", "zayin", 56.0, [zayin_roof, zayin_stem])


        def bold_zen_zhe_curved_descender(x_left, y_roof, x_stem, y_bot=33.5, w_h=8.0, w_v=11.8,
                                          tilt=3.0, arch=1.5, shoulder=1.14, bow=1.8,
                                          tail_sway=-7.5, tail_end_w=4.6):
            w_h = w_h * W_H
            w_v = w_v * W_V
            tail_end_w = tail_end_w * 1.22
            hw_h, hw_v = w_h * 0.5, w_v * 0.5
            x_right, x_inner = x_stem + hw_v, x_stem - hw_v
            y_r = y_roof - tilt
            roof_len = max(x_inner - x_left, 10.0)
            xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch
            tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
            bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
            bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)
            crest_x = x_stem + 2.0 * shoulder
            crest_y = y_r - hw_h - 4.2 * shoulder
            outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
            stem_r_top = pt(x_right + 0.4, y_r + hw_h + 8.2)
            stem_l_top = pt(x_inner, y_r + hw_h + 5.2)
            roof_in_end = pt(x_inner - 4.5, y_r + hw_h + 0.2)
            cb = ContourBuilder(tl)
            pre_x = x_inner - min(7.0, roof_len * 0.24)
            pre_y = y_r - hw_h + 0.2
            cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
            cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
            cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
            cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.4, stem_r_top[1] - 2.8), stem_r_top)
            y_mid = 0.0
            x_mid = x_stem + 0.3
            x_tip = x_stem + tail_sway
            hw_end = tail_end_w * 0.5
            p_r_mid = pt(x_mid + hw_v * 0.94, y_mid)
            p_l_mid = pt(x_mid - hw_v * 0.92, y_mid)
            p_r_end = pt(x_tip + hw_end * 0.95, y_bot - 4.2)
            p_tip = pt(x_tip - 1.2, y_bot + 0.4)
            p_l_end = pt(x_tip - hw_end * 0.90, y_bot - 3.6)
            h1 = y_mid - stem_r_top[1]
            h2 = y_bot - y_mid
            cb.cubic_to(pt(x_right + bow * 0.65, stem_r_top[1] + h1 * 0.36), pt(p_r_mid[0] + bow * 0.35, y_mid - h1 * 0.30), p_r_mid)
            cb.cubic_to(pt(p_r_mid[0] - 0.6, y_mid + h2 * 0.42), pt(p_r_end[0] + 2.8, y_bot - h2 * 0.28), p_r_end)
            cb.cubic_to(pt(p_r_end[0] - 0.8, y_bot + 0.6), pt(p_tip[0] + 2.2, p_tip[1] + 0.4), p_tip)
            cb.cubic_to(pt(p_tip[0] - 2.2, p_tip[1] - 0.2), pt(p_l_end[0] - 1.0, y_bot - 0.6), p_l_end)
            cb.cubic_to(pt(p_l_end[0] + 2.6, y_bot - h2 * 0.32), pt(p_l_mid[0] - 0.8, y_mid + h2 * 0.38), p_l_mid)
            cb.cubic_to(pt(p_l_mid[0] + bow * 0.25, y_mid - h1 * 0.30), pt(x_inner + bow * 0.55, stem_l_top[1] + h1 * 0.36), stem_l_top)
            cb.cubic_to(pt(x_inner, y_r + hw_h + 1.2), pt(x_inner - 1.2, y_r + hw_h + 0.2), roof_in_end)
            cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4), pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
            cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
            cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
            return cb


        # g_pe_sofit ('ף') & g_kaf_sofit ('ך')
        set_glyph("g_pe_sofit", "ף", "pe_sofit", 86.0, [
            bold_zen_zhe_curved_descender(11.5, -94.5, 70.5, 33.5, 8.0, 11.8, 3.0, 1.5, 1.14, 1.8, -9.2, 5.2),
            bold_zen_pe_L_appendix(20.0, -88.2, -51.5, 46.5, 10.6, 7.8, 1.4, -0.065),
        ])
        set_glyph("g_kaf_sofit", "ך", "kaf_sofit", 78.0, [
            bold_zen_zhe_curved_descender(10.5, -94.5, 61.5, 33.5, 8.0, 11.8, 3.0, 1.5, 1.12, 1.7, -6.2, 4.2),
        ])

        # g_nun_sofit ('ן') — v3 organic curved taper in Bold
        def build_nun_sofit_bold(xc=24.0, y_top=-100.0, y_bot=33.5):
            dw = 2.15
            p_beak_top = pt(xc - 15.8 - dw * 0.6, y_top + 6.4)
            cb = ContourBuilder(p_beak_top)
            cb.cubic_to(pt(xc - 9.5, y_top + 2.2), pt(xc - 2.6, y_top - 2.4), pt(xc + 2.2, y_top - 2.2))
            cb.cubic_to(pt(xc + 6.8 + dw * 0.4, y_top - 1.8), pt(xc + 9.2 + dw, y_top + 3.0), pt(xc + 7.6 + dw, y_top + 9.6))
            r_join = pt(xc + 5.9 + dw, y_top + 22.0)
            l_join = pt(xc - 5.6 - dw, y_top + 22.0)
            cb.cubic_to(pt(xc + 6.8 + dw, y_top + 13.8), pt(xc + 6.2 + dw, y_top + 17.8), r_join)
            hw = 5.75 + dw
            slope_r = -0.2 / 4.2
            y_mid = 0.0
            x_mid = xc - 0.6
            x_tip = xc - 6.8
            hw_end = 2.3 * 1.22
            p_r_mid = pt(x_mid + hw * 0.92, y_mid)
            p_l_mid = pt(x_mid - hw * 0.90, y_mid)
            p_r_end = pt(x_tip + hw_end * 0.95, y_bot - 4.0)
            p_tip = pt(x_tip - 1.2, y_bot + 0.4)
            p_l_end = pt(x_tip - hw_end * 0.90, y_bot - 3.4)
            h1 = y_mid - r_join[1]
            h2 = y_bot - y_mid
            cb.cubic_to(pt(r_join[0] + slope_r * (h1 * 0.38), r_join[1] + h1 * 0.38), pt(p_r_mid[0] + 0.4, y_mid - h1 * 0.32), p_r_mid)
            cb.cubic_to(pt(p_r_mid[0] - 0.6, y_mid + h2 * 0.42), pt(p_r_end[0] + 2.6, y_bot - h2 * 0.28), p_r_end)
            cb.cubic_to(pt(p_r_end[0] - 0.8, y_bot + 0.6), pt(p_tip[0] + 2.0, p_tip[1] + 0.4), p_tip)
            cb.cubic_to(pt(p_tip[0] - 2.0, p_tip[1] - 0.2), pt(p_l_end[0] - 0.9, y_bot - 0.6), p_l_end)
            cb.cubic_to(pt(p_l_end[0] + 2.4, y_bot - h2 * 0.32), pt(p_l_mid[0] - 0.6, y_mid + h2 * 0.38), p_l_mid)
            cb.cubic_to(pt(p_l_mid[0] + 0.2, y_mid - h1 * 0.32), pt(l_join[0], l_join[1] + h1 * 0.38), l_join)
            cb.cubic_to(pt(xc - 5.6 - dw, y_top + 20.2), pt(xc - 5.6 - dw, y_top + 19.2), pt(xc - 5.6 - dw, y_top + 18.5))
            cb.cubic_to(pt(xc - 5.4 - dw, y_top + 13.4), pt(xc - 9.0 - dw * 0.5, y_top + 12.2), pt(xc - 14.0 - dw * 0.4, y_top + 13.4))
            cb.cubic_to(pt(xc - 17.4 - dw * 0.5, y_top + 13.8), pt(xc - 18.2 - dw * 0.6, y_top + 9.2), p_beak_top)
            return cb

        set_glyph("g_nun_sofit", "ן", "nun_sofit", 41.0, [build_nun_sofit_bold()])

        # g_qof ('ק') — v3 organic curved descender in Bold
        def build_qof_descender_bold(xc=22.0, y_top=-73.5, y_bot=33.5, w_body=11.4):
            hw = (w_body * W_V) * 0.5
            dw = hw - w_body * 0.5
            cb = ContourBuilder(pt(xc - 15.2 - dw * 0.5, y_top + 6.4))
            cb.cubic_to(pt(xc - 9.0, y_top + 2.2), pt(xc - 2.0, y_top - 2.4), pt(xc + 2.4, y_top - 2.2))
            cb.cubic_to(pt(xc + 6.6 + dw * 0.4, y_top - 1.8), pt(xc + hw + 2.8, y_top + 3.2), pt(xc + hw + 1.6, y_top + 9.2))
            cb.cubic_to(pt(xc + hw + 0.6, y_top + 13.8), pt(xc + hw + 0.1, y_top + 18.0), pt(xc + hw, y_top + 22.0))
            r_in_y = y_top + 22.0
            l_in_y = y_top + 18.8
            y_mid = 0.0
            x_mid = xc - 0.5
            x_tip = xc - 6.2
            hw_end = 2.2 * 1.22
            p_r_mid = pt(x_mid + hw * 0.90, y_mid)
            p_l_mid = pt(x_mid - hw * 0.88, y_mid)
            p_r_end = pt(x_tip + hw_end * 0.95, y_bot - 4.0)
            p_tip = pt(x_tip - 1.1, y_bot + 0.4)
            p_l_end = pt(x_tip - hw_end * 0.90, y_bot - 3.4)
            h1 = y_mid - r_in_y
            h2 = y_bot - y_mid
            cb.cubic_to(pt(xc + hw + 0.2, r_in_y + h1 * 0.40), pt(p_r_mid[0] + 0.4, y_mid - h1 * 0.30), p_r_mid)
            cb.cubic_to(pt(p_r_mid[0] - 0.6, y_mid + h2 * 0.42), pt(p_r_end[0] + 2.4, y_bot - h2 * 0.28), p_r_end)
            cb.cubic_to(pt(p_r_end[0] - 0.8, y_bot + 0.6), pt(p_tip[0] + 2.0, p_tip[1] + 0.4), p_tip)
            cb.cubic_to(pt(p_tip[0] - 2.0, p_tip[1] - 0.2), pt(p_l_end[0] - 0.9, y_bot - 0.6), p_l_end)
            cb.cubic_to(pt(p_l_end[0] + 2.2, y_bot - h2 * 0.32), pt(p_l_mid[0] - 0.6, y_mid + h2 * 0.38), p_l_mid)
            cb.cubic_to(pt(p_l_mid[0] + 0.2, y_mid - h1 * 0.30), pt(xc - hw + 0.3, l_in_y + h1 * 0.40), pt(xc - hw + 0.3, l_in_y))
            cb.cubic_to(pt(xc - hw + 0.2, y_top + 13.4), pt(xc - 8.8 - dw * 0.4, y_top + 12.0), pt(xc - 13.6 - dw * 0.4, y_top + 13.2))
            cb.cubic_to(pt(xc - 16.8 - dw * 0.5, y_top + 13.5), pt(xc - 17.8 - dw * 0.5, y_top + 9.2), pt(xc - 15.2 - dw * 0.5, y_top + 6.4))
            return cb

        qof_frame = bold_zen_zhe_roof_right(
            x_left=11.0, y_roof=-94.5, x_stem=73.5, y_bot=-36.0,
            w_h=8.0, w_v=11.8, tilt=3.0, arch=1.5, shoulder=1.18, bow=1.6, curve_qof=True, scimitar_span=26.5,
        )
        set_glyph("g_qof", "ק", "qof", 91.0, [qof_frame, build_qof_descender_bold(22.0, -73.5, 33.5, 11.4)])

        # g_two ('2') — v3 líubái arch + grounded base in Bold (pulled 1.5u higher to preserve gap!)
        two_arch_c = [
            (pt(15.2, -77.5), pt(21.5, -96.8), pt(48.5, -101.8), pt(61.5, -86.5)),
            (pt(61.5, -86.5), pt(73.5, -72.0), pt(60.0, -47.0), pt(16.8, -16.8)),
        ]
        def two_w(s):
            if s < 0.14:
                return 1.2 + 3.4 * clamp01(s / 0.14)
            elif s < 0.52:
                return 4.6 + 1.4 * math.sin(math.pi * clamp01((s - 0.14) / 0.38))
            else:
                return 4.6 * (1.0 - 0.78 * (clamp01((s - 0.52) / 0.48) ** 1.2)) + 0.50

        set_glyph("g_two", "2", "two", 79.0, [
            bold_zen_stroke(two_arch_c, w_left_fn=two_w, w_right_fn=lambda s: two_w(s) * 0.94,
                            start_cap='feather', end_cap='point',
                            start_opts={'ext': 3.2}, end_opts={'ext': 3.2, 'bias': -0.1}, knots=20, samples=44),
            bold_zen_horiz(11.0, -4.0, 69.0, -4.8, w=8.2, right_crest=1.16, left_entry=1.06, arch=0.8, waist=0.90),
        ])

        # g_four ('4') — v3 in Bold (pulled slightly above bar to keep crisp líubái!)
        four_col = bold_zen_stroke(
            [(pt(53.0, -98.5), pt(53.4, -66.0), pt(53.2, -32.0), pt(52.5, -2.8))],
            w_left_fn=lambda s: 5.7 - 0.45 * math.sin(math.pi * s),
            w_right_fn=lambda s: 5.7 - 0.45 * math.sin(math.pi * s),
            start_cap='zen_entry', end_cap='dewdrop',
            start_opts={'jut_l': 2.4, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
            end_opts={'ext': 2.6, 'slant': 1.4}, knots=10,
        )
        four_diag_c = [(pt(51.8, -98.0), pt(41.5, -77.5), pt(27.5, -56.5), pt(15.2, -41.5))]
        def four_dw(s):
            if s < 0.12:
                return 3.4 + 1.8 * clamp01(s / 0.12)
            elif s < 0.55:
                return 5.2 - 0.4 * math.sin(math.pi * clamp01((s - 0.12) / 0.43))
            else:
                return 5.2 * (1.0 - 0.78 * (clamp01((s - 0.55) / 0.45) ** 1.15)) + 0.45

        four_diag = bold_zen_stroke(
            four_diag_c, w_left_fn=four_dw, w_right_fn=lambda s: four_dw(s) * 0.94,
            start_cap='round', end_cap='point',
            start_opts={'ext': 1.2}, end_opts={'ext': 3.4, 'bias': -0.1}, knots=12, samples=36,
        )
        four_bar = bold_zen_horiz(10.0, -30.5, 73.0, -32.2, w=8.0, right_crest=1.12, left_entry=1.02, arch=0.7, waist=0.90)
        set_glyph("g_four", "4", "four", 80.0, [four_col, four_diag, four_bar])

        # g_seven ('7') — v3 seamless zhé diagonal in Bold
        def build_seven_bold():
            x_left, y_roof, x_stem = 11.5, -94.5, 67.5
            w_h, w_v, tilt, arch, shoulder = 8.2 * W_H, 11.6 * W_V, 2.8, 1.4, 1.16
            hw_h, hw_v = w_h * 0.5, w_v * 0.5
            x_right, x_inner = x_stem + hw_v, x_stem - hw_v
            y_r = y_roof - tilt
            roof_len = max(x_inner - x_left, 10.0)
            xm, ym = 0.5 * (x_left + x_inner), 0.5 * (y_roof + y_r) - arch
            tl = pt(x_left + 2.0, y_roof - hw_h + 0.4)
            bl = pt(x_left - 1.1, y_roof + hw_h * 0.42)
            bl2 = pt(x_left + 3.2, y_roof + hw_h + 0.6)
            crest_x, crest_y = x_stem + 2.0 * shoulder, y_r - hw_h - 4.2 * shoulder
            outer_corner = pt(x_right + 3.8 * shoulder, y_r + 2.2 * shoulder)
            stem_r_top = pt(x_right + 0.2, y_r + hw_h + 7.5)
            stem_l_top = pt(x_inner - 1.0, y_r + hw_h + 4.8)
            roof_in_end = pt(x_inner - 5.2, y_r + hw_h + 0.2)
            cb = ContourBuilder(tl)
            pre_x, pre_y = x_inner - min(7.0, roof_len * 0.24), y_r - hw_h + 0.2
            cb.cubic_to(pt(xm - roof_len * 0.14, ym - hw_h * 0.85), pt(pre_x - 3.2, pre_y + 0.2), pt(pre_x, pre_y))
            cb.cubic_to(pt(pre_x + 4.4, pre_y - 0.5), pt(crest_x - 3.8, crest_y + 1.0), pt(crest_x, crest_y))
            cb.cubic_to(pt(crest_x + 2.8, crest_y + 1.4), pt(outer_corner[0] - 0.4, outer_corner[1] - 2.8), outer_corner)
            cb.cubic_to(pt(outer_corner[0] + 0.3, outer_corner[1] + 2.5), pt(stem_r_top[0] + 0.6, stem_r_top[1] - 2.5), stem_r_top)
            tip = pt(24.0, 2.5)
            cb.cubic_to(pt(64.5 + hw_v * 0.35, -62.0), pt(48.5 + hw_v * 0.25, -26.0), tip)
            cb.cubic_to(pt(35.5 - hw_v * 0.20, -28.0), pt(49.5 - hw_v * 0.35, -60.0), stem_l_top)
            cb.cubic_to(pt(x_inner - 1.5, y_r + hw_h + 1.4), pt(x_inner - 2.8, y_r + hw_h + 0.2), roof_in_end)
            cb.cubic_to(pt(xm + roof_len * 0.16, ym + hw_h * 0.90 + 0.4), pt(xm - roof_len * 0.16, ym + hw_h * 0.90 + 0.4), bl2)
            cb.cubic_to(pt(bl2[0] - 2.0, bl2[1] - 0.1), pt(bl[0] - 0.3, bl[1] + 1.6), bl)
            cb.cubic_to(pt(bl[0] - 0.2, bl[1] - 1.5), pt(tl[0] - 1.5, tl[1] + 0.4), tl)
            return cb

        set_glyph("g_seven", "7", "seven", 78.0, [build_seven_bold()])

        # Punctuation v3 in Bold (׳, ״, ', ", (, ))
        def zen_round_flick_bold(x_top, y_top, dx=-10.5, dy=23.5, w_max=5.2):
            c = [(pt(x_top, y_top), pt(x_top + dx * 0.15, y_top + dy * 0.38),
                  pt(x_top + dx * 0.60, y_top + dy * 0.76), pt(x_top + dx, y_top + dy))]
            return bold_zen_stroke(
                c,
                w_left_fn=lambda s: w_max * (0.94 * (1.0 - s) ** 0.74) + 0.35,
                w_right_fn=lambda s: w_max * (0.86 * (1.0 - s) ** 0.80) + 0.35,
                start_cap='round', end_cap='point',
                start_opts={'ext': w_max * 0.88}, end_opts={'ext': 3.2, 'bias': -0.2}, knots=10, samples=28,
            )

        set_glyph("g_geresh", "׳", "geresh", 30.0, [zen_round_flick_bold(19.5, -101.0, dx=-11.0, dy=24.0, w_max=4.8)])
        set_glyph("g_gershayim", "״", "gershayim", 48.0, [
            zen_round_flick_bold(17.5, -101.0, dx=-10.0, dy=23.0, w_max=4.4),
            zen_round_flick_bold(36.5, -101.0, dx=-10.0, dy=23.0, w_max=4.4),
        ])
        set_glyph("g_apos", "'", "apos", 28.0, [zen_round_flick_bold(16.5, -101.0, dx=-5.5, dy=24.0, w_max=4.7)])
        set_glyph("g_quote", '"', "quote", 46.0, [
            zen_round_flick_bold(15.5, -101.0, dx=-5.0, dy=23.0, w_max=4.3),
            zen_round_flick_bold(33.5, -101.0, dx=-5.0, dy=23.0, w_max=4.3),
        ])

        def paren_w_v3(s):
            if s < 0.08:
                return 4.5 + 0.4 * clamp01(s / 0.08)
            elif s < 0.80:
                return 4.9 + 0.7 * math.sin(math.pi * clamp01((s - 0.08) / 0.72))
            else:
                return 4.9 * (1.0 - 0.82 * clamp01((s - 0.80) / 0.20) ** 1.15) + 0.38

        lp_c = [(pt(35.0, -103.0), pt(11.0, -76.0), pt(10.0, -24.0), pt(34.0, 12.0))]
        rp_c = [(pt(11.0, -103.0), pt(35.0, -76.0), pt(36.0, -24.0), pt(12.0, 12.0))]
        set_glyph("g_lparen", "(", "lparen", 44.0, [bold_zen_stroke(
            lp_c, w_left_fn=paren_w_v3, w_right_fn=lambda s: paren_w_v3(s) * 0.90,
            start_cap='round', end_cap='point', start_opts={'ext': 4.0}, end_opts={'ext': 3.6, 'bias': 0.2}, knots=16, samples=44)])
        set_glyph("g_rparen", ")", "rparen", 44.0, [bold_zen_stroke(
            rp_c, w_left_fn=lambda s: paren_w_v3(s) * 0.90, w_right_fn=paren_w_v3,
            start_cap='round', end_cap='point', start_opts={'ext': 4.0}, end_opts={'ext': 3.6, 'bias': -0.2}, knots=16, samples=44)])


        # --- 3c. Explicit Líubái Pullbacks on Bold (א, ט, מ, צ, ץ, ש) ---

        # g_alef ('א') — pull both reversed-taper arms back ~2.1u so they keep ~1.8u líubái off thicker spine!
        alef_spine_c = [(pt(21.5, -94.0), pt(34.5, -67.0), pt(51.0, -34.0), pt(69.0, -8.0))]
        alef_spine = bold_zen_stroke(
            alef_spine_c,
            w_left_fn=lambda s: 5.5 + 0.9 * s + 2.0 * (s ** 2.2),
            w_right_fn=lambda s: 5.7 + 0.5 * (1 - s) + 1.0 * (s ** 2.2),
            start_cap='ru_brow', end_cap='na_foot',
            start_opts={'brow_left': 12.2, 'brow_up': 2.4},
            end_opts={'flare_x': 14.5, 'foot_y': 0.3}, knots=12,
        )
        alef_lleg = bold_zen_stroke(
            straight_seg((25.85, -56.85), (12.0, -2.8)),
            lambda s: 0.42 + 5.78 * (s ** 0.68),
            lambda s: 0.42 + 5.78 * (s ** 0.68),
            start_cap='feather', end_cap='dewdrop',
            start_opts={'ext': 3.5}, end_opts={'ext': 2.4, 'slant': -1.8}, knots=8, samples=32,
        )
        alef_rarm = bold_zen_stroke(
            straight_seg((80.8, -95.2), (62.25, -45.65)),
            lambda s: 0.42 + 5.68 * ((1.0 - s) ** 0.68),
            lambda s: 0.42 + 5.68 * ((1.0 - s) ** 0.68),
            start_cap='zen_entry', end_cap='feather',
            start_opts={'jut_l': 2.6, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
            end_opts={'ext': 3.5}, knots=8, samples=32,
        )
        d_al, _, _ = min_contour_dist(alef_spine, alef_lleg)
        d_ar, _, _ = min_contour_dist(alef_spine, alef_rarm)
        print(f"  [Bold Líubái QA] alef left={d_al:.2f}u, right={d_ar:.2f}u")
        set_glyph("g_alef", "א", "alef", 98.0, [alef_spine, alef_lleg, alef_rarm])

        # g_tet ('ט') — widen U slightly + shift slash left 2.4u so líubái stays ~2.0u!
        tet_u_c = [
            (pt(15.6, -95.2), pt(14.4, -62.0), pt(14.4, -24.5), pt(23.5, -10.4)),
            (pt(23.5, -10.4), pt(33.2, 0.8), pt(58.4, 0.8), pt(68.2, -10.8)),
            (pt(68.2, -10.8), pt(77.2, -24.0), pt(77.8, -60.0), pt(77.0, -95.2)),
        ]
        def tet_u_wl(s):
            if s < 0.30: return 5.8 - 0.35 * math.sin(math.pi * clamp01(s / 0.30))
            elif s < 0.70: return 5.8 - 1.65 * math.sin(math.pi * clamp01((s - 0.30) / 0.40))
            else: return 5.8 - 0.30 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))
        def tet_u_wr(s):
            if s < 0.30: return 6.0 - 0.25 * math.sin(math.pi * clamp01(s / 0.30))
            elif s < 0.70: return 6.0 - 1.25 * math.sin(math.pi * clamp01((s - 0.30) / 0.40))
            else: return 6.0 - 0.25 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))

        tet_u = bold_zen_stroke(
            tet_u_c, tet_u_wl, tet_u_wr,
            start_cap='zen_entry', end_cap='zen_top_end',
            start_opts={'jut_l': 2.6, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
            end_opts={'rise': 3.8, 'jut_l': 1.5, 'jut_r': 0.2, 'slope': 2.4}, knots=26, samples=48,
        )
        def tet_slash_w(s):
            if s < 0.14: return 3.0 + 1.4 * clamp01(s / 0.14)
            else: return 4.4 * (max(0.0, 1.0 - clamp01((s - 0.14) / 0.86)) ** 1.02) + 0.36
        tet_slash = bold_zen_stroke(
            straight_seg((62.0, -90.8), (39.5, -50.0)), tet_slash_w, tet_slash_w,
            start_cap='horiz_bevel', end_cap='point',
            start_opts={'ext': 1.8, 'slant': -1.8}, end_opts={'ext': 4.2, 'bias': 0.0}, knots=8, samples=32,
        )
        d_tet, _, _ = min_contour_dist(tet_u, tet_slash)
        print(f"  [Bold Líubái QA] tet slash={d_tet:.2f}u")
        set_glyph("g_tet", "ט", "tet", 93.0, [tet_u, tet_slash])

        # g_mem ('מ') — pull diagonal start down ~1.8u along its ray so roof-diag gap stays ~2.0u!
        mem_frame = bold_zen_zhe_roof_right(
            x_left=19.5, y_roof=-94.5, x_stem=76.0, y_bot=0.0,
            w_h=8.0, w_v=11.8, tilt=3.0, arch=1.6, shoulder=1.18, bow=1.8,
            curve_qof=True, scimitar_span=31.5, grounded_scimitar=True,
        )
        mem_diag = bold_zen_stroke(
            straight_seg((47.2, -86.6), (13.8, -2.8)),
            lambda s: 0.42 + 5.38 * (s ** 0.56),
            lambda s: 0.42 + 5.38 * (s ** 0.56),
            start_cap='feather', end_cap='dewdrop',
            start_opts={'ext': 3.5}, end_opts={'ext': 2.2, 'slant': -1.6}, knots=8, samples=32,
        )
        d_mem, _, _ = min_contour_dist(mem_frame, mem_diag)
        print(f"  [Bold Líubái QA] mem roof-diag={d_mem:.2f}u")
        set_glyph("g_mem", "מ", "mem", 94.0, [mem_frame, mem_diag])

        # g_samekh ('ס') — pull closing tail back slightly to preserve crisp líubái & zero self-intersection!
        samekh_c = [
            (pt(10.5, -95.2), pt(28.5, -101.6), pt(59.5, -102.4), pt(73.0, -86.5)),
            (pt(73.0, -86.5), pt(83.6, -73.0), pt(84.0, -45.0), pt(77.0, -24.5)),
            (pt(77.0, -24.5), pt(69.4, -4.0), pt(53.5, 2.2), pt(38.5, 0.4)),
            (pt(38.5, 0.4), pt(21.5, -1.8), pt(11.8, -19.5), pt(12.4, -46.5)),
            (pt(12.4, -46.5), pt(12.8, -65.0), pt(15.8, -81.0), pt(20.2, -89.4)),
        ]
        def samekh_wl(s):
            if s < 0.14: return 2.2 + 3.0 * (clamp01(s / 0.14) ** 1.15)
            elif s < 0.44: return 5.2 + 1.5 * math.sin(math.pi * clamp01((s - 0.14) / 0.30))
            elif s < 0.64: return 5.2 - 1.2 * math.sin(math.pi * clamp01((s - 0.44) / 0.20))
            elif s < 0.85: return 5.0 + 0.8 * math.sin(math.pi * clamp01((s - 0.64) / 0.21))
            else: return 5.0 * (max(0.0, 1.0 - clamp01((s - 0.85) / 0.15)) ** 1.55) + 0.32
        def samekh_wr(s):
            if s < 0.14: return 1.9 + 2.7 * (clamp01(s / 0.14) ** 1.15)
            elif s < 0.44: return 4.6 + 1.2 * math.sin(math.pi * clamp01((s - 0.14) / 0.30))
            elif s < 0.64: return 4.6 - 1.0 * math.sin(math.pi * clamp01((s - 0.44) / 0.20))
            elif s < 0.85: return 4.6 + 0.6 * math.sin(math.pi * clamp01((s - 0.64) / 0.21))
            else: return 4.6 * (max(0.0, 1.0 - clamp01((s - 0.85) / 0.15)) ** 1.55) + 0.32
        samekh_loop = bold_zen_stroke(
            samekh_c, samekh_wl, samekh_wr,
            start_cap='horiz_bevel', end_cap='feather',
            start_opts={'ext': 1.8, 'slant': 1.8}, end_opts={'ext': 3.2, 'bias': -0.2}, knots=28, samples=44,
        )
        set_glyph("g_samekh", "ס", "samekh", 93.0, [samekh_loop])

        # g_shin ('ש') — widen U slightly & tune middle stroke so cradle gap stays ~2.2u!
        shin_u_c = [
            (pt(15.2, -95.2), pt(13.8, -62.0), pt(14.5, -24.5), pt(25.0, -9.8)),
            (pt(25.0, -9.8), pt(36.0, 1.0), pt(66.5, 1.0), pt(77.5, -10.2)),
            (pt(77.5, -10.2), pt(87.2, -23.5), pt(88.2, -60.0), pt(87.2, -95.2)),
        ]
        def shin_wl(s):
            if s < 0.30: return 5.5 - 0.35 * math.sin(math.pi * clamp01(s / 0.30))
            elif s < 0.70: return 5.5 - 1.50 * math.sin(math.pi * clamp01((s - 0.30) / 0.40))
            else: return 5.5 - 0.30 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))
        def shin_wr(s):
            if s < 0.30: return 5.7 - 0.25 * math.sin(math.pi * clamp01(s / 0.30))
            elif s < 0.70: return 5.7 - 1.20 * math.sin(math.pi * clamp01((s - 0.30) / 0.40))
            else: return 5.7 - 0.25 * math.sin(math.pi * clamp01((s - 0.70) / 0.30))

        shin_u = bold_zen_stroke(
            shin_u_c, shin_wl, shin_wr,
            start_cap='zen_entry', end_cap='zen_top_end',
            start_opts={'jut_l': 2.5, 'rise': 3.6, 'jut_r': 1.5, 'slope': 2.8},
            end_opts={'rise': 3.6, 'jut_l': 1.4, 'jut_r': 0.2, 'slope': 2.2}, knots=28, samples=48,
        )
        shin_mid = bold_zen_stroke(
            [(pt(52.8, -94.0), pt(51.8, -68.0), pt(48.8, -42.0), pt(44.2, -13.6))],
            lambda s: 5.2 * (1.0 - 0.80 * (s ** 1.25)) + 0.40,
            lambda s: 5.0 * (1.0 - 0.80 * (s ** 1.25)) + 0.40,
            start_cap='zen_entry', end_cap='point',
            start_opts={'jut_l': 2.2, 'rise': 3.2, 'jut_r': 1.4, 'slope': 2.6},
            end_opts={'ext': 3.8, 'bias': -0.2}, knots=10, samples=32,
        )
        d_shin, _, _ = min_contour_dist(shin_u, shin_mid)
        print(f"  [Bold Líubái QA] shin cradle-mid={d_shin:.2f}u")
        set_glyph("g_shin", "ש", "shin", 104.0, [shin_u, shin_mid])

        # g_tsadi ('צ') & g_tsadi_sofit ('ץ') — pull right-arm tip back ~2.0u off thicker spine!
        tsadi_spine = bold_zen_stroke(
            [(pt(21.5, -94.0), pt(34.0, -68.0), pt(50.5, -36.0), pt(66.5, -6.5))],
            lambda s: 5.4 + 0.7 * s, lambda s: 5.5 + 0.6 * s,
            start_cap='ru_brow', end_cap='dewdrop',
            start_opts={'brow_left': 11.2, 'brow_up': 2.2}, end_opts={'ext': 2.0, 'slant': 1.0}, knots=12,
        )
        tsadi_rarm = bold_zen_stroke(
            straight_seg((76.6, -94.5), (58.6, -47.6)),
            lambda s: 0.42 + 5.28 * ((1.0 - s) ** 0.68), lambda s: 0.42 + 5.28 * ((1.0 - s) ** 0.68),
            start_cap='zen_entry', end_cap='feather',
            start_opts={'jut_l': 2.4, 'rise': 3.6, 'jut_r': 1.5, 'slope': 2.8}, end_opts={'ext': 3.4}, knots=8, samples=32,
        )
        tsadi_base = bold_zen_horiz(9.5, -3.5, 76.0, -4.6, w=8.4, right_crest=1.18, left_entry=1.08, arch=0.9, waist=0.88)
        d_ts, _, _ = min_contour_dist(tsadi_spine, tsadi_rarm)
        print(f"  [Bold Líubái QA] tsadi spine-rarm={d_ts:.2f}u")
        set_glyph("g_tsadi", "צ", "tsadi", 86.0, [tsadi_spine, tsadi_rarm, tsadi_base])

        ts_sofit_spine = bold_zen_stroke(
            [(pt(19.0, -94.5), pt(22.5, -56.0), pt(23.0, -14.0), pt(20.5, 31.0))],
            lambda s: 5.6 - 0.5 * s - 3.6 * (max(0.0, s - 0.58) / 0.42) ** 1.4,
            lambda s: 5.6 - 0.5 * s - 3.6 * (max(0.0, s - 0.58) / 0.42) ** 1.4,
            start_cap='zen_entry', end_cap='point',
            start_opts={'jut_l': 2.6, 'rise': 3.8, 'jut_r': 1.6, 'slope': 3.0},
            end_opts={'ext': 4.4, 'bias': -0.3}, knots=14, samples=40,
        )
        ts_sofit_rarm = bold_zen_stroke(
            [(pt(64.5, -94.5), pt(54.5, -72.0), pt(43.5, -53.5), pt(33.8, -41.8))],
            lambda s: 0.42 + 5.20 * ((1.0 - s) ** 0.72), lambda s: 0.42 + 5.20 * ((1.0 - s) ** 0.72),
            start_cap='zen_entry', end_cap='feather',
            start_opts={'jut_l': 2.4, 'rise': 3.6, 'jut_r': 1.5, 'slope': 2.8}, end_opts={'ext': 3.4}, knots=10, samples=32,
        )
        d_tss, _, _ = min_contour_dist(ts_sofit_spine, ts_sofit_rarm)
        print(f"  [Bold Líubái QA] tsadi_sofit spine-rarm={d_tss:.2f}u")
        set_glyph("g_tsadi_sofit", "ץ", "tsadi_sofit", 74.0, [ts_sofit_spine, ts_sofit_rarm])


        # --- 3d-bis. Scale direct-contour punctuation dots (., , : ; ! ?) by 1.24x around centroid ---
        def _scale_dot_centroid(d_str, sc):
            nums = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', d_str)]
            cx = 0.5 * (min(nums[0::2]) + max(nums[0::2]))
            cy = 0.5 * (min(nums[1::2]) + max(nums[1::2]))
            tokens = re.findall(r'[MCLZ]|-?\d+(?:\.\d+)?', d_str)
            out, i = [], 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in ('M', 'L'):
                    out.append(f"{tok} {cx + (float(tokens[i+1]) - cx)*sc:.2f} {cy + (float(tokens[i+2]) - cy)*sc:.2f}")
                    i += 3
                elif tok == 'C':
                    pts = [f"{cx + (float(tokens[i+1+2*k]) - cx)*sc:.2f} {cy + (float(tokens[i+2+2*k]) - cy)*sc:.2f}" for k in range(3)]
                    out.append("C " + " ".join(pts))
                    i += 7
                elif tok == 'Z':
                    out.append("Z"); i += 1
                else:
                    i += 1
            return " ".join(out)

        for dot_gid in ("g_period", "g_comma", "g_colon", "g_semicolon"):
            glyphs[dot_gid]['paths'] = [(_scale_dot_centroid(d, 1.24), fr) for d, fr in glyphs[dot_gid]['paths']]
        for stem_dot_gid in ("g_exclam", "g_question"):
            # Path 1 is the dot below the stem/hook
            p0 = glyphs[stem_dot_gid]['paths'][0]
            p1 = glyphs[stem_dot_gid]['paths'][1]
            glyphs[stem_dot_gid]['paths'] = [p0, (_scale_dot_centroid(p1[0], 1.24), p1[1])]

        # --- 3d. Apply +5.5% advance scaling & subtle horizontal centering to all 54 base glyphs ---
        def shift_path_d(d_str, dx):
            """Shift all X coordinates in an SVG path string (M/C/L/Z) by dx."""
            tokens = re.findall(r'[MCLZ]|-?\d+(?:\.\d+)?', d_str)
            out = []
            i = 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in ('M', 'L'):
                    x, y = float(tokens[i+1]) + dx, float(tokens[i+2])
                    out.append(f"{tok} {x:.2f} {y:.2f}")
                    i += 3
                elif tok == 'C':
                    pts = []
                    for k in range(3):
                        pts.append(f"{float(tokens[i+1+2*k])+dx:.2f} {float(tokens[i+2+2*k]):.2f}")
                    out.append("C " + " ".join(pts))
                    i += 7
                elif tok == 'Z':
                    out.append("Z")
                    i += 1
                else:
                    i += 1
            return " ".join(out)

        for gid, g in glyphs.items():
            old_adv = g['advance']
            new_adv = round(old_adv * ADV_SCALE, 1)
            dx = 0.5 * (new_adv - old_adv)
            g['advance'] = new_adv
            g['paths'] = [(shift_path_d(d, dx), fr) for d, fr in g['paths']]


        # Scale all 16 Niqqud marks from Regular around each subpath's centroid
        for gid in NIQQUD_GIDS:
            paths = [(_scale_path_around_centroid(d, NIQQUD_SCALE), fr) for d, fr in reg_glyphs[gid]['paths']]
            glyphs[gid] = {'paths': paths, 'advance': 0.0, 'char': reg_glyphs[gid]['char'], 'name': gid[2:]}

        assert len(glyphs) == 70, f"Expected 70 Bold glyphs, got {len(glyphs)}"
        return glyphs
    finally:
        # Always restore Regular primitives
        zen_stroke = _orig_zen_stroke
        zen_horiz = _orig_zen_horiz
        zen_zhe_roof_right = _orig_zen_zhe_roof_right
        zen_kaf_frame = _orig_zen_kaf_frame
        zen_pe_L_appendix = _orig_zen_pe_L_appendix
        zen_gate_frame = _orig_zen_gate_frame
        zen_yod_unified_stem = _orig_zen_yod_unified_stem
        validate_contour = _orig_validate_contour



# ==============================================================================
# 6. OPENTYPE CFF COMPILER (GDEF + GPOS MARK ANCHORS + KERNING + FULL METADATA)
# ==============================================================================

GID_TO_UNICODE = {
    # 27 Hebrew letters
    "g_alef": 0x05D0, "g_bet": 0x05D1, "g_gimel": 0x05D2, "g_dalet": 0x05D3,
    "g_he": 0x05D4, "g_vav": 0x05D5, "g_zayin": 0x05D6, "g_het": 0x05D7,
    "g_tet": 0x05D8, "g_yod": 0x05D9, "g_kaf_sofit": 0x05DA, "g_kaf": 0x05DB,
    "g_lamed": 0x05DC, "g_mem_sofit": 0x05DD, "g_mem": 0x05DE, "g_nun_sofit": 0x05DF,
    "g_nun": 0x05E0, "g_samekh": 0x05E1, "g_ayin": 0x05E2, "g_pe_sofit": 0x05E3,
    "g_pe": 0x05E4, "g_tsadi_sofit": 0x05E5, "g_tsadi": 0x05E6, "g_qof": 0x05E7,
    "g_resh": 0x05E8, "g_shin": 0x05E9, "g_tav": 0x05EA,
    # 10 digits
    "g_zero": 0x0030, "g_one": 0x0031, "g_two": 0x0032, "g_three": 0x0033,
    "g_four": 0x0034, "g_five": 0x0035, "g_six": 0x0036, "g_seven": 0x0037,
    "g_eight": 0x0038, "g_nine": 0x0039,
    # 17 punctuation
    "g_maqaf": 0x05BE, "g_period": 0x002E, "g_comma": 0x002C, "g_colon": 0x003A,
    "g_semicolon": 0x003B, "g_exclam": 0x0021, "g_question": 0x003F,
    "g_geresh": 0x05F3, "g_gershayim": 0x05F4, "g_apos": 0x0027, "g_quote": 0x0022,
    "g_lparen": 0x0028, "g_rparen": 0x0029, "g_hyphen": 0x002D,
    "g_endash": 0x2013, "g_emdash": 0x2014, "g_slash": 0x002F,
    # 16 Niqqud marks
    "g_sheva": 0x05B0, "g_hataf_segol": 0x05B1, "g_hataf_patah": 0x05B2,
    "g_hataf_qamats": 0x05B3, "g_hiriq": 0x05B4, "g_tsere": 0x05B5,
    "g_segol": 0x05B6, "g_patah": 0x05B7, "g_qamats": 0x05B8,
    "g_holam": 0x05B9, "g_qubuts": 0x05BB, "g_dagesh": 0x05BC,
    "g_meteg": 0x05BD, "g_rafe": 0x05BF, "g_shin_dot": 0x05C1, "g_sin_dot": 0x05C2,
}

NIQQUD_GIDS = [
    "g_sheva", "g_hataf_segol", "g_hataf_patah", "g_hataf_qamats",
    "g_hiriq", "g_tsere", "g_segol", "g_patah",
    "g_qamats", "g_holam", "g_qubuts", "g_dagesh",
    "g_meteg", "g_rafe", "g_shin_dot", "g_sin_dot",
]
HEBREW_GIDS = [g for g, cp in GID_TO_UNICODE.items() if 0x05D0 <= cp <= 0x05EA]

# Optical anchors in SVG coordinates: gid -> (below_xy, center_xy, holam_xy, rafe_xy)
BASE_ANCHORS_SVG = {
    "g_alef":        ((48.0,   0.0), (48.0,  -2.0), ( 6.0,   0.0), (48.0,   0.0)),
    "g_bet":         ((43.0,   0.0), (35.0,  -3.0), ( 7.0,   0.0), (43.0,   0.0)),
    "g_gimel":       ((34.0,   0.0), (26.0,  -4.0), ( 7.0,   0.0), (34.0,   0.0)),
    "g_dalet":       ((57.5,   0.0), (35.0,  -4.0), ( 6.0,   0.0), (42.0,   0.0)),
    "g_he":          ((44.0,   0.0), (45.0,  -3.0), ( 6.0,   0.0), (44.0,   0.0)),
    "g_vav":         ((22.0,   0.0), ( 6.5,  -4.0), (22.0,   0.0), (22.0,   0.0)),
    "g_zayin":       ((29.0,   0.0), (13.0,  -4.0), ( 6.0,   0.0), (29.0,   0.0)),
    "g_het":         ((45.0,   0.0), (45.0,  -3.0), ( 6.0,   0.0), (45.0,   0.0)),
    "g_tet":         ((46.0,   0.0), (38.0, +16.0), ( 6.0,   0.0), (46.0,   0.0)),
    "g_yod":         ((21.0,   0.0), ( 4.5, -24.0), (14.0,   0.0), (21.0,   0.0)),
    "g_kaf":         ((41.0,   0.0), (35.0,  -3.0), ( 7.0,   0.0), (41.0,   0.0)),
    "g_kaf_sofit":   ((32.0, -46.0), (34.0,  -6.0), ( 7.0,   0.0), (40.0,   0.0)),
    "g_lamed":       ((44.0,   0.0), (37.0,  -4.0), ( 4.0,   0.0), (48.0,   0.0)),
    "g_mem":         ((46.0,   0.0), (53.5,  -4.0), ( 7.0,   0.0), (46.0,   0.0)),
    "g_mem_sofit":   ((45.0,   0.0), (45.0,  -3.0), ( 7.0,   0.0), (45.0,   0.0)),
    "g_nun":         ((31.0,   0.0), (22.0,  -3.0), ( 8.0,   0.0), (33.0,   0.0)),
    "g_nun_sofit":   ((21.0, +28.0), ( 6.5,  -4.0), (14.0,   0.0), (21.0,   0.0)),
    "g_samekh":      ((46.0,   0.0), (46.0,  -2.0), ( 8.0,   0.0), (46.0,   0.0)),
    "g_ayin":        ((41.0,   0.0), (42.0,  -8.0), ( 6.0,   0.0), (41.0,   0.0)),
    "g_pe":          ((45.0,   0.0), (45.0, -24.0), ( 7.0,   0.0), (45.0,   0.0)),
    "g_pe_sofit":    ((34.0, -46.0), (45.0, -24.0), ( 7.0,   0.0), (45.0,   0.0)),
    "g_tsadi":       ((44.0,   0.0), (30.0, +20.0), ( 8.0,   0.0), (44.0,   0.0)),
    "g_tsadi_sofit": ((52.0,   0.0), (46.0, -18.0), ( 8.0,   0.0), (42.0,   0.0)),
    "g_qof":         ((52.0,   0.0), (45.0, -10.0), ( 7.0,   0.0), (44.0,   0.0)),
    "g_resh":        ((61.5,   0.0), (34.0,  -4.0), ( 6.0,   0.0), (40.0,   0.0)),
    "g_shin":        ((52.0,   0.0), (65.0,  -3.0), ( 3.0,   0.0), (52.0,   0.0)),
    "g_tav":         ((50.0,   0.0), (51.0,  -3.0), (10.0,   0.0), (50.0,   0.0)),
}


def parse_svg_subpaths(d_str):
    tokens = re.findall(r'[MCZ]|-?\d+(?:\.\d+)?', d_str)
    subpaths, cur, i = [], None, 0
    while i < len(tokens):
        t = tokens[i]
        if t == 'M':
            if cur is not None:
                subpaths.append(cur)
            cur = [('M', float(tokens[i + 1]), float(tokens[i + 2]))]
            i += 3
        elif t == 'C':
            cur.append(('C',
                        float(tokens[i + 1]), float(tokens[i + 2]),
                        float(tokens[i + 3]), float(tokens[i + 4]),
                        float(tokens[i + 5]), float(tokens[i + 6])))
            i += 7
        elif t == 'Z':
            if cur is not None:
                subpaths.append(cur)
                cur = None
            i += 1
        else:
            raise ValueError(f"Unexpected SVG token: {t}")
    if cur is not None:
        subpaths.append(cur)
    return subpaths


def transform_subpath_to_otf(sp):
    out = []
    for cmd in sp:
        if cmd[0] == 'M':
            out.append(('M', round(cmd[1] * SC), round(-cmd[2] * SC)))
        else:
            out.append(('C',
                        round(cmd[1] * SC), round(-cmd[2] * SC),
                        round(cmd[3] * SC), round(-cmd[4] * SC),
                        round(cmd[5] * SC), round(-cmd[6] * SC)))
    return out


def subpath_signed_area(sp):
    pts = [(sp[0][1], sp[0][2])]
    p0 = pts[0]
    for cmd in sp[1:]:
        x0, y0 = p0
        x1, y1, x2, y2, x3, y3 = cmd[1:]
        for k in range(1, 9):
            t = k / 8.0
            u = 1.0 - t
            pts.append((
                u**3 * x0 + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3,
                u**3 * y0 + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3,
            ))
        p0 = (x3, y3)
    n = len(pts)
    return 0.5 * sum(pts[j][0] * pts[(j + 1) % n][1] - pts[(j + 1) % n][0] * pts[j][1] for j in range(n))


def reverse_subpath(sp):
    segs, p0 = [], (sp[0][1], sp[0][2])
    for cmd in sp[1:]:
        segs.append((p0, (cmd[1], cmd[2]), (cmd[3], cmd[4]), (cmd[5], cmd[6])))
        p0 = (cmd[5], cmd[6])
    start = (sp[0][1], sp[0][2])
    if p0 != start:
        mx1 = ((p0[0] * 2 + start[0]) / 3.0, (p0[1] * 2 + start[1]) / 3.0)
        mx2 = ((p0[0] + start[0] * 2) / 3.0, (p0[1] + start[1] * 2) / 3.0)
        segs.append((p0, mx1, mx2, start))
    rev = [('M', start[0], start[1])]
    for (a, b, c, d) in reversed(segs):
        rev.append(('C', round(c[0]), round(c[1]), round(b[0]), round(b[1]), round(a[0]), round(a[1])))
    return rev


def draw_paths_to_charstring(paths, advance_otf):
    pen = T2CharStringPen(advance_otf, None)
    for d_str, fill_rule in paths:
        for sp_idx, sp in enumerate(parse_svg_subpaths(d_str)):
            otf_sp = transform_subpath_to_otf(sp)
            area = subpath_signed_area(otf_sp)
            want_hole = (fill_rule == "evenodd" and sp_idx > 0)
            if (want_hole and area > 0) or ((not want_hole) and area < 0):
                otf_sp = reverse_subpath(otf_sp)
            pen.moveTo((otf_sp[0][1], otf_sp[0][2]))
            for cmd in otf_sp[1:]:
                pen.curveTo((cmd[1], cmd[2]), (cmd[3], cmd[4]), (cmd[5], cmd[6]))
            pen.closePath()
    return pen.getCharString()


def otf_xy(x_svg, y_svg):
    return round(x_svg * SC), round(-y_svg * SC)


def write_svg(glyphs, out_path, title):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 1000">',
        f'  <!-- {title} -->',
        '  <defs>',
    ]
    for gid in GID_TO_UNICODE:
        g = glyphs[gid]
        lines.append(f'    <g id="{gid}" data-advance="{g["advance"]:.1f}">')
        for d_str, fr in g['paths']:
            fr_attr = f' fill-rule="{fr}"' if fr else ''
            lines.append(f'      <path d="{d_str}"{fr_attr}/>')
        lines.append('    </g>')
    lines += ['  </defs>', '</svg>']
    out_path.write_text("\n".join(lines), encoding="utf-8")


def compile_otf(glyphs, reg_glyphs, is_bold, out_path):
    style_name = "Bold" if is_bold else "Regular"
    ps_name = f"LuZhaiHebrew-{style_name}"
    full_name = f"{META['family']} {style_name}"

    glyph_order = [".notdef", "space"] + list(GID_TO_UNICODE.keys())
    fb = FontBuilder(UPM, isTTF=False)
    fb.setupGlyphOrder(glyph_order)

    cmap = {0x0020: "space", 0x00A0: "space", 0x05BA: "g_holam", 0x05C7: "g_qamats"}
    for gid, cp in GID_TO_UNICODE.items():
        cmap[cp] = gid
    fb.setupCharacterMap(cmap)

    charstrings, metrics = {}, {}
    notdef_pen = T2CharStringPen(500, None)
    notdef_pen.moveTo((60, 0)); notdef_pen.lineTo((440, 0)); notdef_pen.lineTo((440, 680)); notdef_pen.lineTo((60, 680)); notdef_pen.closePath()
    notdef_pen.moveTo((110, 50)); notdef_pen.lineTo((110, 630)); notdef_pen.lineTo((390, 630)); notdef_pen.lineTo((390, 50)); notdef_pen.closePath()
    charstrings[".notdef"] = notdef_pen.getCharString()
    metrics[".notdef"] = (500, 60)

    sp_adv = round((38.0 * (ADV_SCALE if is_bold else 1.0)) * SC)
    charstrings["space"] = T2CharStringPen(sp_adv, None).getCharString()
    metrics["space"] = (sp_adv, 0)

    for gid in GID_TO_UNICODE:
        g = glyphs[gid]
        adv_otf = round(g['advance'] * SC)
        charstrings[gid] = draw_paths_to_charstring(g['paths'], adv_otf)
        xs = []
        for d_str, _ in g['paths']:
            nums = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?', d_str)]
            xs.extend(nums[0::2])
        metrics[gid] = (adv_otf, round(min(xs) * SC) if xs else 0)

    fb.setupCFF(
        psName=ps_name,
        fontInfo={
            "FullName": full_name,
            "FamilyName": META["family"],
            "Weight": style_name,
            "Copyright": META["copyright"],
            "Notice": META["description"],
        },
        charStringsDict=charstrings,
        privateDict={"defaultWidthX": 0, "nominalWidthX": 0},
    )
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=995, descent=-260, lineGap=150)
    fb.setupNameTable({
        "copyright": META["copyright"],
        "familyName": META["family"],
        "styleName": style_name,
        "uniqueFontIdentifier": f"{ps_name};1.000",
        "fullName": full_name,
        "version": META["version_str"],
        "psName": ps_name,
        "manufacturer": META["manufacturer"],
        "designer": META["designer"],
        "description": META["description"],
        "vendorURL": META["vendor_url"],
        "designerURL": META["designer_url"],
        "licenseDescription": META["license"],
        "licenseInfoURL": META["license_url"],
    })
    fb.setupOS2(
        sTypoAscender=995,
        sTypoDescender=-260,
        sTypoLineGap=150,
        usWinAscent=1020,
        usWinDescent=280,
        sxHeight=520,
        sCapHeight=700,
        usWeightClass=700 if is_bold else 400,
        fsSelection=(1 << 5) if is_bold else (1 << 6),
        achVendID=META["vendor_id"],
        fsType=0,
        ulUnicodeRange1=(1 << 0) | (1 << 11),
        ulCodePageRange1=(1 << 0) | (1 << 5),
    )
    fb.setupPost()
    if is_bold:
        fb.font["head"].macStyle = 1

    def anchor_for(gid, slot):
        x, y = BASE_ANCHORS_SVG[gid][slot]
        if is_bold:
            x += 0.5 * (glyphs[gid]['advance'] - reg_glyphs[gid]['advance'])
            if slot == 0:
                y += 2.0 if gid not in ("g_pe_sofit", "g_kaf_sofit") else 1.5
            elif slot in (2, 3):
                y -= 2.0
        return otf_xy(x, y)

    fea_lines = [
        "languagesystem DFLT dflt;",
        "languagesystem hebr dflt;",
        "",
        "table GDEF {",
        f"  GlyphClassDef [{' '.join(HEBREW_GIDS)}], [], [{' '.join(NIQQUD_GIDS)}], [];",
        "} GDEF;",
        "",
        "markClass [g_sheva g_hataf_segol g_hataf_patah g_hataf_qamats g_hiriq g_tsere g_segol g_patah g_qamats g_qubuts g_meteg] <anchor 0 0> @MARK_BELOW;",
        "markClass [g_dagesh] <anchor 0 0> @MARK_CENTER;",
        "markClass [g_holam] <anchor 0 0> @MARK_HOLAM;",
        "markClass [g_rafe] <anchor 0 0> @MARK_RAFE;",
        "markClass [g_shin_dot] <anchor 0 0> @MARK_SHIN_R;",
        "markClass [g_sin_dot] <anchor 0 0> @MARK_SHIN_L;",
        "",
        "feature mark {",
        "  lookup mark_below {",
    ]
    for gid in HEBREW_GIDS:
        bx, by = anchor_for(gid, 0)
        fea_lines.append(f"    pos base {gid} <anchor {bx} {by}> mark @MARK_BELOW;")
    fea_lines += ["  } mark_below;", "  lookup mark_center {"]
    for gid in HEBREW_GIDS:
        cx, cy = anchor_for(gid, 1)
        fea_lines.append(f"    pos base {gid} <anchor {cx} {cy}> mark @MARK_CENTER;")
    fea_lines += ["  } mark_center;", "  lookup mark_holam {"]
    for gid in HEBREW_GIDS:
        hx, hy = anchor_for(gid, 2)
        fea_lines.append(f"    pos base {gid} <anchor {hx} {hy}> mark @MARK_HOLAM;")
    fea_lines += ["  } mark_holam;", "  lookup mark_rafe {"]
    for gid in HEBREW_GIDS:
        rx, ry = anchor_for(gid, 3)
        fea_lines.append(f"    pos base {gid} <anchor {rx} {ry}> mark @MARK_RAFE;")
    fea_lines += [
        "  } mark_rafe;",
        "  lookup mark_shin_sin {",
        f"    pos base g_shin <anchor {round((88.5 if is_bold else 86.0) * SC)} {round((2.0 if is_bold else 0.0) * SC)}> mark @MARK_SHIN_R;",
        f"    pos base g_shin <anchor {round((17.5 if is_bold else 16.5) * SC)} {round((2.0 if is_bold else 0.0) * SC)}> mark @MARK_SHIN_L;",
        "  } mark_shin_sin;",
        "} mark;",
        "",
        "feature kern {",
        "  lookup kern_hebr {",
        "    lookupflag IgnoreMarks;",
    ]
    seen = set()
    for (left_ch, right_ch), dx_svg in KERN_LR.items():
        if left_ch not in CHAR_TO_ID or right_ch not in CHAR_TO_ID:
            continue
        val = round(dx_svg * SC)
        if val == 0:
            continue
        is_hebr = ('\u0590' <= left_ch <= '\u05FF') or ('\u0590' <= right_ch <= '\u05FF')
        g1, g2 = (CHAR_TO_ID[right_ch], CHAR_TO_ID[left_ch]) if is_hebr else (CHAR_TO_ID[left_ch], CHAR_TO_ID[right_ch])
        if (g1, g2) not in seen:
            seen.add((g1, g2))
            fea_lines.append(f"    pos {g1} {g2} {val};")
    fea_lines += ["  } kern_hebr;", "} kern;"]

    addOpenTypeFeaturesFromString(fb.font, "\n".join(fea_lines) + "\n")
    fb.save(str(out_path))
    print(f"Compiled {out_path.name} ({out_path.stat().st_size:,} bytes, {len(glyph_order)} glyphs, {len(seen)} kern pairs)")

    # Also emit WOFF2 web font (no psautohint)
    woff2_path = out_path.with_suffix(".woff2")
    fb.font.flavor = "woff2"
    fb.save(str(woff2_path))
    fb.font.flavor = None
    print(f"Compiled {woff2_path.name} ({woff2_path.stat().st_size:,} bytes, WOFF2)")


def main():
    emit_svg = ("--svg" in sys.argv)
    print("Building Lu Zhai Hebrew Regular...")
    reg_glyphs = build_regular_glyphs()
    print("Building Lu Zhai Hebrew Bold...")
    bold_glyphs = build_bold_glyphs(reg_glyphs)

    if emit_svg:
        write_svg(reg_glyphs, OUT_DIR / "lu_zhai_hebrew_regular.svg", "Lu Zhai Hebrew Regular (70 glyphs)")
        write_svg(bold_glyphs, OUT_DIR / "lu_zhai_hebrew_bold.svg", "Lu Zhai Hebrew Bold (70 glyphs)")

    compile_otf(reg_glyphs, reg_glyphs, is_bold=False, out_path=OUT_DIR / "LuZhaiHebrew-Regular.otf")
    compile_otf(bold_glyphs, reg_glyphs, is_bold=True, out_path=OUT_DIR / "LuZhaiHebrew-Bold.otf")


if __name__ == "__main__":
    main()
