import math
import sys
import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN, K_ESCAPE, K_SPACE
from OpenGL.GL import *
from OpenGL.GLU import *

# Blooming Particle Bouquet v2.0 (Balanced Blooms + Rose Buds + Plum Lace Wrap)
# Procedural 3D point-cloud lilies, tulips, yellow buds, rose buds, foliage,
# seamless 360° deep-plum lace wrap, champagne-rose satin bow, motes & butterfly.

W, H = 1100, 760
RNG = np.random.default_rng(2026)
LIGHT_DIR = np.array([0.18, -0.78, 0.59], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


def pack_cloud(pts, cols, sizes):
    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(cols, dtype=np.float32),
        np.asarray(sizes, dtype=np.float32),
    )


def shade_points(pts, cols, center, strength=0.22):
    rel = pts - np.asarray(center, dtype=np.float32)
    n = rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-6)
    ndotl = np.clip(n @ LIGHT_DIR, -1.0, 1.0)
    factor = (1.0 - strength * 0.45) + strength * (0.5 + 0.5 * ndotl)
    return np.clip(cols * factor[:, None], 0.0, 1.0)


def make_reference_lily(scale=1.0, phase=0.0):
    """Blush-cream trumpet lily with clean magenta stripes and pollen tips (no stray lines)."""
    pts, cols, sizes = [], [], []
    for p in range(6):
        theta0 = (2.0 * math.pi * p / 6.0) + phase
        n_pts = 540
        u = RNG.random(n_pts)
        v = RNG.uniform(-1.0, 1.0, n_pts)

        width = (np.sin(np.pi * (u ** 0.72)) ** 0.56) * (1.0 - 0.22 * (u ** 2.2))
        radial = (0.05 + 0.84 * u) * scale
        ang = theta0 + (v * 0.32 * width * scale) / np.maximum(radial, 0.07)
        z = (0.48 * (u ** 0.85) - 0.22 * (u ** 2.6) + 0.035 * np.cos(v * math.pi) * np.sin(u * math.pi)) * scale

        stripe = np.exp(-((v / 0.24) ** 2)) * np.clip((u - 0.14) / 0.66, 0.0, 1.0)
        base_c = np.array([0.99, 0.94, 0.95], dtype=np.float32)
        stripe_c = np.array([0.91, 0.34, 0.55], dtype=np.float32)
        c = (1.0 - stripe[:, None] * 0.70) * base_c + (stripe[:, None] * 0.70) * stripe_c

        rim = (np.abs(v) > 0.72) & (u > 0.30)
        c[rim] = c[rim] * 0.84 + np.array([0.16, 0.05, 0.10], dtype=np.float32)

        speckle = (u > 0.20) & (u < 0.52) & (np.abs(v) < 0.32) & (RNG.random(n_pts) < 0.035)
        c[speckle] = np.array([0.56, 0.14, 0.30], dtype=np.float32)

        pts.append(np.column_stack([radial * np.cos(ang), radial * np.sin(ang), z]))
        cols.append(np.clip(c, 0.0, 1.0))
        sizes.append(RNG.uniform(1.8, 3.2, n_pts))

    # Compact pollen anther clusters only (no long filament lines between blooms)
    for s_idx in range(6):
        ang = (2.0 * math.pi * s_idx / 6.0) + phase + 0.26
        r = 0.18 * scale
        z = 0.26 * scale
        anther = np.array([[r * math.cos(ang), r * math.sin(ang), z]], dtype=np.float32) + RNG.normal(0.0, 0.018 * scale, (10, 3))
        pts.append(anther.astype(np.float32))
        cols.append(np.tile(np.array([[0.82, 0.42, 0.22]], dtype=np.float32), (10, 1)))
        sizes.append(np.full(10, 2.5, dtype=np.float32))

    pts_arr = np.vstack(pts)
    cols_arr = shade_points(pts_arr, np.vstack(cols), (0.0, -0.15 * scale, 0.22 * scale), 0.22)
    return pack_cloud(pts_arr, cols_arr, np.concatenate(sizes))


def make_tulip_bud_cloud(variant="violet", scale=1.0, phase=0.0):
    """Proportional egg-shaped tulip in balanced violet or magenta-berry."""
    pts, cols, sizes = [], [], []
    if variant == "magenta":
        pal = np.array([[0.80, 0.17, 0.48], [0.91, 0.29, 0.59], [0.66, 0.12, 0.38]], np.float32)
        tip_c = np.array([0.98, 0.64, 0.78], np.float32)
    else:
        pal = np.array([[0.46, 0.26, 0.76], [0.62, 0.42, 0.90], [0.36, 0.19, 0.60]], np.float32)
        tip_c = np.array([0.85, 0.72, 0.99], np.float32)

    layers = [(3, 0.0, 1.00, 0.66, 350), (3, math.pi / 3.0, 0.84, 0.60, 290)]
    for count, offset, r_scale, h, n_pts in layers:
        for p in range(count):
            theta0 = (2.0 * math.pi * p / count) + phase + offset
            u = RNG.random(n_pts)
            v = RNG.uniform(-1.0, 1.0, n_pts)
            profile = np.sin(math.pi * (0.14 + 0.76 * u)) ** 0.76
            radial = (0.03 + 0.33 * profile) * r_scale * scale
            ang = theta0 + (v * 0.22 * profile * scale) / np.maximum(radial, 0.05)
            z = (h * (u ** 1.06) - 0.04 * (v ** 2) * u) * scale

            c = pal[RNG.integers(0, len(pal), n_pts)].copy()
            tip_mask = u > 0.78
            c[tip_mask] = c[tip_mask] * 0.42 + tip_c * 0.58
            pts.append(np.column_stack([radial * np.cos(ang), radial * np.sin(ang), z]))
            cols.append(c)
            sizes.append(RNG.uniform(2.1, 3.5, n_pts))

    pts_arr = np.vstack(pts)
    cols_arr = shade_points(pts_arr, np.vstack(cols), (0.0, -0.1 * scale, 0.28 * scale), 0.26)
    return pack_cloud(pts_arr, cols_arr, np.concatenate(sizes))


def make_yellow_bud(scale=1.0, phase=0.0):
    """Compact, tucked-in yellow/chartreuse lily bud with soft petal seams."""
    n = 360
    u = RNG.random(n)
    a = RNG.uniform(0.0, 2.0 * math.pi, n) + phase
    r = (0.02 + 0.14 * np.sin(math.pi * (u ** 0.88)) ** 0.85) * scale
    z = (1.02 * u) * scale
    pts = np.column_stack([r * np.cos(a), r * np.sin(a), z])

    seam = np.abs(np.sin(a * 3.0))
    ridge = 0.5 + 0.5 * np.cos(a * 3.0)
    base_c = np.array([0.52, 0.72, 0.22], dtype=np.float32)
    tip_c = np.array([0.97, 0.88, 0.36], dtype=np.float32)
    cols = (1.0 - u[:, None]) * base_c + u[:, None] * tip_c
    cols *= (0.86 + 0.20 * ridge)[:, None]
    cols[seam < 0.08] *= 0.74

    cols = shade_points(pts, np.clip(cols, 0.0, 1.0), (0.0, -0.1 * scale, 0.50 * scale), 0.20)
    return pack_cloud(pts, cols, RNG.uniform(1.9, 3.0, n))


def make_rose_bud(variant="blush", scale=1.0, phase=0.0):
    """Compact spiral-cupped rose bud for filling middle gaps between blooms."""
    pts, cols, sizes = [], [], []
    if variant == "mauve":
        pal = np.array([[0.76, 0.34, 0.54], [0.88, 0.48, 0.66], [0.58, 0.22, 0.40]], np.float32)
        tip_c = np.array([0.97, 0.76, 0.84], np.float32)
    else:
        pal = np.array([[0.94, 0.54, 0.66], [0.99, 0.68, 0.78], [0.80, 0.38, 0.52]], np.float32)
        tip_c = np.array([1.00, 0.86, 0.90], np.float32)

    rings = [
        (3, 0.08, 0.44, 0.05, 170),
        (4, 0.16, 0.40, 0.10, 210),
        (5, 0.23, 0.35, 0.15, 240),
    ]
    for r_idx, (count, r_base, h, lip_roll, n_pts) in enumerate(rings):
        ring_phase = phase + r_idx * 0.75
        for p in range(count):
            theta0 = (2.0 * math.pi * p / count) + ring_phase
            u = RNG.random(n_pts)
            v = RNG.uniform(-1.0, 1.0, n_pts)
            profile = np.sin(math.pi * (0.12 + 0.78 * u)) ** 0.72
            radial = (0.02 + r_base * profile - lip_roll * (u ** 2.6) * (v ** 2)) * scale
            ang = theta0 + (v * 0.22 * profile * scale) / np.maximum(radial, 0.04)
            z = (h * (u ** 1.05) - 0.04 * (v ** 2) * u) * scale

            c = pal[RNG.integers(0, len(pal), n_pts)].copy()
            rim = u > 0.78
            c[rim] = c[rim] * 0.45 + tip_c * 0.55
            pts.append(np.column_stack([radial * np.cos(ang), radial * np.sin(ang), z]))
            cols.append(c)
            sizes.append(RNG.uniform(1.9, 3.0, n_pts))

    # Tiny green calyx base under the bud
    n_cal = 90
    a_c = RNG.uniform(0.0, 2.0 * math.pi, n_cal)
    u_c = RNG.random(n_cal)
    r_c = (0.03 + 0.12 * (1.0 - u_c) * (0.65 + 0.35 * np.cos(a_c * 5.0))) * scale
    pts.append(np.column_stack([r_c * np.cos(a_c), r_c * np.sin(a_c), (-0.08 + 0.10 * u_c) * scale]))
    cols.append(np.tile(np.array([[0.16, 0.38, 0.18]], np.float32), (n_cal, 1)))
    sizes.append(RNG.uniform(1.6, 2.3, n_cal))

    pts_arr = np.vstack(pts)
    cols_arr = shade_points(pts_arr, np.vstack(cols), (0.0, -0.12 * scale, 0.22 * scale), 0.25)
    return pack_cloud(pts_arr, cols_arr, np.concatenate(sizes))


def make_stem_and_foliage(waist, specs):
    """Bundled stems + restrained backing foliage so the front blooms stay clean."""
    pts, cols, sizes = [], [], []
    p0 = np.array(waist, dtype=np.float32)

    for x, y, z, _, _, kind, _ in specs:
        p2 = np.array([x, y, z + (0.14 if kind == "bud" else 0.02)], dtype=np.float32)
        p1 = np.array([x * 0.28, y * 0.28, (p0[2] + p2[2]) * 0.50], dtype=np.float32)
        t = RNG.random(120)[:, None]
        curve = ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * p1 + (t ** 2) * p2 + RNG.normal(0, 0.009, (120, 3))
        pts.append(curve)
        cols.append(np.tile(np.array([[0.13, 0.32, 0.13]], np.float32), (120, 1)) * RNG.uniform(0.84, 1.08, (120, 1)))
        sizes.append(RNG.uniform(1.5, 2.2, 120))

    for i in range(14):
        ang = 2.0 * math.pi * i / 14.0 + 0.22
        origin = np.array([0.42 * math.cos(ang), 0.28 * math.sin(ang) + 0.18, -0.95], dtype=np.float32)
        length = 1.25 + 0.32 * (i % 2)
        d = np.array([math.cos(ang) * 0.52, math.sin(ang) * 0.32 + 0.15, 0.85], dtype=np.float32)
        d /= np.linalg.norm(d)
        side = np.array([-d[1], d[0], 0.08], dtype=np.float32)
        side /= np.linalg.norm(side)

        tl = RNG.random(185)
        across = RNG.uniform(-1.0, 1.0, 185) * np.sin(np.pi * tl) * 0.19
        lp = origin[None, :] + np.outer(tl * length, d) + np.outer(across, side)
        lp[:, 2] += 0.10 * np.sin(np.pi * tl)
        pts.append(lp)
        pal = np.array([[0.07, 0.23, 0.11], [0.11, 0.31, 0.14], [0.15, 0.37, 0.16]], np.float32)
        cols.append(pal[RNG.integers(0, len(pal), 185)] * RNG.uniform(0.85, 1.08, (185, 1)))
        sizes.append(RNG.uniform(1.7, 2.6, 185))

    pts_arr = np.vstack(pts)
    cols_arr = shade_points(pts_arr, np.clip(np.vstack(cols), 0.0, 1.0), (0.0, -0.1, 0.2), 0.18)
    return pack_cloud(pts_arr, cols_arr, np.concatenate(sizes))


def make_bouquet_cover():
    """Seamless 360° Deep Plum liner + eggplant/mauve lace-mesh wrap + champagne-rose satin bow."""
    pts, cols, sizes = [], [], []

    # 1. Seamless 360° dark dusky-plum inner liner (keeps blooms popping cleanly)
    n_liner = 6400
    u_l = RNG.random(n_liner)
    a_l = RNG.uniform(-math.pi, math.pi, n_liner)
    back_t = 0.5 * (1.0 + np.cos(a_l))  # 0 at front (-Y), 1 at back (+Y)
    ruffle_l = 0.08 * np.sin(a_l * 5.0 + 0.4) * (u_l ** 1.1)
    r_l = 0.45 + (0.98 + 0.42 * back_t) * (u_l ** 0.92) + ruffle_l
    lx = r_l * np.sin(a_l) * 0.92
    ly = 0.14 + 0.34 * np.cos(a_l) + 0.36 * back_t * u_l
    lz = -1.10 + (1.38 + 1.48 * back_t) * (u_l ** 0.95)
    liner_base = np.array([0.16, 0.09, 0.21], dtype=np.float32)
    liner_tip = np.array([0.36, 0.22, 0.44], dtype=np.float32)
    liner_col = liner_base * (1.0 - u_l[:, None]) + liner_tip * u_l[:, None]
    liner_col *= (0.76 + 0.24 * (1.0 - back_t * 0.45))[:, None]
    pts.append(np.column_stack([lx, ly, lz]))
    cols.append(np.clip(liner_col * RNG.uniform(0.90, 1.06, (n_liner, 1)), 0.0, 1.0))
    sizes.append(RNG.uniform(1.8, 2.9, n_liner))

    def lace_web_mask(coord_a, coord_b, freq=6.0, thresh=0.40):
        w1 = np.abs(np.sin(coord_a * freq + 0.6 * np.cos(coord_b * freq * 0.7)))
        w2 = np.abs(np.sin(coord_b * freq * 1.15 - 0.5 * np.sin(coord_a * freq * 0.8)))
        w3 = np.abs(np.cos((coord_a + coord_b) * freq * 0.65))
        return np.minimum(w1, np.minimum(w2, w3)) < thresh

    # 2. Tapered eggplant/mauve lace-mesh lower sleeve (waist z=-0.95 down to z=-3.10)
    n_cone = 17500
    t = RNG.random(n_cone)
    a = RNG.uniform(-math.pi, math.pi, n_cone)
    r = 0.30 + 0.95 * t
    z = -0.95 - 2.15 * t
    cx = r * np.sin(a) * 0.86
    cy = r * np.cos(a) * 0.62
    mask_c = lace_web_mask(a * 2.2, t * 5.2, freq=6.5, thresh=0.40)
    cx, cy, z, a_m, t_m = cx[mask_c], cy[mask_c], z[mask_c], a[mask_c], t[mask_c]

    sheen_c = 0.74 + 0.28 * (-np.cos(a_m))
    mesh_base = np.array([0.28, 0.14, 0.36], dtype=np.float32)
    mesh_hi = np.array([0.58, 0.38, 0.68], dtype=np.float32)
    hi_mix = (0.30 + 0.70 * t_m)[:, None]
    col_c = (mesh_base * (1.0 - hi_mix) + mesh_hi * hi_mix) * sheen_c[:, None]
    pts.append(np.column_stack([cx, cy, z]))
    cols.append(np.clip(col_c, 0.0, 1.0))
    sizes.append(RNG.uniform(1.7, 2.6, len(cx)))

    # 3. Single continuous 360° lace-mesh wrap continuation
    n_wrap = 34000
    u = RNG.random(n_wrap)
    theta = RNG.uniform(-math.pi, math.pi, n_wrap)
    back_factor = 0.5 * (1.0 + np.cos(theta))

    wave = 0.11 * np.sin(theta * 3.0 + 0.5) * (u ** 1.1) + 0.06 * np.cos(theta * 5.0) * (u ** 1.4)
    cup_in = -0.22 * (u ** 2.4) * (0.35 + 0.65 * back_factor)
    rad = 0.46 + (1.18 + 0.46 * back_factor) * (u ** 0.84) + wave + cup_in

    wx = rad * np.sin(theta) * 0.95
    wy = 0.18 + 0.34 * np.cos(theta) + 0.44 * back_factor * (u ** 0.9)
    wz = -1.04 + (1.36 + 1.72 * back_factor) * (u ** 0.92) + 0.07 * np.sin(theta * 4.0) * u

    mask_w = lace_web_mask(theta * 2.2, u * 7.4, freq=5.0, thresh=0.41)
    wx, wy, wz = wx[mask_w], wy[mask_w], wz[mask_w]
    u_m = u[mask_w]
    back_m = back_factor[mask_w]

    rim_tint = np.clip(0.45 + 0.55 * u_m, 0.0, 1.0)
    depth_shade = 1.0 - 0.24 * back_m
    col_w = (
        np.array([0.32, 0.16, 0.41], dtype=np.float32) * (1.0 - rim_tint[:, None])
        + np.array([0.65, 0.44, 0.74], dtype=np.float32) * rim_tint[:, None]
    ) * depth_shade[:, None]
    pts.append(np.column_stack([wx, wy, wz]))
    cols.append(np.clip(col_w, 0.0, 1.0))
    sizes.append(RNG.uniform(1.8, 2.8, len(wx)))

    # Soft champagne-rose satin bow as the single bright focal accent at the waist
    def champagne_rose_color(u_across, along_spec, base_shade=1.0):
        edge_fold = 0.52 + 0.48 * (1.0 - (2.0 * u_across - 1.0) ** 2)
        spec = np.exp(-(((u_across - 0.35) / 0.18) ** 2)) * (0.65 + 0.35 * along_spec)
        deep_tint = np.array([0.52, 0.32, 0.38], dtype=np.float32)
        mid_tint = np.array([0.82, 0.60, 0.64], dtype=np.float32)
        hi_tint = np.array([0.99, 0.90, 0.88], dtype=np.float32)
        c = deep_tint * (1.0 - edge_fold[:, None]) + mid_tint * edge_fold[:, None]
        c = c * (1.0 - spec[:, None] * 0.62) + hi_tint * (spec[:, None] * 0.62)
        return np.clip(c * base_shade, 0.0, 1.0)

    # 4. Satin waist band
    n_band = 2400
    a_r = RNG.uniform(0.0, 2.0 * math.pi, n_band)
    u_band = RNG.random(n_band)
    band_z = -1.14 + 0.20 * u_band
    band_pts = np.column_stack([0.50 * np.cos(a_r), 0.36 * np.sin(a_r), band_z])
    along_spec = 0.5 + 0.5 * (-np.sin(a_r))
    pts.append(band_pts)
    cols.append(champagne_rose_color(u_band, along_spec, base_shade=0.95))
    sizes.append(RNG.uniform(2.4, 3.1, n_band))

    # 5. Twin satin bow loops + center knot
    for side_bow in (-1.0, 1.0):
        n_loop = 1350
        s = RNG.random(n_loop)
        w = RNG.random(n_loop)
        pinch = 0.35 + 0.65 * np.sin(math.pi * s)
        bx = side_bow * (0.05 + 0.48 * s)
        by = -0.39 - 0.14 * np.sin(math.pi * s) * (0.4 + 0.6 * w)
        bz = -1.04 + (w - 0.5) * 0.35 * pinch + 0.04 * np.sin(math.pi * s)
        pts.append(np.column_stack([bx, by, bz]))
        cols.append(champagne_rose_color(w, 0.5 + 0.5 * s, base_shade=1.05))
        sizes.append(RNG.uniform(2.5, 3.3, n_loop))

    n_knot = 420
    u_k = RNG.random(n_knot)
    knot_pts = np.column_stack([
        RNG.normal(0.0, 0.042, n_knot),
        -0.44 + RNG.normal(0.0, 0.018, n_knot),
        -1.14 + 0.20 * u_k + RNG.normal(0.0, 0.012, n_knot),
    ])
    pts.append(knot_pts.astype(np.float32))
    cols.append(champagne_rose_color(u_k, np.full(n_knot, 0.45, np.float32), base_shade=0.84))
    sizes.append(RNG.uniform(2.6, 3.2, n_knot))

    # 6. Flowing satin ribbon tails (vectorized NumPy trig)
    for side_tail in (-1.0, 1.0):
        n_tail = 920
        u_t = RNG.random(n_tail)
        w_t = RNG.random(n_tail)
        ribbon_w = (0.14 + 0.05 * u_t) * (w_t - 0.5)
        twist = np.cos(u_t * 2.2)
        tx = side_tail * (0.07 + 0.34 * u_t + 0.05 * np.sin(u_t * 5.0)) + ribbon_w * twist
        ty = -0.42 - 0.06 * u_t + 0.05 * ribbon_w * np.sin(u_t * 2.2)
        tz = -1.12 - 0.92 * u_t + 0.14 * ribbon_w * (1.0 - 0.3 * twist)
        pts.append(np.column_stack([tx, ty, tz]))
        cols.append(champagne_rose_color(w_t, 1.0 - 0.35 * u_t, base_shade=0.98))
        sizes.append(RNG.uniform(2.4, 3.1, n_tail))

    return pack_cloud(np.vstack(pts), np.clip(np.vstack(cols), 0.0, 1.0), np.concatenate(sizes))


def make_motes():
    n = 420
    pts = np.column_stack([RNG.uniform(-4.5, 4.5, n), RNG.uniform(-4.5, 4.5, n), RNG.uniform(-3.0, 3.4, n)]).astype(np.float32)
    phases = RNG.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
    pal = np.array([[1.00, 0.84, 0.91], [0.98, 0.90, 0.55], [0.84, 0.70, 1.00]], np.float32)
    return pts, pal[RNG.integers(0, len(pal), n)], phases


def make_butterfly_template():
    wings = []
    for side in (-1.0, 1.0):
        n = 680
        u = RNG.random(n)
        v = RNG.uniform(-1.0, 1.0, n)
        bx = side * 0.46 * u
        by = 0.26 * np.sin(np.pi * u) * v
        bz = 0.09 * np.abs(v)
        t_col = np.clip(u * 0.75 + 0.25 * np.abs(v), 0.0, 1.0)
        cols = np.column_stack([0.18 + 0.30 * t_col, 0.50 + 0.28 * (1.0 - 0.5 * t_col), np.ones(n) * 0.98])
        wings.append((side, u, bx, by, bz, np.clip(cols * RNG.uniform(0.80, 1.14, (n, 1)), 0.0, 1.0)))
    q = np.linspace(0.0, 1.0, 80, dtype=np.float32)
    body = (np.column_stack([RNG.normal(0, 0.012, 80), RNG.normal(0, 0.012, 80), -0.18 + 0.36 * q]),
            np.tile(np.array([[0.10, 0.12, 0.24]], np.float32), (80, 1)))
    return wings, body


def draw_cloud(data, point_scale=1.0, alpha=1.0):
    pts, cols, _ = data
    glPointSize(2.1 * point_scale)
    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, pts)
    if alpha >= 0.999:
        glColorPointer(3, GL_FLOAT, 0, cols)
    else:
        rgba = np.empty((len(cols), 4), np.float32)
        rgba[:, :3] = cols
        rgba[:, 3] = alpha
        glColorPointer(4, GL_FLOAT, 0, rgba)
    glDrawArrays(GL_POINTS, 0, len(pts))
    glDisableClientState(GL_COLOR_ARRAY)
    glDisableClientState(GL_VERTEX_ARRAY)


def butterfly_pos(t):
    return np.array([2.25 * math.cos(t * 0.60), 1.90 * math.sin(t * 0.60), 1.25 + 0.55 * math.sin(t * 1.0)], np.float32)


def draw_butterfly(t, wings_tmpl, body_tmpl, trail):
    pos = butterfly_pos(t)
    flap = math.sin(t * 9.5) + 0.18 * math.sin(t * 19.0)
    all_pts, all_cols = [], []
    for side, u, bx, by, bz, cols in wings_tmpl:
        fold = side * flap * 0.85 * (0.35 + 0.65 * u)
        wx = bx * np.cos(fold) - bz * np.sin(fold)
        wz = bx * np.sin(fold) + bz * np.cos(fold)
        all_pts.append(np.column_stack([wx, by, wz]) + pos)
        all_cols.append(cols)
    b_pts, b_cols = body_tmpl
    all_pts.append(b_pts + pos)
    all_cols.append(b_cols)

    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    draw_cloud((np.vstack(all_pts).astype(np.float32), np.vstack(all_cols).astype(np.float32), None), 1.05, 1.0)

    if len(trail) > 1:
        arr = np.asarray(trail, np.float32)
        fade = np.linspace(0.05, 0.85, len(arr), dtype=np.float32)
        rgba = np.column_stack([0.62 + 0.28 * fade, 0.78 + 0.18 * fade, np.ones_like(fade), fade * 0.55]).astype(np.float32)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glPointSize(4.0)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, arr)
        glColorPointer(4, GL_FLOAT, 0, rgba)
        glDrawArrays(GL_POINTS, 0, len(arr))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)


def setup():
    pygame.init()
    pygame.display.set_caption("Blooming Particle Bouquet v2.0 | SPACE: pause, ESC: quit")
    pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
    glViewport(0, 0, W, H)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(42, W / H, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glEnable(GL_POINT_SMOOTH)
    glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)
    glClearColor(0.006, 0.005, 0.014, 1.0)


def main():
    setup()

    # (x, y, z, scale, phase, kind, (pitch_x, roll_y, yaw_z))
    specs = [
        # 3 balanced blush-pink lilies
        (-0.68, -1.04,  0.26, 0.82, 0.35, "lily",           ( 62.0,  20.0,  -8.0)),
        ( 0.68, -0.78,  0.80, 0.80, 1.75, "lily",           ( 56.0, -24.0,  10.0)),
        (-0.10, -0.42,  1.66, 0.78, 3.05, "lily",           ( 48.0,   6.0,   0.0)),

        # 6 proportional tulips (alternating violet & magenta)
        (-1.14, -0.10,  1.34, 0.60, 0.70, "violet",         ( 28.0,  24.0, -10.0)),
        (-1.22, -0.42,  0.96, 0.56, 2.00, "magenta",        ( 36.0,  28.0, -14.0)),
        (-0.56,  0.24,  1.46, 0.58, 1.30, "magenta",        ( 22.0,  12.0,  -4.0)),
        ( 0.22, -1.16,  0.18, 0.58, 3.40, "magenta",        ( 54.0, -10.0,   6.0)),
        ( 1.16, -0.02,  1.22, 0.56, 4.20, "violet",         ( 26.0, -26.0,  12.0)),
        ( 1.06, -0.82,  0.48, 0.56, 5.00, "violet",         ( 44.0, -24.0,  14.0)),

        # 6 smaller yellow/chartreuse buds tucked neatly between the flowers
        ( 0.86,  0.32,  1.36, 0.66, 0.15, "bud",            ( 16.0, -18.0,   8.0)),
        ( 0.24,  0.18,  1.22, 0.62, 1.05, "bud",            ( 18.0,  -6.0,   2.0)),
        (-0.22, -0.76,  0.88, 0.58, 2.20, "bud",            ( 30.0,   8.0,  -4.0)),
        ( 0.58, -0.22,  1.12, 0.60, 3.30, "bud",            ( 20.0, -12.0,   6.0)),
        (-0.78,  0.22,  1.20, 0.62, 4.00, "bud",            ( 16.0,  18.0,  -8.0)),
        ( 0.62, -1.04,  0.34, 0.56, 4.70, "bud",            ( 38.0, -16.0,   8.0)),

        # 4 tucked-in rose buds filling the center/mid gaps
        ( 0.04, -0.80,  0.86, 0.52, 0.55, "rose_bud_blush", ( 44.0,  -4.0,   2.0)),
        (-0.42, -0.38,  1.16, 0.54, 1.65, "rose_bud_mauve", ( 34.0,  14.0,  -6.0)),
        ( 0.38, -0.44,  1.04, 0.50, 2.85, "rose_bud_blush", ( 38.0, -14.0,   6.0)),
        (-0.04,  0.14,  1.44, 0.50, 4.10, "rose_bud_mauve", ( 26.0,   2.0,   0.0)),
    ]

    builders = {
        "lily": lambda scale, phase: make_reference_lily(scale=scale, phase=phase),
        "violet": lambda scale, phase: make_tulip_bud_cloud("violet", scale=scale, phase=phase),
        "magenta": lambda scale, phase: make_tulip_bud_cloud("magenta", scale=scale, phase=phase),
        "bud": lambda scale, phase: make_yellow_bud(scale=scale, phase=phase),
        "rose_bud_blush": lambda scale, phase: make_rose_bud("blush", scale=scale, phase=phase),
        "rose_bud_mauve": lambda scale, phase: make_rose_bud("mauve", scale=scale, phase=phase),
    }

    blooms = [builders[kind](scale, phase) for _, _, _, scale, phase, kind, _ in specs]
    foliage = make_stem_and_foliage((0.0, 0.0, -1.25), specs)
    cover = make_bouquet_cover()
    mote_pts, mote_cols, mote_phases = make_motes()
    wings_tmpl, body_tmpl = make_butterfly_template()

    trail = []
    clock = pygame.time.Clock()
    running = True
    paused = False
    elapsed = 0.0

    while running:
        dt = clock.tick(60) / 1000.0
        if not paused:
            elapsed += dt
            trail.append(butterfly_pos(elapsed))
            if len(trail) > 55:
                trail.pop(0)

        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_SPACE:
                    paused = not paused

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        gluLookAt(0.0, -9.8, 1.35, 0.0, 0.0, 0.10, 0.0, 0.0, 1.0)

        # Ambient floating motes
        glDisable(GL_DEPTH_TEST)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        twinkle = 0.45 + 0.55 * np.sin(elapsed * 2.1 + mote_phases)
        mote_rgba = np.column_stack([mote_cols, twinkle * 0.45]).astype(np.float32)
        glPointSize(2.6)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, mote_pts)
        glColorPointer(4, GL_FLOAT, 0, mote_rgba)
        glDrawArrays(GL_POINTS, 0, len(mote_pts))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

        # Bouquet assembly
        glPushMatrix()
        glRotatef(math.sin(elapsed * 0.55) * 12.0, 0.0, 0.0, 1.0)
        glTranslatef(0.0, 0.0, math.sin(elapsed * 1.2) * 0.03)

        glEnable(GL_DEPTH_TEST)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        draw_cloud(cover, 1.14, 0.98)
        draw_cloud(foliage, 1.0, 0.97)

        for bloom, (x, y, z, _, phase, kind, (px, ry, yz)) in zip(blooms, specs):
            glPushMatrix()
            glTranslatef(x, y, z)
            glRotatef(yz, 0.0, 0.0, 1.0)
            glRotatef(px + math.sin(elapsed * 1.3 + phase) * 2.5, 1.0, 0.0, 0.0)
            glRotatef(ry + math.cos(elapsed * 1.0 + phase * 0.8) * 2.5, 0.0, 1.0, 0.0)
            draw_cloud(bloom, 1.06 if kind == "bud" else 1.05, 0.99)
            glPopMatrix()

        glPopMatrix()

        glPushMatrix()
        glRotatef(-elapsed * 7.0, 0.0, 0.0, 1.0)
        draw_butterfly(elapsed, wings_tmpl, body_tmpl, trail)
        glPopMatrix()

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
