import ctypes
import math
import os
import sys
import numpy as np
import pygame
from pygame.locals import (
    DOUBLEBUF,
    OPENGL,
    QUIT,
    KEYDOWN,
    K_ESCAPE,
    K_SPACE,
    K_g,
    K_v,
    K_l,
    K_t,
)
from OpenGL.GL import *
from OpenGL.GLU import *

# Blooming Particle Bouquet v4.11
# - Audio-synced playback via pygame.mixer.music (falls back silently if file missing)
# - Press T while playing to print exact cue timestamps for your audio file
# - Alternating zigzag calligraphy lyrics across the bouquet (wrapped, full 64px font)

W, H = 1100, 760
RNG = np.random.default_rng(12)

AUDIO_FILE = "song.mp3"  # Place your .mp3/.wav/.ogg next to this script

# Replace these timestamps with values printed by pressing T during playback
LYRIC_CUES = [
    (0.00,  4.97, "How could this mean anything, anything else"),
    (4.97,  9.40, "When all I dream of is your eyes"),
    (9.40, 13.32, "All I long for is your touch"),
    (13.32, 20.25, "And, Darlin', something tells me it's enough, hmmm"),
    (20.25, 23.50, "You can say that I'm a fool"),
    (23.50, 26.71, "And I don't know very much"),
    (26.71, 33.10, "But I think they call this LOVE...."),
]
SONG_LOOP_LEN = max(end for _, end, _ in LYRIC_CUES)
SONG_BPM = 78.0




def init_audio():
    """Loads AUDIO_FILE from the script directory if present."""
    try:
        pygame.mixer.init()
    except pygame.error as exc:
        print(f"[Audio]: mixer init failed ({exc}), using clock fallback.")
        return False

    base_dir = os.path.dirname(os.path.abspath(__file__))
    audio_path = os.path.join(base_dir, AUDIO_FILE)
    if not os.path.exists(audio_path):
        print(f"[Audio]: '{AUDIO_FILE}' not found; using clock fallback.")
        return False

    try:
        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play(-1)
        print(f"[Audio]: playing '{AUDIO_FILE}'")
        return True
    except pygame.error as exc:
        print(f"[Audio]: failed to load '{AUDIO_FILE}' ({exc}); using clock fallback.")
        return False


def get_audio_time(audio_ready, fallback_elapsed, loop_offset, last_raw_pos):
    """Returns continuous playback time in seconds, handling mixer loops."""
    if not audio_ready:
        return fallback_elapsed, loop_offset, last_raw_pos

    raw_ms = pygame.mixer.music.get_pos()
    if raw_ms < 0:
        return fallback_elapsed, loop_offset, last_raw_pos

    raw_sec = raw_ms / 1000.0
    if last_raw_pos is not None and raw_sec + 0.25 < last_raw_pos:
        loop_offset += SONG_LOOP_LEN
    return loop_offset + raw_sec, loop_offset, raw_sec


def load_lyric_font(size=64):
    """Loads Runethia calligraphy font if present, with a flowing script fallback."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in (
        "Runethia.ttf",
        "Runethia.otf",
        "runethia.ttf",
        "runethia.otf",
        os.path.join("fonts", "Runethia.ttf"),
        os.path.join("fonts", "Runethia.otf"),
    ):
        path = os.path.join(base_dir, candidate)
        if os.path.exists(path):
            return pygame.font.Font(path, size)

    for name in (
        "runethia",
        "snell roundhand",
        "brush script mt",
        "lucidacalligraphy",
        "monotype corsiva",
        "georgia",
    ):
        matched = pygame.font.match_font(name, italic=True)
        if matched:
            f = pygame.font.Font(matched, size)
            f.set_italic(True)
            return f

    f = pygame.font.Font(None, size + 6)
    f.set_italic(True)
    return f


def normalize_rows(v):
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    return v / n


def compute_smooth_normals(verts, tris):
    normals = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    return normalize_rows(normals).astype(np.float32)


def grid_to_mesh(pos, cols, uvs=None):
    nu, nv, _ = pos.shape
    verts = pos.reshape(-1, 3).astype(np.float32)
    col_arr = np.broadcast_to(cols, pos.shape).reshape(-1, 3).astype(np.float32)
    if uvs is not None:
        uv_arr = np.broadcast_to(uvs, (nu, nv, 2)).reshape(-1, 2).astype(np.float32)
    else:
        uv_arr = np.zeros((len(verts), 2), dtype=np.float32)

    tris = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            c = (i + 1) * nv + (j + 1)
            d = i * nv + (j + 1)
            tris.append((a, b, c))
            tris.append((a, c, d))
    tris_arr = np.asarray(tris, dtype=np.uint32)
    norms = compute_smooth_normals(verts, tris_arr)
    return verts, norms, col_arr, uv_arr, tris_arr


def merge_meshes(parts):
    v_list, n_list, c_list, u_list, t_list = [], [], [], [], []
    offset = 0
    for verts, norms, cols, uvs, tris in parts:
        n_verts = len(verts)
        if len(cols) != n_verts:
            cols = np.resize(cols, (n_verts, 3)).astype(np.float32)
        if len(uvs) != n_verts:
            uvs = np.zeros((n_verts, 2), dtype=np.float32)
        v_list.append(verts)
        n_list.append(norms)
        c_list.append(cols)
        u_list.append(uvs)
        t_list.append(tris + offset)
        offset += n_verts
    return (
        np.vstack(v_list).astype(np.float32),
        np.vstack(n_list).astype(np.float32),
        np.vstack(c_list).astype(np.float32),
        np.vstack(u_list).astype(np.float32),
        np.vstack(t_list).astype(np.uint32),
    )


def apply_granulate(verts, cols, amount=0.14, seed=2026):
    if amount <= 0.0:
        return np.clip(cols, 0.0, 1.0).astype(np.float32)
    rng = np.random.default_rng(seed)
    n = len(cols)

    freq = rng.uniform(5.0, 9.5, size=(3,)).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(3,)).astype(np.float32)
    spatial = (
        np.sin(verts[:, 0] * freq[0] + phase[0])
        * np.cos(verts[:, 1] * freq[1] + phase[1])
        * np.sin(verts[:, 2] * freq[2] + phase[2])
    ).astype(np.float32)
    patch_mod = 1.0 + (amount * 0.58) * spatial[:, None]

    fine_lum = rng.normal(1.0, amount * 0.85, size=(n, 1)).astype(np.float32)
    rgb_jitter = rng.normal(1.0, amount * 0.38, size=(n, 3)).astype(np.float32)

    fleck_mask = (rng.random((n, 1)) < 0.09).astype(np.float32)
    fleck_vals = rng.uniform(0.62, 1.28, size=(n, 1)).astype(np.float32)
    fleck_mod = (1.0 - fleck_mask) + fleck_mask * fleck_vals

    grained = cols * patch_mod * fine_lum * rgb_jitter * fleck_mod
    return np.clip(grained, 0.0, 1.0).astype(np.float32)


def upload_vbo_mesh(mesh, alpha=1.0, grain=0.14, grain_seed=2026):
    verts, norms, cols, uvs, tris = mesh
    n = len(verts)
    grained_cols = apply_granulate(verts, cols, amount=grain, seed=grain_seed)

    interleaved = np.empty((n, 12), dtype=np.float32)
    interleaved[:, 0:3] = verts
    interleaved[:, 3:6] = norms
    interleaved[:, 6:9] = grained_cols
    interleaved[:, 9] = alpha
    interleaved[:, 10:12] = uvs

    vbo, ebo = glGenBuffers(2)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, GL_STATIC_DRAW)
    glBindBuffer(GL_ARRAY_BUFFER, 0)

    indices = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint32)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    return int(vbo), int(ebo), int(len(indices))


def draw_vbo_mesh(vbo_mesh, tex_id=0, shininess=28.0, spec=(0.25, 0.22, 0.24)):
    vbo, ebo, count = vbo_mesh
    stride = 12 * 4

    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (*spec, 1.0))
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, shininess)

    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_NORMAL_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)
    glVertexPointer(3, GL_FLOAT, stride, ctypes.c_void_p(0))
    glNormalPointer(GL_FLOAT, stride, ctypes.c_void_p(3 * 4))
    glColorPointer(4, GL_FLOAT, stride, ctypes.c_void_p(6 * 4))

    if tex_id:
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glEnableClientState(GL_TEXTURE_COORD_ARRAY)
        glTexCoordPointer(2, GL_FLOAT, stride, ctypes.c_void_p(10 * 4))

    glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, ctypes.c_void_p(0))

    if tex_id:
        glDisableClientState(GL_TEXTURE_COORD_ARRAY)
        glBindTexture(GL_TEXTURE_2D, 0)
        glDisable(GL_TEXTURE_2D)

    glDisableClientState(GL_COLOR_ARRAY)
    glDisableClientState(GL_NORMAL_ARRAY)
    glDisableClientState(GL_VERTEX_ARRAY)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)


def make_lily_mesh(scale=1.0, phase=0.0):
    parts = []
    nu, nv = 22, 15
    u = np.linspace(0.0, 1.0, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]

    for p in range(6):
        theta0 = (2.0 * math.pi * p / 6.0) + phase
        width = (np.sin(math.pi * (u ** 0.72)) ** 0.56) * (1.0 - 0.22 * (u ** 2.2))
        radial = (0.04 + 0.85 * u) * scale
        ang = theta0 + (v * 0.34 * width * scale) / np.maximum(radial, 0.08)
        z = (
            0.48 * (u ** 0.85)
            - 0.22 * (u ** 2.6)
            + 0.035 * np.cos(v * math.pi) * np.sin(u * math.pi)
        ) * scale

        pos = np.stack(
            [radial * np.cos(ang), radial * np.sin(ang), np.broadcast_to(z, (nu, nv))],
            axis=-1,
        )

        stripe = np.exp(-((v / 0.24) ** 2)) * np.clip((u - 0.14) / 0.66, 0.0, 1.0)
        base_c = np.array([0.78, 0.69, 0.72], dtype=np.float32)
        stripe_c = np.array([0.74, 0.18, 0.42], dtype=np.float32)
        cols = (1.0 - stripe[..., None] * 0.78) * base_c + (stripe[..., None] * 0.78) * stripe_c
        rim = (np.abs(v) > 0.78) & (u > 0.35)
        cols[rim] = cols[rim] * 0.80 + np.array([0.12, 0.03, 0.08], dtype=np.float32)
        parts.append(grid_to_mesh(pos, cols))

    for s_idx in range(6):
        ang = (2.0 * math.pi * s_idx / 6.0) + phase + 0.26
        center = np.array(
            [0.18 * scale * math.cos(ang), 0.18 * scale * math.sin(ang), 0.26 * scale],
            dtype=np.float32,
        )
        t_u = np.linspace(0.0, math.pi, 6)[:, None]
        t_v = np.linspace(0.0, 2.0 * math.pi, 8)[None, :]
        r = 0.028 * scale
        sphere = np.stack(
            [
                center[0] + r * np.sin(t_u) * np.cos(t_v),
                center[1] + r * np.sin(t_u) * np.sin(t_v),
                center[2] + r * np.cos(t_u) * np.ones_like(t_v),
            ],
            axis=-1,
        )
        sc = np.broadcast_to(np.array([0.70, 0.34, 0.18], dtype=np.float32), sphere.shape)
        parts.append(grid_to_mesh(sphere, sc))

    return merge_meshes(parts)


def make_tulip_mesh(variant="violet", scale=1.0, phase=0.0):
    parts = []
    nu, nv = 18, 13
    u = np.linspace(0.0, 1.0, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]

    if variant == "magenta":
        pal = np.array([0.84, 0.20, 0.50], dtype=np.float32)
        tip_c = np.array([0.99, 0.68, 0.81], dtype=np.float32)
    else:
        pal = np.array([0.50, 0.30, 0.80], dtype=np.float32)
        tip_c = np.array([0.86, 0.74, 1.00], dtype=np.float32)

    for count, offset, r_scale, h in [(3, 0.0, 1.00, 0.66), (3, math.pi / 3.0, 0.84, 0.60)]:
        for p in range(count):
            theta0 = (2.0 * math.pi * p / count) + phase + offset
            profile = np.sin(math.pi * (0.14 + 0.76 * u)) ** 0.76
            radial = (0.03 + 0.33 * profile) * r_scale * scale
            ang = theta0 + (v * 0.23 * profile * scale) / np.maximum(radial, 0.06)
            z = (h * (u ** 1.06) - 0.04 * (v ** 2) * u) * scale
            pos = np.stack(
                [radial * np.cos(ang), radial * np.sin(ang), np.broadcast_to(z, (nu, nv))],
                axis=-1,
            )

            tip_mix = np.clip((u - 0.68) / 0.32, 0.0, 1.0)
            edge_mix = 0.82 + 0.18 * (1.0 - v ** 2)
            cols = (pal * (1.0 - tip_mix[..., None]) + tip_c * tip_mix[..., None]) * edge_mix[..., None]
            parts.append(grid_to_mesh(pos, np.clip(cols, 0.0, 1.0)))

    return merge_meshes(parts)


def make_yellow_bud_mesh(scale=1.0, phase=0.0):
    nu, nv = 16, 25
    u = np.linspace(0.0, 1.0, nu)[:, None]
    a = np.linspace(0.0, 2.0 * math.pi, nv)[None, :] + phase
    r = (0.015 + 0.14 * (np.sin(math.pi * (u ** 0.88)) ** 0.85)) * scale
    z = (1.02 * u) * scale
    pos = np.stack([r * np.cos(a), r * np.sin(a), np.broadcast_to(z, (nu, nv))], axis=-1)

    seam = 0.84 + 0.16 * np.cos((a - phase) * 3.0)
    base_c = np.array([0.52, 0.72, 0.22], dtype=np.float32)
    tip_c = np.array([0.98, 0.89, 0.38], dtype=np.float32)
    cols = (base_c * (1.0 - u[..., None]) + tip_c * u[..., None]) * seam[..., None]
    return grid_to_mesh(pos, np.clip(cols, 0.0, 1.0))


def make_rose_bud_mesh(variant="blush", scale=1.0, phase=0.0):
    parts = []
    nu, nv = 14, 11
    u = np.linspace(0.0, 1.0, nu)[:, None]
    v = np.linspace(-1.0, 1.0, nv)[None, :]

    if variant == "mauve":
        pal = np.array([0.80, 0.38, 0.58], dtype=np.float32)
        tip_c = np.array([0.98, 0.79, 0.86], dtype=np.float32)
    else:
        pal = np.array([0.96, 0.58, 0.70], dtype=np.float32)
        tip_c = np.array([1.00, 0.88, 0.92], dtype=np.float32)

    rings = [(3, 0.08, 0.44, 0.05), (4, 0.16, 0.40, 0.10), (5, 0.23, 0.35, 0.15)]
    for r_idx, (count, r_base, h, lip_roll) in enumerate(rings):
        ring_phase = phase + r_idx * 0.75
        for p in range(count):
            theta0 = (2.0 * math.pi * p / count) + ring_phase
            profile = np.sin(math.pi * (0.12 + 0.78 * u)) ** 0.72
            radial = (0.02 + r_base * profile - lip_roll * (u ** 2.6) * (v ** 2)) * scale
            ang = theta0 + (v * 0.22 * profile * scale) / np.maximum(radial, 0.04)
            z = (h * (u ** 1.05) - 0.04 * (v ** 2) * u) * scale
            pos = np.stack(
                [radial * np.cos(ang), radial * np.sin(ang), np.broadcast_to(z, (nu, nv))],
                axis=-1,
            )
            mix = np.clip((u - 0.65) / 0.35, 0.0, 1.0)
            cols = pal * (1.0 - mix[..., None]) + tip_c * mix[..., None]
            parts.append(grid_to_mesh(pos, cols))

    return merge_meshes(parts)


def make_stems_and_foliage(waist, specs):
    parts = []
    p0 = np.array(waist, dtype=np.float32)
    t = np.linspace(0.0, 1.0, 16)[:, None]
    ang = np.linspace(0.0, 2.0 * math.pi, 7)[None, :]

    for x, y, z, _, _, kind, _ in specs:
        p2 = np.array([x, y, z + (0.14 if kind == "bud" else 0.02)], dtype=np.float32)
        p1 = np.array([x * 0.28, y * 0.28, (p0[2] + p2[2]) * 0.50], dtype=np.float32)
        curve = ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * p1 + (t ** 2) * p2
        r = 0.024
        pos = np.stack(
            [
                curve[..., 0:1] + r * np.cos(ang),
                curve[..., 1:2] + r * np.sin(ang),
                np.broadcast_to(curve[..., 2:3], curve.shape[:-1] + (ang.shape[1],)),
            ],
            axis=-1,
        )
        cols = np.broadcast_to(np.array([0.13, 0.33, 0.14], dtype=np.float32), pos.shape)
        parts.append(grid_to_mesh(pos, cols))

    nu_l, nv_l = 10, 5
    ul = np.linspace(0.0, 1.0, nu_l)[:, None]
    vl = np.linspace(-1.0, 1.0, nv_l)[None, :]
    for i in range(22):
        phi = 2.0 * math.pi * i / 22.0 + 0.18
        origin = np.array(
            [0.44 * math.cos(phi), 0.30 * math.sin(phi) + 0.18, -0.96],
            dtype=np.float32,
        )
        length = 1.18 + 0.38 * ((i * 3) % 3) / 2.0
        d = np.array([math.cos(phi) * 0.54, math.sin(phi) * 0.34 + 0.16, 0.84], dtype=np.float32)
        d /= np.linalg.norm(d)
        side = np.array([-d[1], d[0], 0.08], dtype=np.float32)
        side /= np.linalg.norm(side)
        width = np.sin(math.pi * ul) * 0.22
        pos = (
            origin[None, None, :]
            + (ul * length)[..., None] * d[None, None, :]
            + (vl * width)[..., None] * side[None, None, :]
        )
        pos[..., 2] += 0.12 * np.sin(math.pi * ul)
        cols = np.broadcast_to(np.array([0.10, 0.30, 0.14], dtype=np.float32), pos.shape)
        parts.append(grid_to_mesh(pos, cols))

    return merge_meshes(parts)


def create_lace_texture(size=256):
    y = np.linspace(0.0, 1.0, size)[:, None]
    x = np.linspace(0.0, 1.0, size)[None, :]
    w1 = np.abs(np.sin(x * math.pi * 16.0 + 0.55 * np.cos(y * math.pi * 12.0)))
    w2 = np.abs(np.sin(y * math.pi * 18.0 - 0.50 * np.sin(x * math.pi * 14.0)))
    w3 = np.abs(np.cos((x + y) * math.pi * 10.0))
    web = np.minimum(w1, np.minimum(w2, w3))
    alpha = np.clip((0.36 - web) / 0.14, 0.0, 1.0)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = (alpha * 255).astype(np.uint8)

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, size, size, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def create_bokeh_texture(size=64):
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    r2 = x * x + y * y
    alpha = np.clip(np.exp(-r2 * 3.2) * (1.0 - r2), 0.0, 1.0)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = (alpha * 255).astype(np.uint8)

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def create_morpho_wing_texture(size=512):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in ("morpho.jpg", "morpho.png", "image_80fe13.jpg"):
        path = os.path.join(base_dir, candidate)
        if os.path.exists(path):
            surf = pygame.image.load(path)
            surf = pygame.transform.smoothscale(surf, (size, size))
            rgba = pygame.image.tostring(surf, "RGBA", True)
            tex_id = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tex_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, size, size, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
            glBindTexture(GL_TEXTURE_2D, 0)
            return tex_id

    v, u = np.mgrid[0.0:1.0:complex(size), 0.0:1.0:complex(size)]
    rng = np.random.default_rng(909)

    scales_fine = rng.normal(1.0, 0.14, size=(size, size))
    scales_coarse = rng.normal(1.0, 0.08, size=(size // 4, size // 4))
    scales_coarse = np.repeat(np.repeat(scales_coarse, 4, axis=0), 4, axis=1)
    scale_mod = scales_fine * scales_coarse

    core_glow = np.exp(-(((u - 0.56) * 2.1) ** 2 + ((v - 0.58) * 1.4) ** 2))
    r = 0.015 + 0.08 * (u ** 1.4) * v + 0.12 * core_glow
    g = 0.14 + 0.58 * (u ** 0.78) * (0.35 + 0.65 * v) + 0.24 * core_glow
    b = 0.34 + 0.62 * (u ** 0.58) + 0.12 * core_glow

    scallop = (
        0.055 * np.sin(v * math.pi * 6.0 + 0.3)
        + 0.028 * np.cos(v * math.pi * 13.0)
        + 0.015 * np.sin(u * math.pi * 5.0)
    )
    border = np.clip((u - (0.76 + scallop)) / 0.16, 0.0, 1.0) ** 1.35
    hinge_dark = np.exp(-((u / 0.14) ** 2)) * 0.72
    dark_mask = np.clip(border + hinge_dark, 0.0, 1.0)

    r = r * (1.0 - dark_mask) + 0.025 * dark_mask
    g = g * (1.0 - dark_mask) + 0.022 * dark_mask
    b = b * (1.0 - dark_mask) + 0.038 * dark_mask

    vein = np.zeros_like(u)
    for va in (0.14, 0.29, 0.45, 0.62, 0.78, 0.91):
        curve_v = va + 0.035 * np.sin(u * math.pi) * (va - 0.5)
        dist = np.abs(v - curve_v)
        vein = np.maximum(vein, np.exp(-(dist ** 2) * 3200.0) * np.clip(u * 1.15, 0.0, 1.0))
    cross = np.exp(-(((u - 0.42) ** 2) * 1800.0)) * np.clip(v * (1.0 - v) * 4.0, 0.0, 1.0)
    vein = np.maximum(vein, cross * 0.42)

    r *= (1.0 - 0.55 * vein)
    g *= (1.0 - 0.42 * vein)
    b *= (1.0 - 0.28 * vein)

    white_dots = np.zeros_like(u)
    for dv, du, rad in [
        (0.93, 0.89, 0.016), (0.85, 0.92, 0.018), (0.76, 0.94, 0.015),
        (0.65, 0.94, 0.017), (0.53, 0.93, 0.014), (0.41, 0.92, 0.016),
        (0.28, 0.90, 0.013), (0.17, 0.88, 0.012),
    ]:
        d2 = ((v - dv) / rad) ** 2 + ((u - du) / (rad * 0.9)) ** 2
        white_dots = np.maximum(white_dots, np.exp(-d2 * 2.8) * rng.uniform(0.75, 1.0))

    amber_dots = np.zeros_like(u)
    for dv, du, rad in [(0.34, 0.87, 0.022), (0.24, 0.86, 0.024), (0.14, 0.84, 0.020)]:
        d2 = ((v - dv) / rad) ** 2 + ((u - du) / (rad * 0.95)) ** 2
        amber_dots = np.maximum(amber_dots, np.exp(-d2 * 2.5))

    r = np.clip(r * scale_mod + 0.82 * white_dots + 0.78 * amber_dots, 0.0, 1.0)
    g = np.clip(g * scale_mod + 0.85 * white_dots + 0.20 * amber_dots, 0.0, 1.0)
    b = np.clip(b * scale_mod + 0.90 * white_dots + 0.06 * amber_dots, 0.0, 1.0)

    span_curve = 0.93 + 0.045 * np.sin(v * math.pi * 6.0) - 0.14 * ((1.0 - v) ** 2.4)
    alpha_u = 1.0 - np.clip((u - span_curve) / 0.055, 0.0, 1.0)
    alpha_v = np.clip((v - 0.05) / 0.10, 0.0, 1.0) * (1.0 - np.clip((v - 0.96) / 0.04, 0.0, 1.0))
    alpha = np.clip(alpha_u * alpha_v, 0.0, 1.0)

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = (r * 255).astype(np.uint8)
    rgba[..., 1] = (g * 255).astype(np.uint8)
    rgba[..., 2] = (b * 255).astype(np.uint8)
    rgba[..., 3] = (alpha * 255).astype(np.uint8)

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, size, size, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def create_grain_texture(size=256):
    rng = np.random.default_rng(777)
    fine = rng.normal(0.0, 1.0, size=(size, size))
    mid = rng.normal(0.0, 1.0, size=(size // 2, size // 2))
    mid = np.repeat(np.repeat(mid, 2, axis=0), 2, axis=1)
    grain = 128.0 + 36.0 * (0.65 * fine + 0.45 * mid)
    vals = np.clip(grain, 0, 255).astype(np.uint8)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = vals[..., None]
    rgba[..., 3] = 255

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def create_vignette_texture(size=256):
    y, x = np.mgrid[-1.0:1.0:complex(size), -1.0:1.0:complex(size)]
    aspect_x = x * (W / H)
    r = np.sqrt(0.62 * (aspect_x ** 2) + 0.85 * (y ** 2))
    vig = np.clip((r - 0.58) / 0.78, 0.0, 1.0) ** 1.75
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = 6
    rgba[..., 1] = 4
    rgba[..., 2] = 14
    rgba[..., 3] = (vig * 215).astype(np.uint8)

    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
    glBindTexture(GL_TEXTURE_2D, 0)
    return tex_id


def get_active_cue_and_text(song_t):
    wrapped_t = song_t % SONG_LOOP_LEN
    for idx, (start, end, line) in enumerate(LYRIC_CUES):
        if start <= wrapped_t < end:
            dur = max(0.2, end - start)
            type_window = dur * 0.82
            progress = min(1.0, max(0.0, (wrapped_t - start) / type_window))
            chars_shown = max(1, int(progress * len(line)))
            return idx, line, line[:chars_shown]
    last_idx = len(LYRIC_CUES) - 1
    _, _, last_line = LYRIC_CUES[last_idx]
    return last_idx, last_line, last_line


def build_zigzag_chunks(full_line, typed_line):
    words = full_line.split()
    if not words:
        return []

    chunks_full = []
    i = 0
    while i < len(words):
        rem = len(words) - i
        if rem == 3 and len(chunks_full) == 0:
            chunks_full.append(" ".join(words[i : i + 2]))
            i += 2
        elif rem <= 2:
            chunks_full.append(" ".join(words[i:]))
            break
        else:
            chunks_full.append(" ".join(words[i : i + 2]))
            i += 2

    if len(chunks_full) == 1 and len(words) >= 2:
        mid = len(words) // 2
        chunks_full = [" ".join(words[:mid]), " ".join(words[mid:])]

    n_typed = len(typed_line)
    cursor = 0
    result = []
    for idx, chunk in enumerate(chunks_full):
        if n_typed <= cursor:
            shown = ""
            frac = 0.0
        else:
            take = min(len(chunk), n_typed - cursor)
            shown = chunk[:take]
            frac = take / float(max(1, len(chunk)))
        side = "left" if (idx % 2 == 0) else "right"
        result.append((side, shown, frac))
        cursor += len(chunk) + 1
    return result


def wrap_chunk_lines(font, text, max_w):
    if not text:
        return []
    words = text.split()
    rows = []
    cur = []
    for w in words:
        trial = " ".join(cur + [w])
        if font.size(trial)[0] <= max_w or not cur:
            cur.append(w)
        else:
            rows.append(" ".join(cur))
            cur = [w]
    if cur:
        rows.append(" ".join(cur))
    return rows


def draw_beside_bouquet_lyrics(font, song_t, beat_pulse, show_lyrics):
    if not show_lyrics or font is None:
        return

    active_idx, line, typed_line = get_active_cue_and_text(song_t)
    chunks = build_zigzag_chunks(line, typed_line)

    line_colors = [
        (255, 210, 236),
        (222, 208, 255),
        (255, 238, 220),
        (190, 232, 255),
        (255, 192, 230),
        (255, 228, 242),
    ]
    color = line_colors[active_idx % len(line_colors)]
    glow_color = (
        min(255, int(color[0] * 0.72)),
        min(255, int(color[1] * 0.48)),
        min(255, int(color[2] * 0.85)),
    )

    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_TEXTURE_2D)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0.0, W, 0.0, H)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()

    left_anchor_x = 345.0
    right_anchor_x = W - 345.0
    max_panel_w = 315.0
    top_y = H * 0.84 + beat_pulse * 3.0
    row_step = font.get_linesize() * 0.86
    beat_scale = 1.0 + 0.018 * beat_pulse
    base_alpha = 0.95 + 0.05 * beat_pulse

    def upload_text_tex(text, col):
        surf = font.render(text, True, col)
        rgba = pygame.image.tostring(surf, "RGBA", True)
        sw, sh = surf.get_size()
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, sw, sh, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex_id, sw, sh

    y_cursor = top_y
    for side, text, frac in chunks:
        if not text:
            continue
        rows = wrap_chunk_lines(font, text, max_panel_w)
        fade_in = min(1.0, 0.35 + 0.65 * (frac ** 0.6))
        alpha = base_alpha * fade_in

        for row in rows:
            if y_cursor - font.get_linesize() * beat_scale < 65.0:
                break
            tex_fg, sw, sh = upload_text_tex(row, color)
            tex_gl, _, _ = upload_text_tex(row, glow_color)
            w = sw * beat_scale
            h = sh * beat_scale

            if side == "left":
                x0 = max(18.0, left_anchor_x - w)
                x1 = x0 + w
            else:
                x0 = right_anchor_x
                x1 = min(W - 18.0, x0 + w)
                w = x1 - x0
            y1 = y_cursor
            y0 = y1 - h

            glDisable(GL_TEXTURE_2D)
            glColor4f(0.025, 0.012, 0.048, 0.34 * fade_in)
            pad_x, pad_y = 12.0, 4.0
            glBegin(GL_QUADS)
            glVertex2f(x0 - pad_x, y0 - pad_y)
            glVertex2f(x1 + pad_x, y0 - pad_y)
            glVertex2f(x1 + pad_x, y1 + pad_y)
            glVertex2f(x0 - pad_x, y1 + pad_y)
            glEnd()
            glEnable(GL_TEXTURE_2D)

            glBlendFunc(GL_SRC_ALPHA, GL_ONE)
            glBindTexture(GL_TEXTURE_2D, tex_gl)
            glColor4f(1.0, 1.0, 1.0, 0.32 * alpha)
            for ox, oy in ((-3.0, 0.0), (3.0, 0.0), (0.0, -3.0), (0.0, 3.0)):
                glBegin(GL_QUADS)
                glTexCoord2f(0.0, 0.0); glVertex2f(x0 + ox, y0 + oy)
                glTexCoord2f(1.0, 0.0); glVertex2f(x1 + ox, y0 + oy)
                glTexCoord2f(1.0, 1.0); glVertex2f(x1 + ox, y1 + oy)
                glTexCoord2f(0.0, 1.0); glVertex2f(x0 + ox, y1 + oy)
                glEnd()

            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glBindTexture(GL_TEXTURE_2D, tex_fg)
            glColor4f(1.0, 1.0, 1.0, alpha)
            glBegin(GL_QUADS)
            glTexCoord2f(0.0, 0.0); glVertex2f(x0, y0)
            glTexCoord2f(1.0, 0.0); glVertex2f(x1, y0)
            glTexCoord2f(1.0, 1.0); glVertex2f(x1, y1)
            glTexCoord2f(0.0, 1.0); glVertex2f(x0, y1)
            glEnd()

            glBindTexture(GL_TEXTURE_2D, 0)
            glDeleteTextures([tex_fg, tex_gl])
            y_cursor -= row_step

    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_rhythm_bars(song_t, beat_pulse, show_lyrics):
    if not show_lyrics:
        return
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glDisable(GL_TEXTURE_2D)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)

    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0.0, W, 0.0, H)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()

    n_bars = 28
    span_w = 420.0
    start_x = (W - span_w) * 0.5
    base_y = 22.0
    bar_w = (span_w / n_bars) * 0.55

    glBegin(GL_QUADS)
    for i in range(n_bars):
        norm = (i / (n_bars - 1)) * 2.0 - 1.0
        env = max(0.15, 1.0 - 0.65 * (norm * norm))
        wave = 0.5 + 0.5 * math.sin(song_t * 4.2 + i * 0.48)
        h_bar = (6.0 + 26.0 * wave * env) * (0.65 + 0.55 * beat_pulse)
        x0 = start_x + i * (span_w / n_bars)
        glColor4f(0.95, 0.52, 0.78, 0.22 + 0.24 * wave)
        glVertex2f(x0, base_y)
        glVertex2f(x0 + bar_w, base_y)
        glColor4f(0.45, 0.78, 1.0, 0.06)
        glVertex2f(x0 + bar_w, base_y + h_bar)
        glVertex2f(x0, base_y + h_bar)
    glEnd()

    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def draw_screen_post(grain_tex, vignette_tex, song_t, grain_strength, show_vignette, beat_pulse):
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_TEXTURE_2D)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0.0, W, 0.0, H)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()

    if show_vignette and vignette_tex:
        glBindTexture(GL_TEXTURE_2D, vignette_tex)
        glColor4f(1.0, 1.0, 1.0, 0.84 + 0.08 * (1.0 - beat_pulse))
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(0.0, 0.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(W, 0.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(W, H)
        glTexCoord2f(0.0, 1.0); glVertex2f(0.0, H)
        glEnd()

    if grain_strength > 0.0 and grain_tex:
        u_off = (song_t * 0.47) % 1.0
        v_off = (song_t * 0.67) % 1.0
        tiles_x = W / 190.0
        tiles_y = H / 190.0
        glBindTexture(GL_TEXTURE_2D, grain_tex)
        glColor4f(0.90, 0.88, 0.96, grain_strength)
        glBegin(GL_QUADS)
        glTexCoord2f(u_off, v_off); glVertex2f(0.0, 0.0)
        glTexCoord2f(u_off + tiles_x, v_off); glVertex2f(W, 0.0)
        glTexCoord2f(u_off + tiles_x, v_off + tiles_y); glVertex2f(W, H)
        glTexCoord2f(u_off, v_off + tiles_y); glVertex2f(0.0, H)
        glEnd()

    glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glBindTexture(GL_TEXTURE_2D, 0)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


def make_cover_meshes():
    nu, nv = 24, 48
    u_l = np.linspace(0.0, 1.0, nu)[:, None]
    a_l = np.linspace(-math.pi, math.pi, nv)[None, :]
    back_t = 0.5 * (1.0 + np.cos(a_l))
    ruffle_l = 0.08 * np.sin(a_l * 5.0 + 0.4) * (u_l ** 1.1)
    r_l = 0.45 + (0.98 + 0.42 * back_t) * (u_l ** 0.92) + ruffle_l
    pos_l = np.stack(
        [
            np.broadcast_to(r_l * np.sin(a_l) * 0.92, (nu, nv)),
            np.broadcast_to(0.14 + 0.34 * np.cos(a_l) + 0.36 * back_t * u_l, (nu, nv)),
            np.broadcast_to(-1.10 + (1.38 + 1.48 * back_t) * (u_l ** 0.95), (nu, nv)),
        ],
        axis=-1,
    )
    col_l = (
        np.array([0.16, 0.09, 0.21], dtype=np.float32) * (1.0 - u_l[..., None])
        + np.array([0.36, 0.22, 0.44], dtype=np.float32) * u_l[..., None]
    )
    liner_mesh = grid_to_mesh(pos_l, np.broadcast_to(col_l, pos_l.shape))

    lace_parts = []
    t = np.linspace(0.0, 1.0, 20)[:, None]
    a = np.linspace(-math.pi, math.pi, 48)[None, :]
    r_c = 0.30 + 0.95 * t
    pos_c = np.stack(
        [
            np.broadcast_to(r_c * np.sin(a) * 0.86, (20, 48)),
            np.broadcast_to(r_c * np.cos(a) * 0.62, (20, 48)),
            np.broadcast_to(-0.95 - 2.15 * t, (20, 48)),
        ],
        axis=-1,
    )
    uv_c = np.stack(
        [
            np.broadcast_to(a / math.pi * 2.5, (20, 48)),
            np.broadcast_to(t * 4.5, (20, 48)),
        ],
        axis=-1,
    )
    col_c = (
        np.array([0.28, 0.14, 0.36], dtype=np.float32) * (1.0 - t[..., None])
        + np.array([0.62, 0.41, 0.72], dtype=np.float32) * t[..., None]
    )
    lace_parts.append(grid_to_mesh(pos_c, np.broadcast_to(col_c, pos_c.shape), uv_c))

    u_w = np.linspace(0.0, 1.0, 24)[:, None]
    th = np.linspace(-math.pi, math.pi, 64)[None, :]
    back_f = 0.5 * (1.0 + np.cos(th))
    wave = 0.11 * np.sin(th * 3.0 + 0.5) * (u_w ** 1.1) + 0.06 * np.cos(th * 5.0) * (u_w ** 1.4)
    cup_in = -0.22 * (u_w ** 2.4) * (0.35 + 0.65 * back_f)
    rad = 0.46 + (1.18 + 0.46 * back_f) * (u_w ** 0.84) + wave + cup_in
    pos_w = np.stack(
        [
            np.broadcast_to(rad * np.sin(th) * 0.95, (24, 64)),
            np.broadcast_to(0.18 + 0.34 * np.cos(th) + 0.44 * back_f * (u_w ** 0.9), (24, 64)),
            np.broadcast_to(
                -1.04 + (1.36 + 1.72 * back_f) * (u_w ** 0.92) + 0.07 * np.sin(th * 4.0) * u_w,
                (24, 64),
            ),
        ],
        axis=-1,
    )
    uv_w = np.stack(
        [
            np.broadcast_to(th / math.pi * 3.0, (24, 64)),
            np.broadcast_to(u_w * 5.5, (24, 64)),
        ],
        axis=-1,
    )
    col_w = (
        np.array([0.32, 0.16, 0.41], dtype=np.float32) * (1.0 - u_w[..., None])
        + np.array([0.70, 0.48, 0.79], dtype=np.float32) * u_w[..., None]
    )
    lace_parts.append(grid_to_mesh(pos_w, np.broadcast_to(col_w, pos_w.shape), uv_w))
    lace_mesh = merge_meshes(lace_parts)

    rib_parts = []
    ur = np.linspace(0.0, 1.0, 6)[:, None]
    ar = np.linspace(0.0, 2.0 * math.pi, 48)[None, :]
    pos_r = np.stack(
        [
            np.broadcast_to(0.50 * np.cos(ar), (6, 48)),
            np.broadcast_to(0.36 * np.sin(ar), (6, 48)),
            np.broadcast_to(-1.14 + 0.20 * ur, (6, 48)),
        ],
        axis=-1,
    )
    col_r = np.broadcast_to(np.array([0.88, 0.68, 0.70], dtype=np.float32), pos_r.shape)
    rib_parts.append(grid_to_mesh(pos_r, col_r))

    s_b = np.linspace(0.0, 1.0, 20)[:, None]
    w_b = np.linspace(0.0, 1.0, 8)[None, :]
    for side in (-1.0, 1.0):
        pinch = 0.35 + 0.65 * np.sin(math.pi * s_b)
        pos_b = np.stack(
            [
                np.broadcast_to(side * (0.05 + 0.50 * s_b), (20, 8)),
                np.broadcast_to(-0.39 - 0.14 * np.sin(math.pi * s_b) * (0.4 + 0.6 * w_b), (20, 8)),
                np.broadcast_to(-1.04 + (w_b - 0.5) * 0.37 * pinch + 0.04 * np.sin(math.pi * s_b), (20, 8)),
            ],
            axis=-1,
        )
        col_b = np.broadcast_to(np.array([0.94, 0.76, 0.76], dtype=np.float32), pos_b.shape)
        rib_parts.append(grid_to_mesh(pos_b, col_b))

    ut = np.linspace(0.0, 1.0, 16)[:, None]
    wt = np.linspace(0.0, 1.0, 6)[None, :]
    for side in (-1.0, 1.0):
        rw = (0.14 + 0.05 * ut) * (wt - 0.5)
        twist = np.cos(ut * 2.2)
        pos_t = np.stack(
            [
                np.broadcast_to(side * (0.07 + 0.34 * ut + 0.05 * np.sin(ut * 5.0)) + rw * twist, (16, 6)),
                np.broadcast_to(-0.42 - 0.06 * ut + 0.05 * rw * np.sin(ut * 2.2), (16, 6)),
                np.broadcast_to(-1.12 - 0.96 * ut + 0.14 * rw * (1.0 - 0.3 * twist), (16, 6)),
            ],
            axis=-1,
        )
        col_t = np.broadcast_to(np.array([0.86, 0.65, 0.67], dtype=np.float32), pos_t.shape)
        rib_parts.append(grid_to_mesh(pos_t, col_t))

    return liner_mesh, lace_mesh, merge_meshes(rib_parts)


def make_motes():
    n = 420
    pts = np.column_stack(
        [RNG.uniform(-4.5, 4.5, n), RNG.uniform(-4.5, 4.5, n), RNG.uniform(-3.0, 3.4, n)]
    ).astype(np.float32)
    phases = RNG.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
    pal = np.array([[1.00, 0.84, 0.91], [0.98, 0.90, 0.55], [0.84, 0.70, 1.00]], np.float32)
    return pts, pal[RNG.integers(0, len(pal), n)], phases


def draw_motes(pts, cols, phases, song_t, bokeh_tex, beat_pulse):
    glDisable(GL_LIGHTING)
    glDepthMask(GL_FALSE)
    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, bokeh_tex)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    twinkle = 0.45 + 0.55 * np.sin(song_t * 2.1 + phases)
    r = 0.065 * (0.9 + 0.25 * beat_pulse)

    glBegin(GL_QUADS)
    for (x, y, z), (cr, cg, cb), a in zip(pts, cols, twinkle * (0.40 + 0.18 * beat_pulse)):
        glColor4f(float(cr), float(cg), float(cb), float(a))
        glTexCoord2f(0.0, 0.0); glVertex3f(x - r, y, z - r)
        glTexCoord2f(1.0, 0.0); glVertex3f(x + r, y, z - r)
        glTexCoord2f(1.0, 1.0); glVertex3f(x + r, y, z + r)
        glTexCoord2f(0.0, 1.0); glVertex3f(x - r, y, z + r)
    glEnd()

    glBindTexture(GL_TEXTURE_2D, 0)
    glDisable(GL_TEXTURE_2D)
    glDepthMask(GL_TRUE)
    glEnable(GL_LIGHTING)


def butterfly_pos(t):
    return np.array(
        [2.25 * math.cos(t * 0.60), 1.90 * math.sin(t * 0.60), 1.25 + 0.55 * math.sin(t * 1.0)],
        np.float32,
    )


def draw_wing_mesh(side, flap_angle, wing_tex, sheen):
    nu, nv = 10, 12
    u = np.linspace(0.0, 1.0, nu)[:, None]
    v = np.linspace(0.0, 1.0, nv)[None, :]

    span = (0.86 * (1.0 - 0.14 * (1.0 - v) ** 2)) * u
    chord = -0.34 + 0.66 * v - 0.08 * (u ** 2) * (1.0 - v)
    camber = 0.18 * np.sin(u * math.pi) * (0.35 + 0.65 * v) - 0.06 * (1.0 - v) * u

    glPushMatrix()
    glRotatef(math.degrees(flap_angle), 0.0, 1.0, 0.0)
    glBindTexture(GL_TEXTURE_2D, wing_tex)
    glBegin(GL_QUADS)
    for i in range(nu - 1):
        for j in range(nv - 1):
            pts = []
            uvs = []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                ii, jj = i + di, j + dj
                x = side * float(span[ii, 0])
                y = float(chord[0, jj])
                z = float(camber[ii, jj])
                pts.append((x, y, z))
                uvs.append((float(u[ii, 0]), float(v[0, jj])))
            c = 0.86 + 0.18 * sheen * (0.4 + 0.6 * u[i, 0])
            glColor4f(float(min(1.0, c * 0.94)), float(min(1.0, c * 0.98)), 1.0, 0.97)
            for (px, py, pz), (tu, tv) in zip(pts, uvs):
                glTexCoord2f(tu, tv)
                glVertex3f(px, py, pz)
    glEnd()
    glPopMatrix()


def draw_butterfly_and_trail(t, wing_tex, bokeh_tex, trail):
    pos = butterfly_pos(t)
    yaw_deg = math.degrees(
        math.atan2(1.90 * 0.60 * math.cos(t * 0.60), -2.25 * 0.60 * math.sin(t * 0.60))
    )
    flap = math.sin(t * 9.5) + 0.18 * math.sin(t * 19.0)
    sheen = 0.5 + 0.5 * math.cos(t * 2.2)

    glDisable(GL_LIGHTING)
    glDepthMask(GL_FALSE)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_ALPHA_TEST)
    glAlphaFunc(GL_GREATER, 0.15)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    glPushMatrix()
    glTranslatef(*pos)
    glRotatef(yaw_deg, 0.0, 0.0, 1.0)
    glRotatef(18.0, 1.0, 0.0, 0.0)

    for side in (-1.0, 1.0):
        fold = side * (0.32 + flap * 0.64)
        draw_wing_mesh(side, fold, wing_tex, sheen)

    glDisable(GL_TEXTURE_2D)
    glBegin(GL_QUADS)
    glColor4f(0.24, 0.13, 0.07, 0.99)
    glVertex3f(-0.04, -0.36, 0.02); glVertex3f(0.04, -0.36, 0.02)
    glColor4f(0.32, 0.18, 0.10, 0.99)
    glVertex3f(0.055, -0.04, 0.07); glVertex3f(-0.055, -0.04, 0.07)
    glColor4f(0.34, 0.20, 0.11, 0.99)
    glVertex3f(-0.065, -0.04, 0.07); glVertex3f(0.065, -0.04, 0.07)
    glColor4f(0.28, 0.16, 0.09, 0.99)
    glVertex3f(0.05,  0.16, 0.10); glVertex3f(-0.05,  0.16, 0.10)
    glEnd()

    glLineWidth(1.6)
    glColor4f(0.30, 0.17, 0.09, 0.98)
    glBegin(GL_LINE_STRIP)
    for s in (-1.0, 1.0):
        glVertex3f(s * 0.02, 0.16, 0.10)
        glVertex3f(s * 0.11, 0.34, 0.20)
        glVertex3f(s * 0.21, 0.48, 0.28)
    glEnd()
    glLineWidth(1.0)
    glPopMatrix()
    glDisable(GL_ALPHA_TEST)

    glEnable(GL_TEXTURE_2D)
    glBindTexture(GL_TEXTURE_2D, bokeh_tex)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    if len(trail) > 1:
        glBegin(GL_QUADS)
        n_tr = len(trail)
        for idx, (tx, ty, tz) in enumerate(trail):
            fade = 0.05 + 0.80 * (idx / max(1, n_tr - 1))
            r = 0.04 + 0.045 * fade
            glColor4f(0.24 + 0.32 * fade, 0.68 + 0.24 * fade, 1.0, fade * 0.38)
            glTexCoord2f(0.0, 0.0); glVertex3f(tx - r, ty, tz - r)
            glTexCoord2f(1.0, 0.0); glVertex3f(tx + r, ty, tz - r)
            glTexCoord2f(1.0, 1.0); glVertex3f(tx + r, ty, tz + r)
            glTexCoord2f(0.0, 1.0); glVertex3f(tx - r, ty, tz + r)
        glEnd()

    glBindTexture(GL_TEXTURE_2D, 0)
    glDisable(GL_TEXTURE_2D)
    glDepthMask(GL_TRUE)
    glEnable(GL_LIGHTING)


def setup_lighting():
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_LIGHT1)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glEnable(GL_COLOR_MATERIAL)
    glLightModelf(GL_LIGHT_MODEL_TWO_SIDE, 1.0)
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.26, 0.23, 0.30, 1.0))

    glLightfv(GL_LIGHT0, GL_POSITION, (2.5, -8.5, 6.5, 1.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 0.94, 0.96, 1.0))
    glLightfv(GL_LIGHT0, GL_SPECULAR, (0.7, 0.65, 0.7, 1.0))

    glLightfv(GL_LIGHT1, GL_POSITION, (-4.0, 4.0, 5.0, 1.0))
    glLightfv(GL_LIGHT1, GL_DIFFUSE, (0.55, 0.42, 0.75, 1.0))


def setup():
    pygame.init()
    pygame.font.init()
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_COMPATIBILITY
    )
    pygame.display.set_caption(
        "Blooming Particle Bouquet v4.11 | SPACE: pause, T: cue time, G: grain, V: vignette, L: lyrics"
    )
    pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
    glViewport(0, 0, W, H)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(42, W / H, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glEnable(GL_NORMALIZE)
    glDisable(GL_CULL_FACE)
    glShadeModel(GL_SMOOTH)
    glClearColor(0.012, 0.009, 0.022, 1.0)
    setup_lighting()


def main():
    setup()
    audio_ready = init_audio()
    lyric_font = load_lyric_font(size=64)

    lace_tex = create_lace_texture()
    bokeh_tex = create_bokeh_texture()
    wing_tex = create_morpho_wing_texture()
    grain_tex = create_grain_texture()
    vignette_tex = create_vignette_texture()

    specs = [
        (-0.68, -1.04,  0.26, 0.82, 0.35, "lily",           ( 62.0,  20.0,  -8.0)),
        ( 0.68, -0.78,  0.80, 0.80, 1.75, "lily",           ( 56.0, -24.0,  10.0)),
        (-0.10, -0.42,  1.66, 0.78, 3.05, "lily",           ( 48.0,   6.0,   0.0)),

        (-1.14, -0.10,  1.34, 0.60, 0.70, "tulip_violet",  ( 28.0,  24.0, -10.0)),
        (-1.22, -0.42,  0.96, 0.56, 2.00, "tulip_magenta", ( 36.0,  28.0, -14.0)),
        (-0.56,  0.24,  1.46, 0.58, 1.30, "tulip_magenta", ( 22.0,  12.0,  -4.0)),
        ( 0.22, -1.16,  0.18, 0.58, 3.40, "tulip_magenta", ( 54.0, -10.0,   6.0)),
        ( 1.16, -0.02,  1.22, 0.56, 4.20, "tulip_violet",  ( 26.0, -26.0,  12.0)),
        ( 1.06, -0.82,  0.48, 0.56, 5.00, "tulip_violet",  ( 44.0, -24.0,  14.0)),
        (-0.32,  0.58,  1.72, 0.54, 2.60, "tulip_violet",  ( 18.0,  14.0,  -6.0)),
        ( 0.52,  0.56,  1.68, 0.54, 3.85, "tulip_magenta", ( 20.0, -16.0,   8.0)),

        ( 0.86,  0.32,  1.36, 0.64, 0.15, "bud",            ( 16.0, -18.0,   8.0)),
        ( 0.24,  0.18,  1.22, 0.60, 1.05, "bud",            ( 18.0,  -6.0,   2.0)),
        (-0.22, -0.76,  0.88, 0.56, 2.20, "bud",            ( 30.0,   8.0,  -4.0)),
        ( 0.58, -0.22,  1.12, 0.58, 3.30, "bud",            ( 20.0, -12.0,   6.0)),
        (-0.78,  0.22,  1.20, 0.60, 4.00, "bud",            ( 16.0,  18.0,  -8.0)),
        ( 0.62, -1.04,  0.34, 0.54, 4.70, "bud",            ( 38.0, -16.0,   8.0)),

        ( 0.04, -0.80,  0.86, 0.54, 0.55, "rose_bud_blush", ( 44.0,  -4.0,   2.0)),
        (-0.42, -0.38,  1.16, 0.56, 1.65, "rose_bud_mauve", ( 34.0,  14.0,  -6.0)),
        ( 0.38, -0.44,  1.04, 0.52, 2.85, "rose_bud_blush", ( 38.0, -14.0,   6.0)),
        (-0.04,  0.14,  1.44, 0.52, 4.10, "rose_bud_mauve", ( 26.0,   2.0,   0.0)),
        (-0.88, -0.72,  0.66, 0.50, 1.15, "rose_bud_blush", ( 48.0,  22.0, -10.0)),
        ( 0.88, -0.46,  0.94, 0.50, 2.40, "rose_bud_mauve", ( 36.0, -22.0,  10.0)),
        ( 0.08,  0.54,  1.88, 0.52, 3.60, "rose_bud_blush", ( 16.0,  -2.0,   2.0)),
        (-0.56, -0.02,  1.32, 0.50, 4.90, "rose_bud_mauve", ( 28.0,  16.0,  -8.0)),
    ]

    builders = {
        "lily": lambda s, p: make_lily_mesh(s, p),
        "tulip_violet": lambda s, p: make_tulip_mesh("violet", s, p),
        "tulip_magenta": lambda s, p: make_tulip_mesh("magenta", s, p),
        "bud": lambda s, p: make_yellow_bud_mesh(s, p),
        "rose_bud_blush": lambda s, p: make_rose_bud_mesh("blush", s, p),
        "rose_bud_mauve": lambda s, p: make_rose_bud_mesh("mauve", s, p),
    }

    bloom_vbos = [
        upload_vbo_mesh(builders[kind](scale, phase), 1.0, grain=0.145, grain_seed=3000 + idx)
        for idx, (_, _, _, scale, phase, kind, _) in enumerate(specs)
    ]
    foliage_vbo = upload_vbo_mesh(
        make_stems_and_foliage((0.0, 0.0, -1.25), specs), 1.0, grain=0.10, grain_seed=4001
    )
    liner_raw, lace_raw, ribbon_raw = make_cover_meshes()
    liner_vbo = upload_vbo_mesh(liner_raw, 0.92, grain=0.10, grain_seed=4002)
    lace_vbo = upload_vbo_mesh(lace_raw, 0.96, grain=0.11, grain_seed=4003)
    ribbon_vbo = upload_vbo_mesh(ribbon_raw, 0.98, grain=0.075, grain_seed=4004)

    mote_pts, mote_cols, mote_phases = make_motes()

    grain_modes = [
        ("Balanced", 0.115),
        ("Strong", 0.18),
        ("Heavy", 0.26),
        ("Off", 0.0),
    ]
    grain_idx = 0
    show_vignette = True
    show_lyrics = True

    trail = []
    clock = pygame.time.Clock()
    running = True
    paused = False
    elapsed = 0.0
    song_t = 0.0
    loop_offset = 0.0
    last_raw_pos = None

    while running:
        dt = clock.tick(60) / 1000.0
        if not paused:
            elapsed += dt
            song_t, loop_offset, last_raw_pos = get_audio_time(
                audio_ready, elapsed, loop_offset, last_raw_pos
            )
            trail.append(butterfly_pos(song_t))
            if len(trail) > 55:
                trail.pop(0)

        beat_phase = (song_t * (SONG_BPM / 60.0)) % 1.0
        beat_pulse = math.exp(-beat_phase * 5.2)

        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_SPACE:
                    paused = not paused
                    if audio_ready:
                        if paused:
                            pygame.mixer.music.pause()
                        else:
                            pygame.mixer.music.unpause()
                elif event.key == K_t:
                    print(f"[Cue Timestamp]: {song_t:.2f}s")
                elif event.key == K_g:
                    grain_idx = (grain_idx + 1) % len(grain_modes)
                    print(f"[Grain]: {grain_modes[grain_idx][0]}")
                elif event.key == K_v:
                    show_vignette = not show_vignette
                    print(f"[Vignette]: {'On' if show_vignette else 'Off'}")
                elif event.key == K_l:
                    show_lyrics = not show_lyrics
                    print(f"[Lyrics]: {'On' if show_lyrics else 'Off'}")

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        gluLookAt(0.0, -9.8, 1.35, 0.0, 0.0, 0.10, 0.0, 0.0, 1.0)

        _, grain_strength = grain_modes[grain_idx]
        draw_screen_post(grain_tex, vignette_tex, song_t, grain_strength, show_vignette, beat_pulse)

        draw_motes(mote_pts, mote_cols, mote_phases, song_t, bokeh_tex, beat_pulse)

        glPushMatrix()
        glRotatef(math.sin(song_t * 0.55) * 12.0, 0.0, 0.0, 1.0)
        glTranslatef(0.0, 0.0, math.sin(song_t * 1.2) * 0.03 + beat_pulse * 0.025)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        draw_vbo_mesh(liner_vbo, shininess=12.0, spec=(0.12, 0.08, 0.14))
        draw_vbo_mesh(foliage_vbo, shininess=22.0, spec=(0.14, 0.24, 0.16))

        for vbo_mesh, (x, y, z, _, phase, kind, (px, ry, yz)) in zip(bloom_vbos, specs):
            glPushMatrix()
            glTranslatef(x, y, z)
            glRotatef(yz, 0.0, 0.0, 1.0)
            glRotatef(px + math.sin(song_t * 1.3 + phase) * 2.5, 1.0, 0.0, 0.0)
            glRotatef(ry + math.cos(song_t * 1.0 + phase * 0.8) * 2.5, 0.0, 1.0, 0.0)
            s_pulse = 1.0 + 0.022 * beat_pulse
            glScalef(s_pulse, s_pulse, s_pulse)
            if kind == "lily":
                draw_vbo_mesh(vbo_mesh, shininess=18.0, spec=(0.08, 0.06, 0.09))
            else:
                draw_vbo_mesh(vbo_mesh, shininess=30.0, spec=(0.24, 0.20, 0.24))
            glPopMatrix()

        draw_vbo_mesh(ribbon_vbo, shininess=72.0, spec=(0.75, 0.62, 0.64))
        glEnable(GL_ALPHA_TEST)
        glAlphaFunc(GL_GREATER, 0.25)
        draw_vbo_mesh(lace_vbo, tex_id=lace_tex, shininess=40.0, spec=(0.35, 0.25, 0.45))
        glDisable(GL_ALPHA_TEST)

        glPopMatrix()

        glPushMatrix()
        glRotatef(-song_t * 7.0, 0.0, 0.0, 1.0)
        draw_butterfly_and_trail(song_t, wing_tex, bokeh_tex, trail)
        glPopMatrix()

        draw_beside_bouquet_lyrics(lyric_font, song_t, beat_pulse, show_lyrics)
        draw_rhythm_bars(song_t, beat_pulse, show_lyrics)

        pygame.display.flip()

    if audio_ready:
        pygame.mixer.music.stop()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
