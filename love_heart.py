from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
INTRO_SECONDS = 3.0
LOOP_SECONDS = 12.0
START_ANGLE = 0.0
FRONT_LINGER = 0.25
BACKGROUND = (0, 0, 0)
SEED = 14

GATHER_END = 0.66
FLIGHT = 0.40
SCATTER_RADIUS = (1.9, 2.7)
SWIRL = 1.7
GATHER_STARS = 120
SPARKLE_ARRIVAL = (0.45, 0.92)
SPARKLE_FADE_IN = 0.08
SHEEN_TIME = (0.7, 0.9)
SHEEN_WIDTH = 0.07
SHEEN_SLANT = 0.45
SHEEN_PASSES = 2
AMBIENT_STARS = 70
GLITTER_STARS = 180
GLITTER_SHARPNESS = 10

HEART_WIDTH = 0.98
CENTER_Y = 0.46
THICKNESS = 0.24
SOFTNESS = 0.16
EDGE_SOFT = 0.26
EDGE_DIM = 0.75
CAMERA_DISTANCE = 4.5
DEPTH_DIM = 0.8
BACK_DIM = 0.06
BACK_FADE = (-0.35, 0.2)
MIN_SQUASH = 0.55
TOP_LIGHT = 0.0
KEY_LIGHT = (-0.45, 0.55, 0.70)

PHRASE_SIZE = 30
LINE_SPACING = 0.72
PHRASE_GAP = -0.18
ROW_MARGIN = -0.02
TEXT_LAYERS = 2
LAYER_SINK = 0.05
LAYER_LIGHT = 0.42
RIM_SPACING = 0.075
RIM_INSET = 0.02
RIM_SIZE = 0.8
RIM_LIGHT = 0.9
PHRASES = (
    ("I love you", "latin"),
    ("Te amo", "latin"),
    ("Je t'aime", "latin"),
    ("Ti amo", "latin"),
    ("Ich liebe dich", "latin"),
    ("Eu te amo", "latin"),
    ("Amo te", "latin"),
    ("Σ' αγαπώ", "latin"),
    ("Я тебя люблю", "latin"),
    ("愛してる", "japanese"),
    ("사랑해요", "korean"),
    ("我爱你", "chinese"),
    ("ﻚﺒﺣﺃ", "latin"),
    ("ךתוא בהוא ינא", "latin"),
    ("मैं तुमसे प्यार करता हूँ", "devanagari"),
    ("ฉันรักคุณ", "thai"),
    ("Ik hou van jou", "latin"),
    ("Jag älskar dig", "latin"),
    ("Kocham cię", "latin"),
    ("Səni sevirəm", "latin"),
    ("Nakupenda", "latin"),
    ("Rakastan sinua", "latin"),
    ("Te iubesc", "latin"),
    ("Szeretlek", "latin"),
    ("Ég elska þig", "latin"),
    ("Is breá liom thú", "latin"),
    ("Я тебе кохаю", "latin"),
    ("Anh yêu em", "latin"),
)
FONTS = {
    "latin": ("segoeui.ttf", "segoeui,arial,dejavusans,helvetica"),
    "japanese": ("YuGothM.ttc", "yugothicmedium,meiryo,msgothic,notosanscjkjp,hiraginosans"),
    "korean": ("malgun.ttf", "malgungothic,applegothic,notosanscjkkr"),
    "chinese": ("msyh.ttc", "microsoftyahei,simhei,notosanscjksc,pingfangsc"),
    "devanagari": ("Nirmala.ttf", "nirmalaui,mangal,notosansdevanagari,kohinoordevanagari"),
    "thai": ("leelawui.ttf", "leelawadeeui,tahoma,notosansthai,thonburi"),
}
SHAPING = {"devanagari": "Deva", "thai": "Thai", "japanese": "Jpan", "korean": "Kore", "chinese": "Hans"}
SPARKLE_SIZE = 84
SPARKLE_BRIGHTNESS = 1.7
SPARKLE_RAY = 0.085
SPARKLE_LEVELS = 6

PALETTE = ((0.00, (0, 0, 0)), (1.00, (255, 170, 225)))
NEON_GLOW = (255, 120, 200)
STAR_COLOR = (255, 236, 248)
COLOR_JITTER = 0.0
BRIGHTNESS = 1.25
GLOW = 0.8
GLOW_WIDE = 0.35

USERNAME = "diamondart.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
HUD_FONT = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"

TAU = math.tau
MIN_FONT_PX = 6
SIZE_STEP = 1.06
SQUASH_LEVELS = 8
COLOR_LEVELS = 48
CACHE_LIMIT = 20000


def smoothstep(lo, hi, x):
    x = np.clip((np.asarray(x, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ease_out(x):
    return 1.0 - (1.0 - np.clip(x, 0.0, 1.0)) ** 3


def palette_color(light: float) -> tuple[int, int, int]:
    stops = [s for s, _ in PALETTE]
    colors = np.array([c for _, c in PALETTE], np.float64)
    rgb = [np.interp(light, stops, colors[:, k]) for k in range(3)]
    return tuple(int(round(v)) for v in rgb)


def heart_outline(samples: int = 2400) -> np.ndarray:
    t = np.linspace(0, TAU, samples, endpoint=False)
    x = np.sin(t) ** 3
    y = (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 16
    step = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    length = np.concatenate([[0.0], np.cumsum(step)])
    even = np.linspace(0, length[-1], samples, endpoint=False)
    x = np.interp(even, length, np.append(x, x[0]))
    y = np.interp(even, length, np.append(y, y[0]))
    width = SOFTNESS / length[-1] * samples
    blur = np.exp(-0.5 * (np.fft.fftfreq(samples) * samples * TAU / samples * width) ** 2)
    x = np.real(np.fft.ifft(np.fft.fft(x) * blur))
    y = np.real(np.fft.ifft(np.fft.fft(y) * blur))
    scale = 1.0 / np.abs(x).max()
    y = (y - 0.5 * (y.max() + y.min())) * scale
    return np.stack([x * scale, y], axis=1)


def row_segments(outline: np.ndarray, y: float, margin: float) -> list[tuple[float, float]]:
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
    share = (y - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
    xs = np.sort(a[cross, 0] + share * (b[cross, 0] - a[cross, 0]))
    pairs = [(xs[k] + margin, xs[k + 1] - margin) for k in range(0, len(xs) - 1, 2)]
    return [(lo, hi) for lo, hi in pairs if hi > lo]


def edge_distance(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    points = np.stack([np.ravel(x), np.ravel(y)], axis=1)
    return np.min(np.linalg.norm(points[:, None, :] - outline[None, ::4, :], axis=2), axis=1).reshape(np.shape(x))


def heart_depth(outline: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return THICKNESS * np.sqrt(np.clip(edge_distance(outline, x, y) / 0.55, 0.0, 1.0))


def surface_normal(outline: np.ndarray, x: np.ndarray, y: np.ndarray, side: float) -> np.ndarray:
    step = 0.02
    dx = (heart_depth(outline, x + step, y) - heart_depth(outline, x - step, y)) / (2 * step)
    dy = (heart_depth(outline, x, y + step) - heart_depth(outline, x, y - step)) / (2 * step)
    normal = np.stack([-side * dx, -side * dy, np.full_like(dx, side)], axis=1)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


class Layout:
    def __init__(self, widths: np.ndarray, rng):
        self.widths = widths
        self.rng = rng
        self.items: list[tuple[float, float, int, float]] = []

    def pick(self, room: float, size: float, previous: int) -> int:
        fits = np.flatnonzero((self.widths * size <= room) & (np.arange(len(self.widths)) != previous))
        if len(fits) == 0:
            return -1
        return int(self.rng.choice(fits))

    def fill(self, lo: float, hi: float, y: float, size: float, swell: float) -> None:
        room_size = size * swell
        gap = PHRASE_GAP * room_size
        chosen, used, previous = [], 0.0, -1
        while True:
            phrase = self.pick(hi - lo - used - gap * (len(chosen) + 1), room_size, previous)
            if phrase < 0:
                break
            chosen.append(phrase)
            used += self.widths[phrase] * room_size
            previous = phrase
        if not chosen:
            return
        spare = (hi - lo - used) / (len(chosen) + 1)
        x = lo + spare
        for phrase in chosen:
            width = self.widths[phrase] * room_size
            self.items.append((x + width / 2, y, phrase, size))
            x += width + spare


def layout_rows(outline: np.ndarray, widths: np.ndarray, rng, size: float, offset: float):
    layout = Layout(widths, rng)
    top, bottom = outline[:, 1].max(), outline[:, 1].min()
    y = top - size * LINE_SPACING * (0.75 + offset)
    while y > bottom + size * LINE_SPACING * 0.5:
        swell = CAMERA_DISTANCE / (CAMERA_DISTANCE - float(heart_depth(outline, np.array([0.0]), np.array([y]))[0]))
        for lo, hi in row_segments(outline, y, ROW_MARGIN):
            layout.fill(lo, hi, y, size, swell)
        y -= size * LINE_SPACING * swell
    return layout.items


class Heart:
    def __init__(self, unit_px: float, measure):
        rng = np.random.default_rng(SEED)
        self.outline = heart_outline()
        widths = np.array([measure(text, group) for text, group in PHRASES]) / 100.0
        face = np.array([(x, y, phrase, 0.98 - LAYER_SINK * layer, LAYER_LIGHT ** layer)
                         for layer in range(TEXT_LAYERS)
                         for x, y, phrase, size in
                         layout_rows(self.outline, widths, rng, PHRASE_SIZE / unit_px, layer / TEXT_LAYERS)], np.float64)
        rim_x, rim_y, rim_nx, rim_ny = self.rim()
        self.front = len(face)
        rims = len(rim_x)
        phrase = np.concatenate([face[:, 2], rng.integers(0, len(PHRASES), rims)]).astype(int)
        jitter = rng.uniform(-COLOR_JITTER, COLOR_JITTER, self.front + rims)
        x = np.concatenate([face[:, 0], -face[:, 0], rim_x, -rim_x])
        y = np.concatenate([face[:, 1], face[:, 1], rim_y, rim_y])
        count = len(x)
        self.phrase = np.concatenate([phrase[:self.front], phrase[:self.front], phrase[self.front:], phrase[self.front:]])
        on_rim = np.arange(count) >= 2 * self.front
        self.size = np.where(on_rim, RIM_SIZE, 1.0) * PHRASE_SIZE
        self.light = np.concatenate([face[:, 4], face[:, 4], np.full(2 * rims, RIM_LIGHT)])
        top, bottom = self.outline[:, 1].max(), self.outline[:, 1].min()
        self.bias = np.concatenate([jitter[:self.front], jitter[:self.front], jitter[self.front:], jitter[self.front:]])
        self.bias = self.bias - TOP_LIGHT * (top - y) / (top - bottom)
        depth = heart_depth(self.outline, face[:, 0], face[:, 1]) * face[:, 3]
        self.anchor = np.stack([x, y, np.concatenate([depth, -depth, np.zeros(2 * rims)])], axis=1)
        self.normal = np.concatenate([surface_normal(self.outline, face[:, 0], face[:, 1], 1.0),
                                      surface_normal(self.outline, -face[:, 0], face[:, 1], -1.0),
                                      np.stack([rim_nx, rim_ny, np.zeros(rims)], axis=1),
                                      np.stack([-rim_nx, rim_ny, np.zeros(rims)], axis=1)])
        self.soft = EDGE_DIM + (1.0 - EDGE_DIM) * smoothstep(0.0, EDGE_SOFT, edge_distance(self.outline, x, y))
        self.start = rng.uniform(0.0, GATHER_END - FLIGHT, count)
        angle = np.arctan2(self.anchor[:, 2], self.anchor[:, 0])
        self.cylinder = np.stack([np.hypot(self.anchor[:, 0], self.anchor[:, 2]), angle, self.anchor[:, 1]], axis=1)
        self.scatter = np.stack([rng.uniform(*SCATTER_RADIUS, count),
                                 angle + SWIRL + rng.uniform(-0.6, 0.6, count),
                                 self.anchor[:, 1] * 1.5 + rng.uniform(-1.1, 1.1, count)], axis=1)
        self.stars = Stars(self, rng)

    def rim(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        outline = self.outline
        tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        if np.sum(normal * outline) < 0:
            normal = -normal
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))])
        picks = np.searchsorted(length, np.arange(0.0, length[-1], RIM_SPACING))
        picks = picks[outline[picks, 0] > RIM_SPACING / 2]
        spot = outline[picks] - normal[picks] * RIM_INSET
        return spot[:, 0], spot[:, 1], normal[picks, 0], normal[picks, 1]

    def positions(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if t >= 1.0:
            return self.anchor, np.ones(len(self.anchor))
        grow = ease_out((t - self.start) / FLIGHT)
        r, a, y = (self.scatter[:, k] + (self.cylinder[:, k] - self.scatter[:, k]) * grow for k in range(3))
        return np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1), grow


class Stars:
    def __init__(self, heart: Heart, rng):
        outline = heart.outline
        half = AMBIENT_STARS // 2
        pick = rng.integers(0, len(outline), half)
        spread = rng.uniform(1.06, 1.32, half)
        self.ambient = mirrored(np.stack([outline[pick, 0] * spread, outline[pick, 1] * spread,
                                          rng.uniform(-0.7, 0.7, half)], axis=1))
        self.ambient_rate = np.tile(rng.integers(1, 5, half), 2)
        self.ambient_phase = np.tile(rng.uniform(0, 1, half), 2)
        target = heart.anchor[rng.integers(0, len(heart.anchor), GATHER_STARS)]
        self.gather_to = np.stack([np.hypot(target[:, 0], target[:, 2]), np.arctan2(target[:, 2], target[:, 0]),
                                   target[:, 1]], axis=1)
        self.gather_from = np.stack([rng.uniform(*SCATTER_RADIUS, GATHER_STARS),
                                     self.gather_to[:, 1] + SWIRL + rng.uniform(-1, 1, GATHER_STARS),
                                     rng.uniform(-1.6, 1.6, GATHER_STARS)], axis=1)
        self.gather_start = rng.uniform(0.0, GATHER_END - FLIGHT, GATHER_STARS)
        self.twinkle = rng.uniform(0, TAU, GATHER_STARS)
        half = GLITTER_STARS // 2
        chosen = rng.integers(0, heart.front, half)
        glitter = heart.anchor[chosen] + heart.normal[chosen] * 0.03
        glitter[:, 0] += rng.uniform(-0.07, 0.07, half)
        self.glitter = mirrored(glitter)
        self.glitter_rate = np.tile(rng.integers(2, 7, half), 2)
        self.glitter_phase = np.tile(rng.uniform(0, 1, half), 2)
        self.ambient_arrival = rng.uniform(*SPARKLE_ARRIVAL, len(self.ambient))
        self.glitter_arrival = rng.uniform(*SPARKLE_ARRIVAL, len(self.glitter))

    def points(self, seconds: float, t: float):
        parts = []
        loop = (seconds - INTRO_SECONDS) / LOOP_SECONDS
        if t > SPARKLE_ARRIVAL[0]:
            calm = smoothstep(self.ambient_arrival, self.ambient_arrival + SPARKLE_FADE_IN, t) if t < 1 else 1.0
            light = (0.5 + 0.5 * np.sin(TAU * (self.ambient_rate * loop + self.ambient_phase))) ** 4 * calm
            parts.append((self.ambient, 0.8 * light))
            calm = smoothstep(self.glitter_arrival, self.glitter_arrival + SPARKLE_FADE_IN, t) if t < 1 else 1.0
            flash = (0.5 + 0.5 * np.sin(TAU * (self.glitter_rate * loop + self.glitter_phase))) ** GLITTER_SHARPNESS
            parts.append((self.glitter, flash * calm))
        if t < 1.0:
            progress = (t - self.gather_start) / FLIGHT
            live = (progress > 0) & (progress < 1)
            if live.any():
                grow = ease_out(progress[live])
                r, a, y = (self.gather_from[live, k] + (self.gather_to[live, k] - self.gather_from[live, k]) * grow
                           for k in range(3))
                light = np.sin(np.pi * progress[live]) * (0.6 + 0.4 * np.sin(18 * seconds + self.twinkle[live]))
                parts.append((np.stack([r * np.cos(a), y, r * np.sin(a)], axis=1), light))
        if not parts:
            return np.zeros((0, 3)), np.zeros(0)
        return tuple(np.concatenate(p) for p in zip(*parts))


def mirrored(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points, points * np.array([-1.0, 1.0, -1.0])])


def sparkle_shape(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    ray = lambda along, across: np.clip(1.0 - np.abs(along), 0.0, 1.0) ** 2.2 * np.exp(-(across / SPARKLE_RAY) ** 2)
    core = np.exp(-(x * x + y * y) / 0.012)
    return np.clip(np.maximum(ray(x, y), ray(y, x)) + core, 0.0, 1.0)


def find_font(group: str, size: int) -> pygame.font.Font:
    file, names = FONTS[group]
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / file
    font = pygame.font.Font(str(path) if path.is_file() else pygame.font.match_font(names), size)
    if group in SHAPING:
        font.set_script(SHAPING[group])
    return font


class Sprites:
    def __init__(self):
        self.fonts: dict[tuple[str, int], pygame.font.Font] = {}
        self.white: dict[tuple, pygame.Surface] = {}
        self.tinted: dict[tuple, pygame.Surface] = {}
        self.colors = [palette_color(k / (COLOR_LEVELS - 1)) for k in range(COLOR_LEVELS)]
        self.texts = list(PHRASES)
        self.sparkles: dict[tuple[int, int], pygame.Surface] = {}

    def font(self, group: str, size: int) -> pygame.font.Font:
        key = (group, size)
        if key not in self.fonts:
            self.fonts[key] = find_font(group, size)
        return self.fonts[key]

    def measure(self, text: str, group: str) -> float:
        return self.font(group, 100).size(text)[0]

    def sparkle(self, size: int, light: int) -> pygame.Surface:
        key = (size, light)
        sprite = self.sparkles.get(key)
        if sprite is None:
            color = np.array(STAR_COLOR, np.float64) * light / (COLOR_LEVELS - 1)
            pixels = sparkle_shape(size)[:, :, None] * color
            sprite = pygame.surfarray.make_surface(np.round(pixels).astype(np.uint8))
            self.sparkles[key] = sprite
        return sprite

    def get(self, text_id: int, size: int, squash: int, light: int) -> pygame.Surface:
        key = (text_id, size, squash, light)
        sprite = self.tinted.get(key)
        if sprite is not None:
            return sprite
        base = self.white.get((text_id, size, squash))
        if base is None:
            plain = self.white.get((text_id, size, SQUASH_LEVELS))
            if plain is None:
                text, group = self.texts[text_id]
                plain = self.font(group, size).render(text, True, (255, 255, 255))
                self.white[(text_id, size, SQUASH_LEVELS)] = plain
            if squash == SQUASH_LEVELS:
                base = plain
            else:
                fold = MIN_SQUASH + (1.0 - MIN_SQUASH) * squash / SQUASH_LEVELS
                base = pygame.transform.smoothscale(plain, (max(1, round(plain.get_width() * fold)), plain.get_height()))
                self.white[(text_id, size, squash)] = base
        if len(self.tinted) > CACHE_LIMIT:
            self.tinted.clear()
        sprite = base.copy()
        sprite.fill((*self.colors[light], 255), special_flags=pygame.BLEND_RGBA_MULT)
        self.tinted[key] = sprite
        return sprite


class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.hud_font = pygame.font.Font(pygame.font.match_font(HUD_FONT), max(11, round(HUD_SIZE * self.k)))
        self.sprites = Sprites()
        self.unit = HEART_WIDTH * width / 2
        self.focal = self.unit * CAMERA_DISTANCE
        self.center = (width / 2, CENTER_Y * height)
        self.heart = Heart(HEART_WIDTH * WIDTH / 2, self.sprites.measure)
        key = np.array(KEY_LIGHT)
        self.key = key / np.linalg.norm(key)
        self.sheen_band = self._sheen_band()
        self.sheen_mask = pygame.Surface(self.size, 0, 32)

    def draw(self, seconds: float) -> pygame.Surface:
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        phase = TAU * ((seconds - INTRO_SECONDS) / LOOP_SECONDS % 1.0)
        yaw = math.radians(START_ANGLE) + (phase - FRONT_LINGER * math.sin(phase)) / 2
        light, glow = self._mood(t)
        self.canvas.fill(BACKGROUND)
        words = self._draw_words(yaw, seconds, t, light)
        self._sheen(t)
        self._draw_sparkles(yaw, seconds, t)
        self._glow(glow)
        self._draw_hud(math.degrees(yaw) % 360.0, glow, words)
        return self.canvas

    def _mood(self, t: float) -> tuple[float, float]:
        done = float(smoothstep(0.0, GATHER_END, t))
        light = BRIGHTNESS * (0.55 + 0.45 * done)
        glow = GLOW * (0.35 + 0.65 * done)
        return light, glow

    def _project(self, points: np.ndarray, yaw: float):
        c, s = math.cos(yaw), math.sin(yaw)
        x = points[:, 0] * c + points[:, 2] * s
        z = -points[:, 0] * s + points[:, 2] * c
        y = points[:, 1]
        depth = np.maximum(CAMERA_DISTANCE - z, 0.6)
        zoom = self.focal / depth
        return self.center[0] + x * zoom, self.center[1] - y * zoom, z, CAMERA_DISTANCE / depth

    def _draw_words(self, yaw: float, seconds: float, t: float, light: float) -> int:
        heart = self.heart
        points, grow = heart.positions(t)
        sx, sy, z, zoom = self._project(points, yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        n = heart.normal
        facing = -n[:, 0] * s + n[:, 2] * c
        turned = np.stack([n[:, 0] * c + n[:, 2] * s, n[:, 1], facing], axis=1)
        front = np.clip((z + 1.0) / 2.0, 0.0, 1.0)
        shade = (DEPTH_DIM + (1.0 - DEPTH_DIM) * front ** 1.3) * (0.72 + 0.28 * np.maximum(turned @ self.key, 0.0))
        shade *= 1.0 + (BACK_DIM + (1.0 - BACK_DIM) * smoothstep(*BACK_FADE, facing) - 1.0) * grow
        seen = smoothstep(heart.start - 0.12, heart.start, t) if t < 1 else 1.0
        soft = 1.0 + (heart.soft - 1.0) * c * c
        value = np.clip((shade * heart.light * light + heart.bias) * soft * (0.3 + 0.7 * grow) * seen, 0.0, 1.0)
        squash = 1.0 + (MIN_SQUASH + (1.0 - MIN_SQUASH) * np.abs(facing) - 1.0) * grow
        px = heart.size * self.k * zoom * (0.6 + 0.4 * grow)
        size_level = np.round(np.log(np.maximum(px, MIN_FONT_PX) / MIN_FONT_PX) / math.log(SIZE_STEP))
        sizes = np.round(MIN_FONT_PX * SIZE_STEP ** size_level).astype(int)
        folds = np.round((squash - MIN_SQUASH) / (1.0 - MIN_SQUASH) * SQUASH_LEVELS).clip(0, SQUASH_LEVELS).astype(int)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        shown = np.flatnonzero(levels > 1)
        order = shown[np.argsort(z[shown])]
        blits = []
        for i in order:
            sprite = self.sprites.get(heart.phrase[i], sizes[i], folds[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2))))
        self.canvas.blits(blits, doreturn=False)
        return len(order)

    def _draw_sparkles(self, yaw: float, seconds: float, t: float) -> None:
        points, light = self.heart.stars.points(seconds, t)
        if len(points) == 0:
            return
        sx, sy, z, zoom = self._project(points, yaw)
        front = np.clip((z + 1.3) / 2.6, 0.0, 1.0)
        value = np.clip(SPARKLE_BRIGHTNESS * light * (0.35 + 0.65 * front), 0, 1)
        levels = np.round(value * (COLOR_LEVELS - 1)).astype(int)
        grow = np.ceil(value * SPARKLE_LEVELS) / SPARKLE_LEVELS
        size = (np.round(SPARKLE_SIZE * self.k * zoom * grow / 2) * 2 + 1).astype(int).clip(5, None)
        blits = []
        for i in np.flatnonzero(levels > 1):
            sprite = self.sprites.sparkle(size[i], levels[i])
            w, h = sprite.get_size()
            blits.append((sprite, (round(sx[i] - w / 2), round(sy[i] - h / 2)), None, pygame.BLEND_RGB_ADD))
        self.canvas.blits(blits, doreturn=False)

    def _sheen_band(self) -> pygame.Surface:
        w, h = self.size
        x = np.arange(3 * w, dtype=np.float32)[:, None] - 1.5 * w
        y = np.arange(h, dtype=np.float32)[None, :] - self.center[1]
        across = (x + y * SHEEN_SLANT) / (SHEEN_WIDTH * w)
        band = np.exp(-across * across) * 255.0
        return pygame.surfarray.make_surface(np.repeat(band[:, :, None], 3, axis=2).astype(np.uint8))

    def _sheen(self, t: float) -> None:
        start, end = SHEEN_TIME
        if not start < t < end:
            return
        w, h = self.size
        travel = float(smoothstep(start, end, t))
        reach = w * (1.0 + SHEEN_SLANT * h / w)
        offset = round(-1.5 * w + (travel - 0.5) * (reach + 4 * SHEEN_WIDTH * w))
        self.sheen_mask.fill((0, 0, 0))
        self.sheen_mask.blit(self.sheen_band, (offset, 0))
        shine = self.canvas.copy()
        shine.blit(self.sheen_mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        for _ in range(SHEEN_PASSES):
            self.canvas.blit(shine, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def _glow(self, strength: float) -> None:
        w, h = self.size
        for shrink, gain in ((6, strength), (20, strength * GLOW_WIDE)):
            small = pygame.transform.smoothscale(self.canvas, (max(1, w // shrink), max(1, h // shrink)))
            pixels = pygame.surfarray.array3d(small).astype(np.float32).max(axis=2, keepdims=True)
            neon = pixels * (1.3 * gain / 255.0) * np.array(NEON_GLOW, np.float32)
            pygame.surfarray.blit_array(small, np.clip(neon, 0, 255).astype(np.uint8))
            halo = pygame.transform.smoothscale(small, self.size)
            self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    def _draw_hud(self, angle: float, glow: float, words: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {angle:06.2f}°   glow {glow:4.0%}", HUD_DIM),
                 (f"languages {len(PHRASES)}   words {words:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)
        present(window, painter.draw(seconds), size)


def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dünya dillerinde 'Seni seviyorum' yazılarından oluşan dönen 3D kalp")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
