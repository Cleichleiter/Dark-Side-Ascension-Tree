# animation.py
from __future__ import annotations

import math
from typing import Optional, Dict, Any

import numpy as np

from lib.base_animation import BaseAnimation
from utils.geometry import POINTS_3D


# ----------------------------
# small math helpers
# ----------------------------
def _clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    x = _clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def _gauss(d: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(d * d) / (2.0 * sigma * sigma + 1e-12))


def _rgb(r: float, g: float, b: float) -> np.ndarray:
    return np.array([r, g, b], dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v) + 1e-12)
    return v / n


def _wrap01(x: np.ndarray) -> np.ndarray:
    return x - np.floor(x)


# ----------------------------
# Animation
# ----------------------------
class Animation(BaseAnimation):
    """
    Dark Side Ascension — Imperial March Sync (optimized + more dramatic)

    Design goals:
      - Absolute black baseline (no ambient glow)
      - Strong “1 & 3” authoritarian hits (Imperial March feel)
      - Marching columns that “lock” per beat (less mush, more snap)
      - Saber slashes + ring shockwaves on accented beats
      - Phrase-level sweeps every 8 beats (big dramatic movement)
      - Finale holds a red core + white crown with aggressive strobing

    Run:
      python run_animation.py --show-tree --background black
      python run_animation.py --show-tree --background black --args "{\"fps\": 60, \"bpm\": 104, \"master\": 1.45}"

    If you’re aligning to an actual audio playback that has startup latency, adjust:
      --args "{\"sync_offset\": 0.35}"
    """

    def __init__(
        self,
        frameBuf,
        *,
        fps: Optional[int] = 60,
        bpm: float = 104.0,
        master: float = 1.40,
        sync_offset: float = 0.00,  # seconds: shifts all timing forward/backward to match audio start
        intro_black: float = 1.10,
        phase2_seconds: float = 12.0,
        phase3_seconds: float = 26.0,
        phase4_seconds: float = 34.0,
        phase5_seconds: float = 14.0,  # retained for compatibility; phase 5 runs indefinitely
        stomp_strength: float = 1.35,
        saber_rate: float = 1.65,
        chaos_bursts: float = 1.25,
        phrase_beats: int = 8,
        columns: int = 10,
    ):
        super().__init__(frameBuf, fps=fps)
        self.t = 0

        self.bpm = float(bpm)
        self.master = float(master)
        self.sync_offset = float(sync_offset)

        self.beat_period = 60.0 / max(self.bpm, 1e-6)

        self.intro_black = float(intro_black)
        self.p2 = float(phase2_seconds)
        self.p3 = float(phase3_seconds)
        self.p4 = float(phase4_seconds)
        self.p5 = float(phase5_seconds)  # not used for end, kept for args compatibility

        self.stomp_strength = float(stomp_strength)
        self.saber_rate = float(saber_rate)
        self.chaos_bursts = float(chaos_bursts)

        self.phrase_beats = int(max(1, phrase_beats))
        self.columns = int(max(4, columns))

        # ----------------------------
        # Geometry precompute (centered)
        # ----------------------------
        pts = POINTS_3D.astype(np.float32)
        mn = np.min(pts, axis=0)
        mx = np.max(pts, axis=0)
        mid = (mn + mx) * 0.5
        self.P = pts - mid  # (N,3)

        x = self.P[:, 0]
        y = self.P[:, 1]
        z = self.P[:, 2]

        y_min = float(np.min(y))
        y_max = float(np.max(y))
        self.h = _clamp01((y - y_min) / (y_max - y_min + 1e-12))  # height 0..1

        ang = np.arctan2(z, x)  # [-pi, pi]
        self.a = _wrap01((ang + math.pi) / (2.0 * math.pi))  # angle 0..1

        r = np.sqrt(x * x + z * z)
        self.r = _clamp01(r / (float(np.max(r)) + 1e-12))  # radius 0..1

        self.top_mask = self.h >= 0.965
        self.mid_mask = (self.h >= 0.45) & (self.h <= 0.80)
        self.base_mask = self.h <= 0.35

        # Useful precomputes for fast burst distances
        self.P_norm2 = np.sum(self.P * self.P, axis=1).astype(np.float32)  # (N,)

        # ----------------------------
        # Palette
        # ----------------------------
        self.RED = _rgb(255, 0, 0)
        self.DEEP_RED = _rgb(150, 0, 0)
        self.BLACK_RED = _rgb(70, 0, 0)
        self.WHITE = _rgb(255, 255, 255)

        # ----------------------------
        # Deterministic RNG
        # ----------------------------
        self.rng = np.random.default_rng(1337)

        # Beat edge tracking
        self._last_beat_index = -999999

        # ----------------------------
        # Events (vectorized containers)
        # ----------------------------
        # Slashes: planes moving through space
        self.slash_n = np.zeros((0, 3), dtype=np.float32)
        self.slash_speed = np.zeros((0,), dtype=np.float32)
        self.slash_width = np.zeros((0,), dtype=np.float32)
        self.slash_age = np.zeros((0,), dtype=np.float32)
        self.slash_life = np.zeros((0,), dtype=np.float32)
        self.slash_d0 = np.zeros((0,), dtype=np.float32)
        self.slash_color = np.zeros((0, 3), dtype=np.float32)

        # Bursts: expanding ring shells
        self.burst_center = np.zeros((0, 3), dtype=np.float32)
        self.burst_radius = np.zeros((0,), dtype=np.float32)
        self.burst_speed = np.zeros((0,), dtype=np.float32)
        self.burst_width = np.zeros((0,), dtype=np.float32)
        self.burst_age = np.zeros((0,), dtype=np.float32)
        self.burst_life = np.zeros((0,), dtype=np.float32)
        self.burst_color = np.zeros((0, 3), dtype=np.float32)

        # Burst anchors (stable)
        self._burst_points = self.rng.choice(len(self.P), size=72, replace=False)
        self._burst_cursor = 0

        # Phase 5 entry flag (so we can do a single big hit)
        self._did_finale_entry = False

    @classmethod
    def get_default_parameters(cls) -> Dict[str, Any]:
        return {
            "fps": 60,
            "bpm": 104.0,
            "master": 1.40,
            "sync_offset": 0.00,
            "intro_black": 1.10,
            "phase2_seconds": 12.0,
            "phase3_seconds": 26.0,
            "phase4_seconds": 34.0,
            "phase5_seconds": 14.0,
            "stomp_strength": 1.35,
            "saber_rate": 1.65,
            "chaos_bursts": 1.25,
            "phrase_beats": 8,
            "columns": 10,
        }

    @classmethod
    def validate_parameters(cls, parameters):
        super().validate_parameters(parameters)
        p = {**cls.get_default_parameters(), **(parameters or {})}

        numeric = (
            "bpm",
            "master",
            "sync_offset",
            "intro_black",
            "phase2_seconds",
            "phase3_seconds",
            "phase4_seconds",
            "phase5_seconds",
            "stomp_strength",
            "saber_rate",
            "chaos_bursts",
        )
        for k in numeric:
            if k in p and not isinstance(p[k], (int, float)):
                raise TypeError(f"{k} must be a number")

        for k in ("phrase_beats", "columns"):
            if k in p and not isinstance(p[k], (int, float)):
                raise TypeError(f"{k} must be a number")

        if float(p["bpm"]) <= 0:
            raise ValueError("bpm must be > 0")
        if float(p["master"]) < 0:
            raise ValueError("master must be >= 0")

    # ----------------------------
    # Timing / beat logic
    # ----------------------------
    def _time_seconds(self) -> float:
        # fps None means “run as fast as possible”; still map frames to ~60fps timebase for consistency
        base = (self.t / 60.0) if (self.fps is None) else (self.t / float(self.fps))
        return max(0.0, base + self.sync_offset)

    def _beat_state(self, t: float):
        b = t / self.beat_period
        beat_index = int(math.floor(b))
        phase = b - beat_index  # 0..1
        # distance to nearest beat edge
        dist = min(phase, 1.0 - phase)
        # sharper pulse than before (more “snap”)
        pulse = float(_gauss(np.array([dist], dtype=np.float32), sigma=0.045)[0])
        return beat_index, phase, dist, pulse

    def _new_beat(self, beat_index: int) -> bool:
        if beat_index != self._last_beat_index:
            self._last_beat_index = beat_index
            return True
        return False

    def _imperial_accents(self, beat_index: int):
        # Imperial March feel: strong on 1 & 3 of 4/4, medium on 2 & 4.
        beat_in_bar = beat_index % 4  # 0,1,2,3
        strong = beat_in_bar in (0, 2)
        medium = beat_in_bar in (1, 3)
        # phrase boundary emphasis (every N beats)
        phrase_hit = (beat_index % self.phrase_beats) == 0
        return strong, medium, phrase_hit, beat_in_bar

    # ----------------------------
    # Event spawns (vectorized append)
    # ----------------------------
    def _spawn_slash(self, beat_index: int, strong: bool):
        # Golden-ratio rotate around the tree so it feels “intentional”
        theta = (beat_index * 0.61803398875) % 1.0
        ang = theta * 2.0 * math.pi

        # Tilt variation, but constrained so it still reads like a “saber plane”
        tilt = 0.40 + 0.22 * math.sin(beat_index * 0.33) + (0.10 if strong else 0.0)

        n = np.array([math.cos(ang), tilt, math.sin(ang)], dtype=np.float32)
        n = _unit(n)

        speed = 2.55 if strong else 2.20
        width = 0.074 if strong else 0.060
        life = 0.24 if strong else 0.19
        d0 = 0.98  # start outside and slice inward

        col = self.WHITE if strong else (0.80 * self.WHITE + 0.20 * self.RED)

        self.slash_n = np.vstack([self.slash_n, n[None, :]])
        self.slash_speed = np.concatenate([self.slash_speed, np.array([speed], dtype=np.float32)])
        self.slash_width = np.concatenate([self.slash_width, np.array([width], dtype=np.float32)])
        self.slash_age = np.concatenate([self.slash_age, np.array([0.0], dtype=np.float32)])
        self.slash_life = np.concatenate([self.slash_life, np.array([life], dtype=np.float32)])
        self.slash_d0 = np.concatenate([self.slash_d0, np.array([d0], dtype=np.float32)])
        self.slash_color = np.vstack([self.slash_color, col[None, :]])

    def _spawn_burst(self, red: bool, strong: bool):
        idx = int(self._burst_points[self._burst_cursor % len(self._burst_points)])
        self._burst_cursor += 1

        center = self.P[idx].copy()
        radius = 0.045 if strong else 0.040
        speed = 1.25 if strong else 1.10
        width = 0.085 if strong else 0.075
        life = 0.42 if strong else 0.35
        col = self.RED if red else self.WHITE

        self.burst_center = np.vstack([self.burst_center, center[None, :]])
        self.burst_radius = np.concatenate([self.burst_radius, np.array([radius], dtype=np.float32)])
        self.burst_speed = np.concatenate([self.burst_speed, np.array([speed], dtype=np.float32)])
        self.burst_width = np.concatenate([self.burst_width, np.array([width], dtype=np.float32)])
        self.burst_age = np.concatenate([self.burst_age, np.array([0.0], dtype=np.float32)])
        self.burst_life = np.concatenate([self.burst_life, np.array([life], dtype=np.float32)])
        self.burst_color = np.vstack([self.burst_color, col[None, :]])

    def _trim_events(self):
        if self.slash_age.size:
            keep = self.slash_age < self.slash_life
            if not np.all(keep):
                self.slash_n = self.slash_n[keep]
                self.slash_speed = self.slash_speed[keep]
                self.slash_width = self.slash_width[keep]
                self.slash_age = self.slash_age[keep]
                self.slash_life = self.slash_life[keep]
                self.slash_d0 = self.slash_d0[keep]
                self.slash_color = self.slash_color[keep]

        if self.burst_age.size:
            keep = self.burst_age < self.burst_life
            if not np.all(keep):
                self.burst_center = self.burst_center[keep]
                self.burst_radius = self.burst_radius[keep]
                self.burst_speed = self.burst_speed[keep]
                self.burst_width = self.burst_width[keep]
                self.burst_age = self.burst_age[keep]
                self.burst_life = self.burst_life[keep]
                self.burst_color = self.burst_color[keep]

    def _apply_events(self, rgb: np.ndarray, dt: float):
        # Advance ages
        if self.slash_age.size:
            self.slash_age += dt

        if self.burst_age.size:
            self.burst_age += dt

        # Trim expired first (keeps matrices small)
        self._trim_events()

        P = self.P
        N = P.shape[0]

        # ----------------------------
        # Slashes (vectorized)
        # ----------------------------
        if self.slash_age.size:
            # d(t) for each slash
            d = self.slash_d0 - self.slash_speed * self.slash_age  # (K,)

            # proj = P @ n.T  -> (N,K)
            proj = P @ self.slash_n.T  # (N,K)
            dist = np.abs(proj - d[None, :])  # (N,K)

            core = _gauss(dist, sigma=self.slash_width[None, :])  # (N,K)
            # decay 0..1
            decay = _clamp01(1.0 - (self.slash_age / (self.slash_life + 1e-12)))  # (K,)

            # shape/exponent to get a “blade” core + bright edge
            intensity = (core ** 1.45) * (1.35 * decay[None, :])  # (N,K)

            # add: (N,K) @ (K,3) -> (N,3)
            rgb += intensity @ self.slash_color

        # ----------------------------
        # Bursts (vectorized, fast distance via dot products)
        # ----------------------------
        if self.burst_age.size:
            rad = self.burst_radius + self.burst_speed * self.burst_age  # (K,)
            C = self.burst_center  # (K,3)

            # ||P - C|| = sqrt(||P||^2 + ||C||^2 - 2 P·C)
            C_norm2 = np.sum(C * C, axis=1).astype(np.float32)  # (K,)
            dot = P @ C.T  # (N,K)
            d2 = self.P_norm2[:, None] + C_norm2[None, :] - 2.0 * dot
            d = np.sqrt(np.maximum(d2, 0.0))  # (N,K)

            shell = np.abs(d - rad[None, :])  # (N,K)
            ring = _gauss(shell, sigma=self.burst_width[None, :])  # (N,K)

            decay = _clamp01(1.0 - (self.burst_age / (self.burst_life + 1e-12)))  # (K,)
            intensity = (ring ** 1.25) * (1.05 * decay[None, :])  # (N,K)
            rgb += intensity @ self.burst_color

        # Hard cap (keeps things sane if someone cranks master)
        np.clip(rgb, 0.0, 255.0, out=rgb)

    # ----------------------------
    # Core render
    # ----------------------------
    def renderNextFrame(self):
        t = self._time_seconds()
        dt = (1.0 / float(self.fps)) if self.fps else (1.0 / 60.0)

        # Phase boundaries
        p1_end = self.intro_black
        p2_end = p1_end + self.p2
        p3_end = p2_end + self.p3
        p4_end = p3_end + self.p4
        # Phase 5 runs indefinitely

        rgb = np.zeros((len(self.frameBuf), 3), dtype=np.float32)

        beat_index, beat_phase, beat_dist, beat_pulse = self._beat_state(t)
        new_beat = self._new_beat(beat_index)
        strong, medium, phrase_hit, beat_in_bar = self._imperial_accents(beat_index)

        # Strong “military snap” envelope for hits
        hit = (beat_pulse ** 3.6)
        hit_strong = hit * (1.55 if strong else 1.00)
        hit_phrase = hit * (2.15 if phrase_hit else 1.00)

        # A slow phrase LFO for bigger motion
        phrase_phase = (beat_index % self.phrase_beats + beat_phase) / float(self.phrase_beats)  # 0..1
        phrase_sweep = math.sin(2.0 * math.pi * phrase_phase)

        # ----------------------------
        # PHASE 1: pure black tension
        # ----------------------------
        if t < p1_end:
            # Optional: tiny imperceptible deep-red breath at base (keeps “life” without ruining black)
            # Left intentionally near-zero.
            pass

        # ----------------------------
        # PHASE 2: Imperial stomps (1 & 3 dominate)
        # ----------------------------
        elif t < p2_end:
            # More “boot” at the base; strong hits shove higher
            base_weight = (1.0 - _smoothstep01((self.h - 0.06) / 0.68))
            lift = 0.20 + (0.35 if strong else 0.15)
            stomp_mask = _clamp01(base_weight + lift * (1.0 - self.r))

            # red stomp
            stomp = hit_strong * self.stomp_strength
            rgb += (stomp * stomp_mask)[:, None] * self.RED

            # white snap on strong beats, especially 1 & 3
            snap = (hit_phrase ** 1.20) * (1.05 if strong else 0.55)
            rgb += snap * (0.40 + 0.60 * (1.0 - self.r))[:, None] * self.WHITE

            # phrase “command” sweep: diagonal wipe to announce transitions
            wipe_center = _wrap01(0.50 + 0.18 * phrase_sweep)
            band = np.abs(_wrap01(self.a - wipe_center + 0.5) - 0.5)
            wipe = _gauss(band, sigma=0.06) * (0.55 if phrase_hit else 0.15)
            rgb += wipe[:, None] * self.WHITE * (0.15 + 0.85 * self.mid_mask.astype(np.float32))[:, None]

        # ----------------------------
        # PHASE 3: Marching columns (lockstep)
        # ----------------------------
        elif t < p3_end:
            local = t - p2_end
            b = local / self.beat_period
            b_idx = int(math.floor(b))
            ph = b - b_idx

            # Column gates: crisp, alternating blocks
            cols = self.columns
            sector = (self.a * cols) % 1.0
            bar = (sector < 0.20).astype(np.float32)

            sector2 = ((self.a + (0.5 / cols)) * cols) % 1.0
            bar2 = (sector2 < 0.20).astype(np.float32)

            alt = 1.0 if (b_idx % 2 == 0) else 0.0
            bars = bar * alt + bar2 * (1.0 - alt)

            # Lockstep window: on early in the beat, off late (military step)
            on_window = 1.0 if ph < (0.42 if (b_idx % 4 == 0) else 0.46) else 0.0
            bars *= on_window

            # Height stepping (like ranks)
            step = (b_idx % 7) / 7.0
            height_gate = (self.h >= (step - 0.10)).astype(np.float32)

            # Color alternation: red dominates, white punctuates
            col = self.RED if (b_idx % 4 in (0, 2)) else self.WHITE
            amp = 1.25 if (b_idx % 4 in (0, 2)) else 1.05

            rgb += (bars * height_gate * amp)[:, None] * col

            # Core authoritarian glow (kept dark)
            core = ((1.0 - self.r) ** 2.6) * (0.45 + 0.15 * (1.0 - self.h))
            rgb += core[:, None] * self.BLACK_RED

            # Phrase boundary “banner” sweep
            if phrase_hit:
                sweep = _wrap01(0.25 + 0.12 * b_idx)
                band = np.abs(_wrap01(self.a - sweep + 0.5) - 0.5)
                banner = _gauss(band, sigma=0.05) * 0.95
                rgb += banner[:, None] * self.WHITE * (0.25 + 0.75 * (1.0 - self.r))[:, None]

            # Strong beat crack
            if (b_idx % 4) in (0, 2):
                crack = (hit_phrase ** 1.05) * 0.95
                rgb += crack * self.WHITE

        # ----------------------------
        # PHASE 4: Saber chaos (accents spawn slashes + bursts)
        # ----------------------------
        elif t < p4_end:
            local = t - p3_end

            if new_beat:
                # Saber cadence: strong beats spawn big slash + burst
                if strong:
                    self._spawn_slash(beat_index, strong=True)
                    self._spawn_burst(red=True, strong=True)

                    # Occasional double-hit on phrase boundaries
                    if phrase_hit and (self.rng.random() < 0.60):
                        self._spawn_slash(beat_index + 1, strong=True)
                elif medium:
                    # medium beat: lighter slash
                    if self.rng.random() < 0.85:
                        self._spawn_slash(beat_index, strong=False)
                    if self.rng.random() < (0.35 * self.chaos_bursts):
                        self._spawn_burst(red=True, strong=False)
                else:
                    # off-beat chaos is intentionally rare
                    if self.rng.random() < (0.22 * self.chaos_bursts):
                        self._spawn_burst(red=False, strong=False)

            # Deep red bed that breathes with the march
            bed = (beat_pulse ** 2.9) * 0.85
            rgb += bed * self.BLACK_RED

            # Helix energy (stronger, cleaner)
            turns = 3.85
            travel = 0.60 * self.saber_rate
            ph = _wrap01(self.a + turns * self.h - travel * local)
            helix = (ph < 0.095).astype(np.float32)
            flick = 0.55 + 0.45 * (beat_pulse ** 1.35)
            rgb += (helix * flick * 1.22)[:, None] * self.RED

            # Apply slashes and bursts (vectorized)
            self._apply_events(rgb, dt)

            # Outer rim “spark discipline” on strong hits
            if strong:
                speck = (hit_phrase ** 1.10) * 1.10
                outer = (self.r > 0.72).astype(np.float32)
                salt = (((self.a * 131.0 + self.h * 79.0 + beat_index * 0.17) % 1.0) < 0.04).astype(np.float32)
                rgb += (outer * salt * speck)[:, None] * self.WHITE

            # Phrase-level big diagonal sweep (dramatic motion)
            if phrase_hit:
                sweep = _wrap01(0.52 + 0.16 * phrase_sweep + 0.11 * local)
                band = np.abs(_wrap01(self.a - sweep + 0.5) - 0.5)
                wipe = _gauss(band, sigma=0.055) * (0.85 + 0.25 * beat_pulse)
                rgb += wipe[:, None] * self.WHITE * (0.10 + 0.90 * self.mid_mask.astype(np.float32))[:, None]

        # ----------------------------
        # PHASE 5: Domination freeze (final authoritarian tableau)
        # ----------------------------
        else:
            local = t - p4_end

            if not self._did_finale_entry:
                # Single massive “order” hit on entry
                self._did_finale_entry = True
                for k in range(3):
                    self._spawn_burst(red=(k % 2 == 0), strong=True)
                self._spawn_slash(beat_index, strong=True)

            # Brutal entry flash (very short)
            flash = float(_gauss(np.array([local], dtype=np.float32), sigma=0.10)[0]) * 1.65 if local < 0.55 else 0.0
            rgb += flash * self.WHITE

            # Dark red core + downward oppression gradient
            core = (1.0 - self.r) ** 2.2
            grad = 0.75 + 0.25 * (1.0 - self.h)
            rgb += (core * grad * 1.15)[:, None] * self.DEEP_RED

            # White crown star (top)
            rgb[self.top_mask] += 1.55 * self.WHITE

            # Aggressive strobe on strong beats, but controlled so it doesn’t wash out the whole tree
            strobe = (hit ** 1.10) * (0.95 if strong else 0.35)
            rgb += strobe * (0.25 + 0.75 * (1.0 - self.r))[:, None] * self.WHITE

            # Apply leftover events for continued motion (keeps it “alive” while visually frozen)
            self._apply_events(rgb, dt)

            # Deepen blacks over time, preserve the crown
            if local > 1.4:
                rgb *= 0.70
                rgb[self.top_mask] += 1.15 * self.WHITE

        # Master and clamp
        rgb *= self.master
        np.clip(rgb, 0.0, 255.0, out=rgb)

        self.frameBuf[:] = rgb.astype(np.uint8)
        self.t += 1
