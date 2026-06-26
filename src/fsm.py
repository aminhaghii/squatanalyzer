
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RepConfig:
    down_enter_angle: float
    up_enter_angle: float
    hysteresis_deg: float
    min_rep_seconds: float


@dataclass(frozen=True)
class RepResult:
    """Raw bottom-of-rep metrics; depth/form classification happens downstream."""

    rep_id: int
    min_knee_angle: float
    torso_lean_at_bottom: float
    hip_y_at_bottom: float
    knee_y_at_bottom: float
    perspective_reliable_at_bottom: bool
    t_start: float
    t_bottom: float
    t_end: float


class RepCounter:
    def __init__(self, cfg: RepConfig) -> None:
        self._cfg = cfg
        self._state = "up"
        self.rep_count = 0
        self._reset_bottom(
            t=0.0, knee_angle=math.inf, hip_y=math.nan, knee_y=math.nan, torso_lean=math.nan, reliable=False
        )

    def _reset_bottom(
        self, t: float, knee_angle: float, hip_y: float, knee_y: float, torso_lean: float, reliable: bool
    ) -> None:
        self._t_start = t
        self._min_angle = knee_angle
        self._t_bottom = t
        self._hip_y = hip_y
        self._knee_y = knee_y
        self._torso_lean = torso_lean
        self._reliable = reliable

    def update(
        self,
        t: float,
        knee_angle: float,
        hip_y: float,
        knee_y: float,
        torso_lean: float,
        perspective_reliable: bool,
    ) -> RepResult | None:
        if math.isnan(knee_angle):
            return None

        cfg = self._cfg
        if self._state == "up":
            if knee_angle < cfg.down_enter_angle - cfg.hysteresis_deg:
                self._state = "down"
                self._reset_bottom(t, knee_angle, hip_y, knee_y, torso_lean, perspective_reliable)
            return None

        # state == "down": track the deepest point of this rep, capturing the
        # view reliability at the bottom (where depth is actually measured).
        if knee_angle < self._min_angle:
            self._min_angle = knee_angle
            self._t_bottom = t
            self._hip_y, self._knee_y, self._torso_lean = hip_y, knee_y, torso_lean
            self._reliable = perspective_reliable

        if knee_angle > cfg.up_enter_angle + cfg.hysteresis_deg:
            self._state = "up"
            if t - self._t_start < cfg.min_rep_seconds:
                return None  # too fast to be a real rep -> debounced
            self.rep_count += 1
            return RepResult(
                rep_id=self.rep_count,
                min_knee_angle=self._min_angle,
                torso_lean_at_bottom=self._torso_lean,
                hip_y_at_bottom=self._hip_y,
                knee_y_at_bottom=self._knee_y,
                perspective_reliable_at_bottom=self._reliable,
                t_start=self._t_start,
                t_bottom=self._t_bottom,
                t_end=t,
            )
        return None
