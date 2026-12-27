"""Draw what the agent sees and decides."""

from __future__ import annotations

import cv2
import numpy as np

from src.perception.distance import CameraGeometry
from src.planning.agent import Command, Debug

# BGR
_STATE = {"CRUISE": (80, 170, 60), "FOLLOW": (200, 130, 40), "STOP": (30, 140, 240),
          "EMERGENCY_BRAKE": (40, 40, 220)}
_BOX = {"vehicle": (224, 125, 37), "pedestrian": (48, 114, 244), "light_red": (50, 50, 230),
        "light_yellow": (0, 200, 240), "light_green": (90, 200, 60)}
SCALE = 2


def _text(image, text, x, y, size=0.55, back=None, thick=1):
    if back is not None:
        (w, h), low = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        cv2.rectangle(image, (int(x) - 2, int(y) - h - 3), (int(x) + w + 2, int(y) + low), back, -1)
    cv2.putText(image, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255),
                thick, cv2.LINE_AA)


def draw(image: np.ndarray, debug: Debug, command: Command, speed: float, camera: CameraGeometry,
         note: str = "") -> np.ndarray:
    tinted = image.copy()
    tinted[debug.mask] = (0.6 * tinted[debug.mask] + 0.4 * np.array([148, 184, 0])).astype(np.uint8)
    view = cv2.resize(tinted, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)

    lead_box = next((t.last.box for t in debug.tracks if t.id == debug.lead_id), None)
    for d, distance in zip(debug.detections, debug.distances):
        x1, y1, x2, y2 = (int(v * SCALE) for v in d.box)
        cv2.rectangle(view, (x1, y1), (x2, y2), _BOX[d.name], 4 if d.box == lead_box else 2)
        where = f" {distance:.0f} m" if np.isfinite(distance) else ""
        _text(view, d.name.replace("light_", "") + where, x1, max(62, y1 - 6), 0.5, (60, 60, 60))

    forward, right = debug.target
    z = forward - camera.forward_m
    if z > 1.0:
        u = camera.width / 2 + camera.focal * right / z
        v = camera.height / 2 + camera.focal * camera.height_m / z
        cv2.circle(view, (int(u * SCALE), int(v * SCALE)), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(view, (int(u * SCALE), int(v * SCALE)), 6, (148, 184, 0), -1, cv2.LINE_AA)

    state = debug.decision.state.value
    cv2.rectangle(view, (0, 0), (view.shape[1], 44), (25, 25, 25), -1)
    cv2.rectangle(view, (0, 0), (270, 44), _STATE[state], -1)
    _text(view, state.replace("_", " "), 12, 30, 0.8, thick=2)
    lead = "-" if debug.lead is None else f"{max(debug.lead.gap_m, 0):.1f} m"
    _text(view, f"{speed * 3.6:4.0f} km/h  target {debug.decision.target_mps * 3.6:3.0f}   "
                f"light: {debug.colour or '-'}   ahead: {lead}   steering by: {debug.steer_source}",
          286, 29)
    bottom = view.shape[0]
    cv2.rectangle(view, (0, bottom - 36), (view.shape[1], bottom), (25, 25, 25), -1)
    _text(view, f"steer {command.steer:+.2f}  throttle {command.throttle:.2f}  "
                f"brake {command.brake:.2f}   {note}", 12, bottom - 12)
    return view
