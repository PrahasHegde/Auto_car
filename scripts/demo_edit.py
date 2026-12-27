"""Demo video, step 3: add the overlay, captions, diagram and results, and join everything."""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
from pathlib import Path

from _bootstrap import ROOT

from demo_render import RATE, SIZE, video_writer

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = SIZE
INK, SOFT, BACK = (255, 255, 255), (190, 198, 208), (16, 20, 27)
TEAL, BLUE, ORANGE, RED, GREEN, YELLOW = ((0, 184, 148), (64, 150, 255), (244, 114, 48),
                                          (226, 52, 52), (62, 186, 90), (240, 190, 0))
BOX = {"vehicle": BLUE, "pedestrian": ORANGE, "light_red": RED, "light_yellow": YELLOW,
       "light_green": GREEN}
STATE = {"CRUISE": GREEN, "FOLLOW": BLUE, "STOP": ORANGE, "EMERGENCY_BRAKE": RED}
NOTE = "CARLA simulator. Replayed in HD: the car itself drove from 640x360 pictures."
_fonts: dict = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    return _fonts[key]


def chip(d: ImageDraw.ImageDraw, x: float, y: float, text: str, size: int, fill, bold=True,
         pad: int = 12) -> float:
    """Text on a rounded coloured plate. Returns the right edge."""
    f = font(size, bold)
    width = d.textlength(text, font=f)
    d.rounded_rectangle((x, y, x + width + 2 * pad, y + size * 1.35 + pad * 0.7), pad * 0.8, fill=fill)
    d.text((x + pad, y + pad * 0.15), text, font=f, fill=INK)
    return x + width + 2 * pad


def overlay(picture: np.ndarray, f: dict) -> Image.Image:
    """Draw what the car saw (saved at 640x360) on the sharp picture."""
    scale = W / 640
    mask = np.unpackbits(f["mask"])[:640 * 360].reshape(360, 640).astype(np.float32)
    soft = cv2.GaussianBlur(cv2.resize(mask, SIZE, interpolation=cv2.INTER_CUBIC), (0, 0), 4)
    alpha = np.clip((soft - 0.4) * 5, 0, 1)[..., None] * 0.38
    view = (picture * (1 - alpha) + np.array(TEAL[::-1]) * alpha).astype(np.uint8)
    image = Image.fromarray(view[:, :, ::-1])
    d = ImageDraw.Draw(image, "RGBA")
    for name, box, distance in f["boxes"]:
        x1, y1, x2, y2 = (v * scale for v in box)
        lead = box == f["lead_box"]
        d.rounded_rectangle((x1, y1, x2, y2), 6, outline=BOX[name], width=8 if lead else 4)
        if y2 - y1 > 45:
            text = name.replace("light_", "") + (f"  {distance:.0f} m" if np.isfinite(distance) else "")
            chip(d, min(max(x1, 0), W - 260), max(y1 - 42, 4), text, 24, (*BOX[name], 235), pad=8)
    return image


def hud(image: Image.Image, f: dict, title: str, detail: str, speed_up: int) -> None:
    d = ImageDraw.Draw(image, "RGBA")
    d.rectangle((0, H - 150, W, H), fill=(*BACK, 225))
    right = chip(d, 40, H - 128, f["state"].replace("_", " "), 40, STATE[f["state"]])
    text = f"{f['speed'] * 3.6:.0f} km/h"
    if f["light"]:
        text += f"     light: {f['light']}"
    if f["lead_m"] is not None:
        text += f"     ahead: {max(f['lead_m'], 0):.0f} m"
    d.text((right + 34, H - 125), text, font=font(38), fill=INK)
    d.text((40, H - 50), NOTE, font=font(24), fill=SOFT)
    width = max(d.textlength(title, font=font(50, True)), d.textlength(detail, font=font(32)))
    d.rounded_rectangle((40, 36, 40 + width + 56, 170), 16, fill=(*BACK, 215))
    d.text((68, 42), title, font=font(50, True), fill=INK)
    d.text((68, 112), detail, font=font(32), fill=SOFT)
    if speed_up > 1:
        chip(d, W - 130, H - 128, f"{speed_up}x", 40, (90, 98, 110))


def clip(folder: Path, scene: str, view: str):
    """Frames of a filmed scene, as {saved frame number: picture} in order."""
    video = cv2.VideoCapture(str(folder / f"{scene}_{view}.mp4"))
    for number in pickle.loads((folder / f"{scene}_index.pkl").read_bytes()):
        ok, picture = video.read()
        if not ok:
            return
        yield number, picture


def drive_shot(write, folder: Path, scene: str, start: float, end: float, title: str, detail: str,
               fast: tuple[float, float, int] | None = None, inset: bool = True) -> None:
    """Front view with overlay. `fast` is (from, to, factor) in seconds of the drive."""
    frames = pickle.loads((folder / f"{scene}.pkl").read_bytes())["frames"]
    small = (480, 270)
    behind = clip(folder, scene, "chase") if inset else None
    for number, picture in clip(folder, scene, "front"):
        back = next(behind)[1] if inset else None
        now = number / RATE
        if not start <= now < end:
            continue
        speed_up = fast[2] if fast and fast[0] <= now < fast[1] else 1
        if number % speed_up:
            continue
        image = overlay(picture, frames[number])
        if inset:
            x, y = 44, 196  # not on the right, where the traffic lights are
            view = cv2.resize(back, small, interpolation=cv2.INTER_AREA)[:, :, ::-1]
            ImageDraw.Draw(image).rounded_rectangle((x - 4, y - 4, x + small[0] + 4, y + small[1] + 4),
                                                    8, fill=INK)
            image.paste(Image.fromarray(view), (x, y))
        hud(image, frames[number], title, detail, speed_up)
        write(image)


def title_shot(write, folder: Path, scene: str, start: float, seconds: float) -> None:
    for number, picture in clip(folder, scene, "front"):
        t = number / RATE - start
        if not 0 <= t < seconds:
            continue
        image = Image.fromarray(picture[:, :, ::-1])
        shade = np.clip(np.linspace(-1.1, 1.9, H), 0, 1)[:, None] * 225  # dark at the bottom
        dark = Image.new("RGB", SIZE, BACK)
        image = Image.composite(dark, image, Image.fromarray(np.tile(shade, (1, W)).astype(np.uint8)))
        d = ImageDraw.Draw(image)
        d.text((80, 790), "This car drives itself with one camera", font=font(84, True), fill=INK)
        d.text((84, 910), "Lanes, traffic lights, cars and pedestrians. In the CARLA simulator.",
               font=font(42), fill=SOFT)
        write(image)


def card() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", SIZE, BACK)
    return image, ImageDraw.Draw(image)


def diagram_shot(write, seconds: float) -> None:
    columns = [
        [("Camera", "640x360, 20 Hz", SOFT)],
        [("Lane network", "LR-ASPP", TEAL), ("Object detector", "YOLO11n", BLUE)],
        [("Lane centre", "in metres", TEAL), ("Distance", "and tracking", BLUE)],
        [("Decision", "cruise, follow,\nstop, brake", ORANGE)],
        [("Control", "steering\nand pedals", GREEN)]]
    width, height, step = 300, 190, 365
    total = round(seconds * RATE)
    def centre(column: int, row: int) -> tuple[int, int]:
        many = len(columns[column])
        return 80 + step * column + width // 2, 560 + (0 if many == 1 else (-150, 150)[row])
    for i in range(total):
        image, d = card()
        d.text((80, 90), "How it works", font=font(76, True), fill=INK)
        d.text((82, 200), "Trained in one town, tested in another", font=font(40), fill=SOFT)
        shown = min(len(columns), 1 + int(i / total * 7))
        for c in range(1, shown):
            for a in range(len(columns[c - 1])):
                for b in range(len(columns[c])):
                    if len(columns[c - 1]) == len(columns[c]) == 2 and a != b:
                        continue
                    (x1, y1), (x2, y2) = centre(c - 1, a), centre(c, b)
                    d.line((x1 + width // 2, y1, x2 - width // 2, y2), fill=SOFT, width=4)
        for c in range(shown):
            for r, (name, detail, colour) in enumerate(columns[c]):
                x, y = centre(c, r)
                d.rounded_rectangle((x - width // 2, y - height // 2, x + width // 2, y + height // 2),
                                    18, fill=(30, 37, 48), outline=colour, width=5)
                d.text((x, y - 48), name, font=font(36, True), fill=INK, anchor="mm")
                d.multiline_text((x, y + 30), detail, font=font(30), fill=SOFT, anchor="mm",
                                 align="center")
        d.text((80, 940), "Route, own position and speed come from the simulator.",
               font=font(32), fill=SOFT)
        write(image)


def results_shot(write, seconds: float) -> None:
    old, new = (json.loads((ROOT / "docs/results" / name).read_text(encoding="utf-8"))["all"]
                for name in ("evaluation.json", "v2/evaluation.json"))
    kinds = new["collisions_by_kind"]
    tiles = [(f"{new['completed']} of {new['runs']}", "routes completed", GREEN,
              f"{old['completed']} of {old['runs']}"),
             (f"{new['clean']} of {new['runs']}", "with no collision or\nred-light violation", GREEN,
              f"{old['clean']} of {old['runs']}"),
             (str(new["collisions"]), f"collisions in {new['km']:.0f} km\n({kinds['vehicle']} vehicles, "
              f"{kinds['walker']} pedestrian)", RED, f"{old['collisions']} in {old['km']:.0f} km"),
             (f"{new['red_violations']} of {new['red_lights_met']}", "red lights passed", ORANGE,
              f"{old['red_violations']} of {old['red_lights_met']}")]
    for _ in range(round(seconds * RATE)):
        image, d = card()
        d.text((80, 90), "The final test", font=font(76, True), fill=INK)
        d.text((82, 200), "50 routes in a town that it was not trained in: clear, rain and night",
               font=font(40), fill=SOFT)
        for i, (number, text, colour, before) in enumerate(tiles):
            x = 80 + i * 450
            d.rounded_rectangle((x, 350, x + 410, 780), 20, fill=(30, 37, 48))
            d.rectangle((x + 34, 390, x + 104, 398), fill=colour)
            d.text((x + 32, 420), number, font=font(84, True), fill=INK)
            d.multiline_text((x + 34, 555), text, font=font(34), fill=SOFT, spacing=8)
            d.text((x + 34, 700), f"Version 1: {before}", font=font(30), fill=SOFT)
        d.text((80, 860), "The code was frozen before the test, and every run counts.",
               font=font(36), fill=SOFT)
        write(image)


def failures_shot(write, seconds: float) -> None:
    parts = [(859, 60.0, "Waits although the light is green"), (863, 45.0, "Hits a crossing car")]
    videos = []
    for seed, start, _ in parts:
        video = cv2.VideoCapture(f"C:/carla_av/runs/evaluation_v2/seed{seed}/seed{seed}.mp4")
        video.set(cv2.CAP_PROP_POS_FRAMES, round(start * RATE))
        videos.append(video)
    size = (860, 484)
    for _ in range(round(seconds * RATE)):
        image, d = card()
        d.text((80, 90), "It still makes mistakes", font=font(76, True), fill=INK)
        d.text((82, 200), "Original recordings from the test", font=font(40), fill=SOFT)
        for i, (video, (_, _, text)) in enumerate(zip(videos, parts)):
            x = 80 + i * 900
            view = cv2.resize(video.read()[1], size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
            image.paste(Image.fromarray(view), (x, 330))
            d.text((x, 835), text, font=font(42, True), fill=INK)
        write(image)


def end_shot(write, seconds: float) -> None:
    for _ in range(round(seconds * RATE)):
        image, d = card()
        d.text((W // 2, 430), "Camera-based self-driving", font=font(88, True), fill=INK, anchor="mm")
        d.text((W // 2, 550), "Python, PyTorch, OpenCV, CARLA 0.9.16", font=font(44), fill=SOFT,
               anchor="mm")
        d.text((W // 2, 960), "Simulator and 3D assets: CARLA team (assets CC-BY)", font=font(32),
               fill=SOFT, anchor="mm")
        d.text((W // 2, 1010), "The Munich landmarks are simplified copies, added only for this video. "
               "They were not in any test.", font=font(32), fill=SOFT, anchor="mm")
        write(image)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs" / "demo.json")
    parser.add_argument("--folder", type=Path, default=Path(r"C:\carla_av\runs\demo"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    out = ROOT / "video" / "demo.mp4"
    out.parent.mkdir(exist_ok=True)
    writer, count = video_writer(out), [0]

    def write(image: Image.Image) -> None:
        writer.stdin.write(np.asarray(image)[:, :, ::-1].tobytes())
        count[0] += 1

    shots = {"title": lambda s: title_shot(write, args.folder, **s),
             "drive": lambda s: drive_shot(write, args.folder, **s),
             "diagram": lambda s: diagram_shot(write, **s),
             "results": lambda s: results_shot(write, **s),
             "failures": lambda s: failures_shot(write, **s), "end": lambda s: end_shot(write, **s)}
    for shot in plan:
        shot = dict(shot)
        begin, kind = count[0], shot.pop("shot")
        shots[kind](shot)
        print(f"{begin / RATE:5.1f} s  {kind}  {(count[0] - begin) / RATE:.1f} s")
    writer.stdin.close()
    writer.wait()
    print(f"{count[0] / RATE:.1f} s saved in {out}")
    small = out.with_name("demo_small.mp4")  # for uploading
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-c:v", "libx264", "-crf", "24",
                    "-preset", "medium", "-movflags", "+faststart", str(small)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
