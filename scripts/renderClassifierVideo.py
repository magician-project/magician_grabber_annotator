#!/usr/bin/python3
"""
Render a dataset recording to .mp4 with classifier detections drawn on top.

Uses the same pieces as the annotator: loadFrameMosaic() to decode a frame,
convertPolarCVMATToRGB() for the visualization (DoLP, Intensity, ...), and
ClassifierPnm.forward() with the annotator's default settings (majority vote,
step 16, vote neighbourhood 1 / min votes 2, the model's own gate). Only the
marks are drawn here, larger than the annotator's, so they read in a video.

Run with the classifier venv, e.g.:
  /home/ammar/Documents/Programming/Magician/src/python/classifier/venv/bin/python \\
      scripts/renderClassifierVideo.py /media/ammar/games2/Datasets/Magician/FORTH_NEGB_650 \\
      --vis Intensity,DoLP --out negb.mp4
"""

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mga.core.classifier_hub import ClassifierPnm, locate_model, classifier_relative_directory  # noqa: E402
from mga.core.frame_processing import PROCESSOR_WAYS, loadFrameMosaic  # noqa: E402
from mga.core.visualize_data import convertPolarCVMATToRGB  # noqa: E402

DETAG_DISTILLED = "kbachhybpenscjensemaavg1ep_hier_convnext_pico"
QUARANTINE_PX = 32   # as magician_vision_classifier's eval_step_curve.py: tiles this close to a
                     # defect point are neither defect nor clean, so they are not scored


GREEN, RED = (0, 220, 0), (40, 40, 255)   # BGR: true / false positive (and missed defects)


def defect_points(json_path, merges, drops, classes):
    """Annotated defect points of a frame in half-res (debayered) pixels, with the model class
    each maps to, or None when the model has no such class (e.g. dust): such points are not
    scored but still keep nearby tiles out of the FP count, as in eval_step_curve.py."""
    try:
        with open(json_path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return []
    sev, out = d.get("pointSeverities", []), []
    for i, ((x, y), c) in enumerate(zip(d.get("pointClicks", []), d.get("pointClasses", []))):
        if c in ("Clean", "RLClean"):
            continue
        name = "class_" + (c + (sev[i] if i < len(sev) else "")).replace(" ", "")
        name = merges.get(name, name)
        out.append((int(x) // 2, int(y) // 2, name if name in classes and name not in drops else None))
    return out


def match(points, gt, tile):
    """Per detected tile: 'tp' if it contains a scored annotated point, 'near' if it is within
    QUARANTINE_PX of any annotated point (not scored, like the evaluation), else 'fp'.
    Also returns the scored points with no detected tile within QUARANTINE_PX (missed defects):
    the same distance that makes a detection count as correct, so a cross never sits on a
    detection drawn as correct."""
    verdict, hit = [], set()
    for cx, cy in points:
        x0, y0 = cx - tile // 2, cy - tile // 2
        v = "fp"
        for j, (px, py, cls) in enumerate(gt):
            d2 = max(x0 - px, 0, px - (x0 + tile - 1)) ** 2 + max(y0 - py, 0, py - (y0 + tile - 1)) ** 2
            if d2 == 0 and cls is not None:
                v = "tp"
                hit.add(j)
            elif d2 < QUARANTINE_PX ** 2:
                v = "near" if v == "fp" else v
                if cls is not None:
                    hit.add(j)
        verdict.append(v)
    return verdict, [g for j, g in enumerate(gt) if g[2] is not None and j not in hit]


def draw_verdict(img, x, y, s, good):
    """Tick (true positive) or x (false positive) icon, bottom-left corner at (x, y)."""
    if good:
        lines = [((x, y - s // 2), (x + s // 3, y)), ((x + s // 3, y), (x + s, y - s))]
    else:
        lines = [((x, y - s), (x + s, y)), ((x, y), (x + s, y - s))]
    for t, col in ((8, (0, 0, 0)), (3, GREEN if good else RED)):
        for a, b in lines:
            cv2.line(img, a, b, col, t, cv2.LINE_AA)


def draw_stats(width, tp, near, fp, tiles, per_frame):
    """Strip under the video: tiles processed so far and a cumulative TP / near / FP bar."""
    s = np.full((100, width, 3), 32, np.uint8)
    draw_text(s, f"Tiles processed {tiles:,}  ({per_frame:,} per frame)", (14, 34), 0.9)
    parts = [("TP", tp, (90, 200, 90)), ("near defect", near, (160, 160, 160)), ("FP", fp, (70, 70, 235))]
    x = width - 14
    for name, n, c in reversed(parts):   # right-aligned counts, coloured like their bar segment
        t = f"{name} {n:,}"
        x -= cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0]
        draw_text(s, t, (x, 34), 0.9, c)
        x -= 30
    x0, span, total = 14, width - 28, max(tp + near + fp, 1)
    cv2.rectangle(s, (x0, 52), (x0 + span, 86), (70, 70, 70), -1)
    for _, n, c in parts:
        w = round(span * n / total)
        cv2.rectangle(s, (x0, 52), (x0 + w, 86), c, -1)
        x0 += w
    return s


def pretty(cls):
    """class_NegativeDentClassA -> Negative Dent A"""
    name = cls.replace("class_", "").replace("Class", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).strip()


def draw_marks(img, points, colors, style, size, names=None, ok=None):
    """Big detection marks with a dark outline: a cross per tile (annotator look), a filled
    tile region, or one labelled outline per cluster of neighbouring tiles (majority class).
    With `ok` (per point: matches the ground truth), clusters are green with a tick when any
    of their tiles matches and red with an x otherwise, instead of the class colour."""
    if style == "cluster":
        if not points:
            return img
        mask = np.zeros(img.shape[:2], np.uint8)
        for x, y in points:   # tiles one step apart overlap -> one component
            cv2.circle(mask, (x, y), 2 * size, 255, -1)
        _, lab = cv2.connectedComponents(mask)
        comp = [lab[y, x] for x, y in points]
        for k in set(comp):
            idx = [i for i, c in enumerate(comp) if c == k]
            cs = [colors[i] for i in idx]
            c = max(set(cs), key=cs.count)
            label = names[c] if names else None
            if ok is not None:
                good = any(ok[i] for i in idx)
                c = GREEN if good else RED
            cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 0, 0), 9, cv2.LINE_AA)
            cv2.drawContours(img, cnts, -1, c, 4, cv2.LINE_AA)
            if label:
                bx, by, bw, bh = cv2.boundingRect(cnts[0])
                icon = 28 if ok is not None else 0
                tw = icon + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
                x = bx + bw + 6 if bx + bw + 6 + tw < img.shape[1] else bx - 6 - tw
                x, y = max(x, 0), min(by + 24, img.shape[0] - 50)
                if ok is not None:
                    draw_verdict(img, x, y, 20, good)
                draw_text(img, label, (x + icon, y), 0.8, c)
        return img
    if style == "cross":
        for (x, y), c in zip(points, colors):
            for t, col in ((size // 3 + 3, (0, 0, 0)), (size // 3, c)):
                cv2.line(img, (x - size, y), (x + size, y), col, t, cv2.LINE_AA)
                cv2.line(img, (x, y - size), (x, y + size), col, t, cv2.LINE_AA)
        return img
    overlay = img.copy()
    for c in set(colors):
        mask = np.zeros(img.shape[:2], np.uint8)
        for (x, y), cc in zip(points, colors):
            if cc == c:
                cv2.rectangle(mask, (x - size, y - size), (x + size, y + size), 255, -1)
        overlay[mask > 0] = c
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.drawContours(img, cnts, -1, c, 3, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.35, img, 0.65, 0)


def draw_text(img, text, org, scale, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_legend(img, names, colors, scale):
    row = int(38 * scale)
    x0, y0 = 12, 12
    w = int(max(cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for n in names) + row + 30)
    sub = img[y0:y0 + row * len(names) + 12, x0:x0 + w]
    sub[:] = (sub * 0.4).astype(np.uint8)
    for i, (n, c) in enumerate(zip(names, colors)):
        y = y0 + 8 + i * row
        cv2.rectangle(img, (x0 + 8, y), (x0 + 8 + row - 10, y + row - 10), c, -1)
        draw_text(img, n, (x0 + row + 8, y + row - 14), scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="recording directory with colorFrame_0_*.png/.pnm")
    ap.add_argument("--out", help="output .mp4 (default: <dataset>_<vis>.mp4 in the current directory)")
    ap.add_argument("--model", default=DETAG_DISTILLED, help="model name (default: DeTaG distilled)")
    ap.add_argument("--vis", default="DoLP",
                    help="visualization, or comma-separated list rendered side by side: " + ", ".join(PROCESSOR_WAYS))
    ap.add_argument("--marks", choices=["cluster", "cross", "region"], default="cluster")
    ap.add_argument("--mark-size", type=int, default=18, help="half-size of a mark in pixels (frame is 1224 px wide)")
    ap.add_argument("--panels", choices=["all", "last"], default="all",
                    help="draw marks on every panel, or only on the last one (e.g. Intensity,DoLP with marks on DoLP)")
    ap.add_argument("--gate", type=float, help="defect-mass threshold (default: the model's own calibrated gate)")
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--fps", type=float, help="default: frameRate from the dataset's info.json, else 23")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, help="last frame index (exclusive)")
    ap.add_argument("--legend", action="store_true", help="class colour legend in the top-left corner "
                    "(cluster rings are already labelled)")
    args = ap.parse_args()

    ways = [v.strip() for v in args.vis.split(",")]
    for v in ways:
        if v not in PROCESSOR_WAYS:
            ap.error(f"unknown visualization '{v}'")

    frames = sorted(f for f in os.listdir(args.dataset)
                    if f.startswith("colorFrame_0_") and f.endswith((".png", ".pnm")))[args.start:args.end]
    if not frames:
        sys.exit(f"no colorFrame_0_* images in {args.dataset}")

    fps = args.fps
    if fps is None:
        try:
            with open(os.path.join(args.dataset, "info.json")) as f:
                fps = float(json.load(f).get("frameRate", 23))
        except (OSError, ValueError):
            fps = 23.0

    found = locate_model(classifier_relative_directory, args.model)
    if found is None:
        sys.exit(f"model {args.model} not found under {classifier_relative_directory}")
    clf = ClassifierPnm(model_path=found[0], cfg_path=found[1], precache=False)
    clf.step = args.step
    if args.gate is not None:
        clf.maxProbabilityThreshold = args.gate
    colors = [tuple(int(v) for v in c[::-1]) for c in clf.class_colors]  # RGB -> BGR
    clean = [i for i, c in enumerate(clf.classes) if c.lower() in ("class_clean", "clean")]
    legend = [(pretty(c), colors[i]) for i, c in enumerate(clf.classes) if i not in clean]
    merges, drops = clf.cfg.get("class_merges") or {}, set(clf.cfg.get("drop_classes") or [])

    out = args.out or "%s_%s.mp4" % (os.path.basename(os.path.normpath(args.dataset)), "_".join(ways))
    enc = None
    tp = near = fp = tiles = n_gt = n_missed = 0
    prev = None
    for n, fname in enumerate(frames):
        idx = int(re.search(r"(\d+)\.\w+$", fname).group(1))
        if enc is not None and prev is not None and idx > prev + 1:   # missing files: hold, keep timing
            print(f"frames {prev + 1}..{idx - 1} missing, repeating previous frame")
            for _ in range(idx - prev - 1):
                enc.stdin.write(frame.tobytes())
        prev = idx
        imgPNM, imgCV = loadFrameMosaic(os.path.join(args.dataset, fname))
        if imgPNM is None:   # hold the previous frame so the video keeps the recording's timing
            print("unreadable, repeating previous frame:", fname)
            if enc is not None:
                enc.stdin.write(frame.tobytes())
            continue
        with contextlib.redirect_stdout(io.StringIO()):   # both print on every frame
            _, _, resp = clf.forward(imgPNM, majorityVote=True, legend=False, log=False,
                                     erosion_kernel=1, erosion_threshold=2)
            panels = [convertPolarCVMATToRGB(imgCV, way=PROCESSOR_WAYS[v]) for v in ways]
        keep = [i for i, c in enumerate(resp["classIDs"]) if c not in clean]
        pts = [tuple(int(v) for v in resp["points"][i]) for i in keep]
        cols = [colors[resp["classIDs"][i]] for i in keep]
        gt = defect_points(os.path.join(args.dataset, os.path.splitext(fname)[0] + ".json"),
                           merges, drops, clf.classes)
        verdict, missed = match(pts, gt, clf.tile_size)
        tp, near, fp = tp + verdict.count("tp"), near + verdict.count("near"), fp + verdict.count("fp")
        n_gt += sum(g[2] is not None for g in gt)
        n_missed += len(missed)
        h, w = panels[0].shape[:2]
        per_frame = ((h - clf.tile_size) // clf.step + 1) * ((w - clf.tile_size) // clf.step + 1)
        tiles += per_frame
        for k, p in enumerate(panels):
            if args.panels == "all" or k == len(panels) - 1:
                panels[k] = draw_marks(np.ascontiguousarray(p), pts, cols, args.marks, args.mark_size,
                                       {colors[i]: pretty(c) for i, c in enumerate(clf.classes)},
                                       [v != "fp" for v in verdict])
                for x, y, _ in missed:   # a small unlabelled red x on every missed annotated defect
                    draw_verdict(panels[k], x - args.mark_size // 2, y + args.mark_size // 2, args.mark_size, False)
            draw_text(panels[k], ways[k], (12, p.shape[0] - 16), 1.0)
        frame = np.ascontiguousarray(np.hstack(panels))
        if args.legend:
            draw_legend(frame, [l[0] for l in legend], [l[1] for l in legend], 0.8)
        frame = np.vstack([frame, draw_stats(frame.shape[1], tp, near, fp, tiles, per_frame)])
        if enc is None:
            h, w = frame.shape[:2]
            enc = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "18",
                                    "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        enc.stdin.write(frame.tobytes())
        if n % 25 == 0:
            print(f"{n + 1}/{len(frames)} {fname}: {len(pts)} detections")
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"wrote {out}  (tiles {tiles:,}, TP {tp:,}, near {near:,}, FP {fp:,}; "
          f"annotated defects {n_gt:,}, missed {n_missed:,})")


if __name__ == "__main__":
    main()
