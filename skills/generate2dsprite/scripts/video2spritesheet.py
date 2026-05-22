"""Analyze an AI animation video and extract a stable sprite sheet."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


BBOX = tuple[int, int, int, int]
POINT = tuple[float, float]
RGB = tuple[int, int, int]


@dataclass
class Component:
    label: int
    area: int
    bbox: BBOX
    centroid: POINT
    edge_touch: bool


@dataclass
class MaskLayers:
    alpha_mask: np.ndarray
    detail_mask: np.ndarray
    track_mask: np.ndarray
    raw_threshold: int
    detail_threshold: int


@dataclass
class Observation:
    index: int
    time: float
    bbox: BBOX | None
    body_bbox: BBOX | None
    anchor: POINT | None
    raw_anchor: POINT | None
    center: POINT | None
    area: int
    component_count: int
    bound_component_count: int
    sharpness: float
    flow_energy: float
    mask_delta: float
    feature_delta: float
    mask_quality: float
    edge_touch: bool
    feature: np.ndarray
    alpha_mask: np.ndarray
    track_mask: np.ndarray
    detail_mask: np.ndarray
    carved_internal_holes: np.ndarray

    @property
    def valid(self) -> bool:
        return self.bbox is not None and self.anchor is not None and self.area > 0

    @property
    def mask(self) -> np.ndarray:
        return self.track_mask


@dataclass
class AnalysisResult:
    frames: list[np.ndarray]
    fps: float
    bg_color: RGB
    observations: list[Observation]
    motion: np.ndarray
    similarity: np.ndarray
    cycle: dict[str, Any]
    params: dict[str, Any]


def parse_color(value: str) -> RGB | str:
    text = value.strip()
    if text.lower() == "auto":
        return "auto"
    if text.startswith("#"):
        text = text[1:]
    if len(text) != 6:
        raise argparse.ArgumentTypeError("Color must be auto or a 6-digit hex value, for example #00FF00.")
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Color must be auto or a 6-digit hex value.") from exc


def color_to_hex(color: RGB) -> str:
    return f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_video(path: Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0:
        fps = 24.0

    frames: list[np.ndarray] = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
        if max_frames is not None and len(frames) >= max_frames:
            break

    capture.release()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    return frames, fps


def border_pixels(frame: np.ndarray, width: int = 8) -> np.ndarray:
    h, w, _ = frame.shape
    width = max(1, min(width, h // 4, w // 4))
    return np.concatenate(
        [
            frame[:width, :, :].reshape(-1, 3),
            frame[h - width :, :, :].reshape(-1, 3),
            frame[:, :width, :].reshape(-1, 3),
            frame[:, w - width :, :].reshape(-1, 3),
        ],
        axis=0,
    )


def estimate_bg_color(frames: list[np.ndarray], sample_frames: int = 12) -> RGB:
    if len(frames) <= sample_frames:
        indices = range(len(frames))
    else:
        indices = np.linspace(0, len(frames) - 1, sample_frames, dtype=np.int32)
    samples = np.concatenate([border_pixels(frames[int(i)]) for i in indices], axis=0)
    color = np.median(samples.astype(np.float32), axis=0)
    return tuple(int(round(v)) for v in color)  # type: ignore[return-value]


def edge_connected_background(candidate: np.ndarray) -> np.ndarray:
    num_labels, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(candidate, dtype=bool)

    edge_labels = set(int(v) for v in labels[0, :])
    edge_labels.update(int(v) for v in labels[-1, :])
    edge_labels.update(int(v) for v in labels[:, 0])
    edge_labels.update(int(v) for v in labels[:, -1])
    edge_labels.discard(0)
    if not edge_labels:
        return np.zeros_like(candidate, dtype=bool)
    return np.isin(labels, list(edge_labels))


def edge_background_from_distance(dist: np.ndarray, threshold: int, max_threshold: int) -> tuple[np.ndarray, int]:
    local_threshold = min(threshold, max_threshold)
    candidate = dist <= local_threshold
    edge_ratio = float(np.mean(border_pixels(candidate[:, :, None].astype(np.uint8), width=8)))
    while edge_ratio < 0.50 and local_threshold < max_threshold:
        local_threshold = min(max_threshold, local_threshold + 20)
        candidate = dist <= local_threshold
        edge_ratio = float(np.mean(border_pixels(candidate[:, :, None].astype(np.uint8), width=8)))

    return edge_connected_background(candidate), local_threshold


def cleanup_alpha_mask(mask: np.ndarray, morph_kernel: int) -> np.ndarray:
    if morph_kernel <= 1:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    cleaned = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
    return cleaned > 0


def make_track_mask(alpha_mask: np.ndarray, morph_kernel: int) -> np.ndarray:
    if morph_kernel <= 1:
        return alpha_mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    work = alpha_mask.astype(np.uint8) * 255
    work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k)
    return work > 0


def segment_mask_layers(
    frame: np.ndarray,
    bg_color: RGB,
    threshold: int,
    detail_threshold_delta: int,
    morph_kernel: int,
    segmentation_mode: str,
    max_effective_threshold: int,
) -> MaskLayers:
    rgb = frame.astype(np.int32)
    bg = np.asarray(bg_color, dtype=np.int32)
    dist = np.sqrt(np.sum((rgb - bg) ** 2, axis=2))

    edge_bg, raw_threshold = edge_background_from_distance(dist, threshold, max_effective_threshold)
    if segmentation_mode == "legacy":
        strict_chroma_bg = dist <= raw_threshold
        alpha_mask = ~(edge_bg | strict_chroma_bg)
    else:
        alpha_mask = ~edge_bg
    alpha_mask = cleanup_alpha_mask(alpha_mask, morph_kernel)

    detail_threshold = max(1, raw_threshold - max(0, detail_threshold_delta))
    detail_bg = edge_connected_background(dist <= detail_threshold)
    detail_mask = ~detail_bg
    detail_mask = np.logical_or(detail_mask, alpha_mask)

    track_mask = make_track_mask(alpha_mask, morph_kernel)

    return MaskLayers(
        alpha_mask=alpha_mask,
        detail_mask=detail_mask,
        track_mask=track_mask,
        raw_threshold=raw_threshold,
        detail_threshold=detail_threshold,
    )


def smooth_masks(masks: list[np.ndarray]) -> list[np.ndarray]:
    if len(masks) < 3:
        return masks
    result: list[np.ndarray] = []
    for i, mask in enumerate(masks):
        if i == 0 or i == len(masks) - 1:
            result.append(mask)
            continue
        vote = masks[i - 1].astype(np.uint8) + mask.astype(np.uint8) + masks[i + 1].astype(np.uint8)
        # Keep the current frame as authority so fast-moving limbs are not erased.
        result.append(np.logical_or(mask, vote >= 2))
    return result


def components_from_mask(mask: np.ndarray, min_area: int) -> tuple[list[Component], np.ndarray]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    components: list[Component] = []
    for label in range(1, n):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        bbox = (x, y, x + bw, y + bh)
        components.append(
            Component(
                label=label,
                area=area,
                bbox=bbox,
                centroid=(float(centroids[label][0]), float(centroids[label][1])),
                edge_touch=x <= 0 or y <= 0 or x + bw >= w or y + bh >= h,
            )
        )
    components.sort(key=lambda item: item.area, reverse=True)
    return components, labels


def bbox_iou(a: BBOX, b: BBOX) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)


def bbox_gap(a: BBOX, b: BBOX) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    dx = max(bx0 - ax1, ax0 - bx1, 0)
    dy = max(by0 - ay1, ay0 - by1, 0)
    return math.hypot(dx, dy)


def bbox_center(bbox: BBOX) -> POINT:
    x0, y0, x1, y1 = bbox
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def bbox_union(boxes: list[BBOX]) -> BBOX | None:
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def bbox_area(bbox: BBOX | None) -> int:
    if bbox is None:
        return 0
    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0)


def choose_primary_component(components: list[Component], previous: Component | None, frame_shape: tuple[int, int]) -> Component | None:
    if not components:
        return None
    if previous is None:
        h, w = frame_shape
        cx, cy = w * 0.5, h * 0.5
        diag = math.hypot(w, h)
        return max(
            components,
            key=lambda item: item.area - 0.10 * item.area * (math.hypot(item.centroid[0] - cx, item.centroid[1] - cy) / diag),
        )

    h, w = frame_shape
    diag = max(1.0, math.hypot(w, h))
    best: tuple[float, Component] | None = None
    for component in components:
        iou = bbox_iou(component.bbox, previous.bbox)
        distance = math.hypot(component.centroid[0] - previous.centroid[0], component.centroid[1] - previous.centroid[1]) / diag
        area_ratio = min(component.area, previous.area) / max(component.area, previous.area, 1)
        area_weight = component.area / max(previous.area, 1)
        score = 2.2 * iou + 1.0 * area_ratio + 0.7 * (1.0 / (1.0 + distance * 12.0)) + 0.08 * min(area_weight, 3.0)
        if best is None or score > best[0]:
            best = (score, component)
    return best[1] if best else components[0]


def bind_components(components: list[Component], primary: Component | None, labels: np.ndarray, attach_distance: float) -> tuple[np.ndarray, list[Component]]:
    if primary is None:
        return np.zeros(labels.shape, dtype=bool), []

    px0, py0, px1, py1 = primary.bbox
    primary_h = max(1, py1 - py0)
    primary_w = max(1, px1 - px0)
    max_gap = max(attach_distance, 0.42 * max(primary_h, primary_w))
    bound: list[Component] = []
    for component in components:
        if component.label == primary.label:
            bound.append(component)
            continue
        area_ratio = component.area / max(primary.area, 1)
        gap = bbox_gap(component.bbox, primary.bbox)
        # Keep visible accessories such as halo, small hands, hair tips, or close weapons.
        if gap <= max_gap and area_ratio >= 0.006 and not component.edge_touch:
            bound.append(component)

    label_values = [item.label for item in bound]
    actor_mask = np.isin(labels, label_values) if label_values else np.zeros(labels.shape, dtype=bool)
    return actor_mask, bound


def mask_bbox(mask: np.ndarray) -> BBOX | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def key_dominance_mask(frame: np.ndarray, bg: np.ndarray, margin: float = 8.0) -> np.ndarray:
    dominant = int(np.argmax(bg))
    others = [channel for channel in range(3) if channel != dominant]
    if float(bg[dominant] - max(bg[others[0]], bg[others[1]])) < margin:
        return np.ones(frame.shape[:2], dtype=bool)
    work = frame.astype(np.float32)
    return (work[:, :, dominant] >= work[:, :, others[0]] + margin) & (
        work[:, :, dominant] >= work[:, :, others[1]] + margin
    )


def remove_actor_background_leaks(frame: np.ndarray, actor_mask: np.ndarray, bg_color: RGB, threshold: int) -> np.ndarray:
    bbox = mask_bbox(actor_mask)
    if bbox is None:
        return actor_mask
    x0, y0, x1, y1 = bbox
    crop = frame[y0:y1, x0:x1]
    crop_mask = actor_mask[y0:y1, x0:x1]
    if crop.size == 0 or not np.any(crop_mask):
        return actor_mask

    bg = np.asarray(bg_color, dtype=np.float32)
    dist = np.linalg.norm(crop.astype(np.float32) - bg[None, None, :], axis=2)
    confident_bg = (dist <= max(12.0, threshold * 0.50)) & key_dominance_mask(crop, bg)
    leak = edge_connected_background(confident_bg) & crop_mask
    if not np.any(leak):
        return actor_mask

    refined = actor_mask.copy()
    refined_crop = refined[y0:y1, x0:x1]
    refined_crop[leak] = False
    return refined


def internal_bg_candidate_masks(
    frame: np.ndarray,
    bg_color: RGB,
    threshold: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    bg = np.asarray(bg_color, dtype=np.float32)
    dist = np.linalg.norm(frame.astype(np.float32) - bg[None, None, :], axis=2)
    dominance_margin = 5.0 if mode == "aggressive" else 8.0
    dominance = key_dominance_mask(frame, bg, margin=dominance_margin)

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_strength = cv2.GaussianBlur(cv2.magnitude(grad_x, grad_y), (3, 3), 0)
    texture_limit = 30.0 if mode == "aggressive" else 22.0
    low_texture = edge_strength <= texture_limit

    seed_threshold = max(8.0, float(threshold))
    grow_threshold = seed_threshold * (1.45 if mode == "aggressive" else 1.22)
    seed = (dist <= seed_threshold) & dominance & low_texture
    grow = (dist <= grow_threshold) & dominance
    return seed, grow


def carve_internal_bg_holes(
    frame: np.ndarray,
    actor_mask: np.ndarray,
    bg_color: RGB,
    threshold: int,
    mode: str,
    min_area: int,
    max_area_ratio: float,
) -> np.ndarray:
    holes = np.zeros(actor_mask.shape, dtype=bool)
    if mode == "off" or not np.any(actor_mask):
        return holes

    bbox = mask_bbox(actor_mask)
    if bbox is None:
        return holes
    x0, y0, x1, y1 = bbox
    crop_frame = frame[y0:y1, x0:x1]
    crop_actor = actor_mask[y0:y1, x0:x1]
    actor_area = int(np.count_nonzero(crop_actor))
    if crop_frame.size == 0 or actor_area <= 0:
        return holes

    seed_bg, grow_bg = internal_bg_candidate_masks(crop_frame, bg_color, threshold, mode)
    candidates = grow_bg & crop_actor
    seeds = seed_bg & crop_actor
    if not np.any(candidates) or not np.any(seeds):
        return holes

    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), connectivity=8)
    if n <= 1:
        return holes

    accepted = np.zeros(crop_actor.shape, dtype=bool)
    kernel_size = 7 if mode == "aggressive" else 5
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    max_area = max(int(min_area), int(round(actor_area * max(0.0, max_area_ratio))))
    min_seed_ratio = 0.06 if mode == "aggressive" else 0.12
    min_ring_foreground_ratio = 0.38 if mode == "aggressive" else 0.50
    h, w = crop_actor.shape

    for label in range(1, n):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            continue

        component = labels == label
        seed_count = int(np.count_nonzero(component & seeds))
        if seed_count < max(3, int(round(area * min_seed_ratio))):
            continue

        dilated = cv2.dilate(component.astype(np.uint8), ring_kernel, iterations=1).astype(bool)
        ring = dilated & (~component) & crop_actor
        ring_count = int(np.count_nonzero(ring))
        if ring_count == 0:
            continue
        foreground_ring = ring & (~grow_bg)
        foreground_ratio = float(np.count_nonzero(foreground_ring)) / float(ring_count)
        if foreground_ratio < min_ring_foreground_ratio:
            continue

        accepted |= component

    if np.any(accepted):
        holes_crop = holes[y0:y1, x0:x1]
        holes_crop[accepted] = True
    return holes


def estimate_anchor(mask: np.ndarray, bbox: BBOX | None, anchor_mode: str) -> POINT | None:
    if bbox is None:
        return None
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    if anchor_mode == "center":
        return float(np.median(xs)), float(np.median(ys))

    y_cut = np.percentile(ys, 88.0)
    bottom = ys >= y_cut
    if int(np.count_nonzero(bottom)) < 8:
        bottom = ys >= np.percentile(ys, 75.0)
    anchor_x = float(np.median(xs[bottom])) if int(np.count_nonzero(bottom)) else float(np.median(xs))
    anchor_y = float(np.percentile(ys, 99.0))
    return anchor_x, anchor_y


def smooth_points(points: list[POINT | None], window: int = 5) -> list[POINT | None]:
    if window <= 1 or len(points) < 3:
        return points
    xs = np.asarray([p[0] if p else np.nan for p in points], dtype=np.float32)
    ys = np.asarray([p[1] if p else np.nan for p in points], dtype=np.float32)

    def fill(values: np.ndarray) -> np.ndarray:
        valid = np.isfinite(values)
        if not np.any(valid):
            return values
        indices = np.arange(len(values))
        values = values.copy()
        values[~valid] = np.interp(indices[~valid], indices[valid], values[valid])
        return values

    def smooth(values: np.ndarray) -> np.ndarray:
        values = fill(values)
        pad = window // 2
        padded = np.pad(values, (pad, pad), mode="edge")
        kernel = np.ones(window, dtype=np.float32) / float(window)
        return np.convolve(padded, kernel, mode="valid")

    sx = smooth(xs)
    sy = smooth(ys)
    return [None if p is None else (float(sx[i]), float(sy[i])) for i, p in enumerate(points)]


def silhouette_feature(mask: np.ndarray, bbox: BBOX | None, size: int) -> np.ndarray:
    if bbox is None:
        return np.zeros((size * size,), dtype=np.float32)
    x0, y0, x1, y1 = bbox
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    if crop.size == 0:
        return np.zeros((size * size,), dtype=np.float32)
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32).reshape(-1) / 255.0


def sharpness_score(frame: np.ndarray, bbox: BBOX | None) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        gray = gray[y0:y1, x0:x1]
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_score(mask: np.ndarray, bbox: BBOX | None, component_count: int) -> float:
    if bbox is None:
        return 0.0
    h, w = mask.shape
    x0, y0, x1, y1 = bbox
    area_ratio = float(np.count_nonzero(mask)) / float(max(1, h * w))
    edge_touch = x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1
    score = 1.0
    if area_ratio < 0.004:
        score -= 0.45
    if area_ratio > 0.75:
        score -= 0.45
    if edge_touch:
        score -= 0.35
    if component_count > 8:
        score -= min(0.25, (component_count - 8) * 0.03)
    return float(np.clip(score, 0.0, 1.0))


def compute_flow(frames: list[np.ndarray], masks: list[np.ndarray], max_dim: int = 360) -> np.ndarray:
    if len(frames) <= 1:
        return np.zeros((len(frames),), dtype=np.float32)
    energies = np.zeros((len(frames),), dtype=np.float32)
    gray_prev = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    h, w = gray_prev.shape
    scale = min(1.0, max_dim / float(max(h, w)))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    prev_small = cv2.resize(gray_prev, size, interpolation=cv2.INTER_AREA)
    prev_mask = cv2.resize(masks[0].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    for i in range(1, len(frames)):
        gray = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        current_small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        current_mask = cv2.resize(masks[i].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        flow = cv2.calcOpticalFlowFarneback(prev_small, current_small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        fg = np.logical_or(prev_mask, current_mask)
        if np.any(fg):
            energies[i] = float(np.mean(mag[fg]) / max(size))
        prev_small = current_small
        prev_mask = current_mask
    return energies


def frame_distance(a: Observation, b: Observation, frame_shape: tuple[int, int]) -> float:
    if not a.valid or not b.valid:
        return 1.0
    h, w = frame_shape
    diag = max(1.0, math.hypot(w, h))
    feature = float(np.mean(np.abs(a.feature - b.feature)))
    ax, ay = a.anchor or (0.0, 0.0)
    bx, by = b.anchor or (0.0, 0.0)
    anchor = math.hypot(ax - bx, ay - by) / diag
    aw, ah = bbox_dimensions(a.bbox)
    bw, bh = bbox_dimensions(b.bbox)
    dims = (abs(aw - bw) + abs(ah - bh)) / max(1.0, aw + ah, bw + bh)
    acx, acy = a.center or (0.0, 0.0)
    bcx, bcy = b.center or (0.0, 0.0)
    center = math.hypot(acx - bcx, acy - bcy) / diag
    return float(0.64 * feature + 0.14 * anchor + 0.14 * dims + 0.08 * center)


def bbox_dimensions(bbox: BBOX | None) -> tuple[float, float]:
    if bbox is None:
        return 0.0, 0.0
    x0, y0, x1, y1 = bbox
    return float(max(0, x1 - x0)), float(max(0, y1 - y0))


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values.astype(np.float32)
    pad = window // 2
    padded = np.pad(values.astype(np.float32), (pad, pad), mode="edge")
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def compute_motion(observations: list[Observation], frame_shape: tuple[int, int]) -> np.ndarray:
    if not observations:
        return np.zeros((0,), dtype=np.float32)
    h, w = frame_shape
    diag = max(1.0, math.hypot(w, h))
    motion = np.zeros((len(observations),), dtype=np.float32)
    for i in range(1, len(observations)):
        prev = observations[i - 1]
        current = observations[i]
        if prev.valid and current.valid:
            mask_delta = float(np.mean(np.logical_xor(prev.mask, current.mask)))
            feature_delta = float(np.mean(np.abs(prev.feature - current.feature)))
            pax, pay = prev.anchor or (0.0, 0.0)
            cax, cay = current.anchor or (0.0, 0.0)
            anchor_delta = math.hypot(cax - pax, cay - pay) / diag
            bw0, bh0 = bbox_dimensions(prev.bbox)
            bw1, bh1 = bbox_dimensions(current.bbox)
            bbox_delta = (abs(bw0 - bw1) + abs(bh0 - bh1)) / max(1.0, bw0 + bh0, bw1 + bh1)
            value = 0.33 * mask_delta + 0.29 * current.flow_energy + 0.25 * feature_delta + 0.08 * anchor_delta + 0.05 * bbox_delta
            current.mask_delta = mask_delta
            current.feature_delta = feature_delta
            motion[i] = float(value)
        else:
            motion[i] = 0.0
    return moving_average(motion, window=5)


def compute_similarity(observations: list[Observation], frame_shape: tuple[int, int]) -> np.ndarray:
    n = len(observations)
    matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i, n):
            dist = frame_distance(observations[i], observations[j], frame_shape)
            matrix[i, j] = matrix[j, i] = dist
    return matrix


def count_motion_peaks(values: np.ndarray, start: int, end: int, min_gap: int) -> int:
    if end - start < 3:
        return 0
    window = values[start:end]
    threshold = float(np.median(window) + 0.30 * np.std(window))
    peaks: list[int] = []
    for i in range(start + 1, end - 1):
        if values[i] >= threshold and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            if not peaks or i - peaks[-1] >= min_gap:
                peaks.append(i)
            elif values[i] > values[peaks[-1]]:
                peaks[-1] = i
    return len(peaks)


def detect_cycle(
    observations: list[Observation],
    similarity: np.ndarray,
    motion: np.ndarray,
    fps: float,
    frame_shape: tuple[int, int],
    min_cycle_seconds: float,
    max_cycle_seconds: float,
    skip_edge_ratio: float,
) -> dict[str, Any]:
    n = len(observations)
    min_gap = max(3, int(round(min_cycle_seconds * fps)))
    max_gap = max(min_gap, int(round(max_cycle_seconds * fps)))
    skip = min(int(round(n * skip_edge_ratio)), max(0, (n - min_gap - 1) // 2))
    h, w = frame_shape
    diag = max(1.0, math.hypot(w, h))
    peak_gap = max(2, int(round(0.18 * fps)))

    best: dict[str, Any] | None = None
    rejected = {"invalid": 0, "bad_quality": 0, "low_motion": 0, "short_motion": 0}
    motion_floor = max(0.0004, float(np.percentile(motion, 35)) * 0.5)

    for start in range(skip, max(skip, n - skip - min_gap)):
        if not observations[start].valid:
            rejected["invalid"] += 1
            continue
        end_limit = min(n - skip - 1, start + max_gap)
        for end in range(start + min_gap, end_limit + 1):
            if not observations[end].valid:
                rejected["invalid"] += 1
                continue
            window = observations[start : end + 1]
            valid_ratio = sum(1 for obs in window if obs.valid) / max(1, len(window))
            avg_quality = float(np.mean([obs.mask_quality for obs in window]))
            if valid_ratio < 0.92 or avg_quality < 0.55:
                rejected["bad_quality"] += 1
                continue
            mean_motion = float(np.mean(motion[start + 1 : end + 1])) if end > start else 0.0
            motion_sum = float(np.sum(motion[start + 1 : end + 1]))
            if mean_motion < motion_floor:
                rejected["low_motion"] += 1
                continue
            peaks = count_motion_peaks(motion, start + 1, end + 1, min_gap=peak_gap)
            if peaks < 2 and (end - start) >= int(round(0.9 * fps)):
                rejected["short_motion"] += 1
                continue

            ax0, ay0 = observations[start].anchor or (0.0, 0.0)
            ax1, ay1 = observations[end].anchor or (0.0, 0.0)
            anchor_close = math.hypot(ax0 - ax1, ay0 - ay1) / diag
            closure = float(similarity[start, end])
            duration = (end - start) / fps
            preferred_duration = min(max(1.15, min_cycle_seconds), max_cycle_seconds)
            duration_penalty = abs(duration - preferred_duration) / max(preferred_duration, 0.1) * 0.08
            coverage_bonus = min(0.20, motion_sum * 3.0)
            peak_bonus = min(0.12, peaks * 0.035)
            score = 1.80 * closure + 0.45 * anchor_close + 0.25 * (1.0 - avg_quality) + duration_penalty - coverage_bonus - peak_bonus
            candidate = {
                "start": start,
                "end": end,
                "duration_seconds": duration,
                "score": float(score),
                "closure_score": closure,
                "anchor_closure": float(anchor_close),
                "mean_motion": mean_motion,
                "motion_sum": motion_sum,
                "motion_peaks": peaks,
                "valid_ratio": float(valid_ratio),
                "mask_quality": avg_quality,
            }
            if best is None or score < best["score"]:
                best = candidate

    if best is None:
        valid = [obs.index for obs in observations if obs.valid]
        if not valid:
            raise ValueError("No valid actor track found in video.")
        start = valid[0]
        end = valid[-1]
        best = {
            "start": start,
            "end": end,
            "duration_seconds": (end - start) / fps,
            "score": None,
            "closure_score": float(similarity[start, end]),
            "anchor_closure": None,
            "mean_motion": float(np.mean(motion[start + 1 : end + 1])) if end > start else 0.0,
            "motion_sum": float(np.sum(motion[start + 1 : end + 1])),
            "motion_peaks": count_motion_peaks(motion, start + 1, end + 1, min_gap=peak_gap),
            "valid_ratio": 1.0,
            "mask_quality": float(np.mean([observations[i].mask_quality for i in valid])),
            "fallback": "valid_span",
        }
    best["rejected_candidates"] = rejected
    return best


def analyze_video(
    input_path: Path,
    bg_color_arg: RGB | str,
    threshold: int,
    detail_threshold_delta: int,
    morph_kernel: int,
    min_component_area: int,
    attach_distance: float,
    feature_size: int,
    anchor_mode: str,
    min_cycle_seconds: float,
    max_cycle_seconds: float,
    skip_edge_ratio: float,
    segmentation_mode: str,
    max_effective_threshold: int,
    internal_hole_mode: str,
    internal_hole_threshold: int,
    min_internal_hole_area: int,
    max_internal_hole_area_ratio: float,
) -> AnalysisResult:
    frames, fps = read_video(input_path)
    observed_bg_color = estimate_bg_color(frames)
    requested_bg_color: RGB | str = bg_color_arg
    if bg_color_arg == "auto":
        bg_color = observed_bg_color
    elif segmentation_mode == "edge_safe":
        bg_color = observed_bg_color
    else:
        bg_color = bg_color_arg
    assert isinstance(bg_color, tuple)
    threshold_cap = max(1, int(max_effective_threshold))
    if segmentation_mode == "legacy":
        threshold_cap = max(threshold_cap, 210)

    mask_layers = [
        segment_mask_layers(
            frame,
            bg_color,
            threshold,
            detail_threshold_delta,
            morph_kernel,
            segmentation_mode,
            threshold_cap,
        )
        for frame in frames
    ]
    track_masks = smooth_masks([layers.track_mask for layers in mask_layers])

    observations: list[Observation] = []
    previous_primary: Component | None = None
    tracked_masks: list[np.ndarray] = []
    components_per_frame: list[list[Component]] = []

    for index, (frame, layers, track_mask) in enumerate(zip(frames, mask_layers, track_masks)):
        components, labels = components_from_mask(track_mask, min_component_area)
        primary = choose_primary_component(components, previous_primary, track_mask.shape)
        actor_mask, bound = bind_components(components, primary, labels, attach_distance)
        if segmentation_mode == "edge_safe" and np.any(actor_mask):
            actor_mask = remove_actor_background_leaks(frame, actor_mask, bg_color, mask_layers[index].raw_threshold)
        if primary is not None and np.any(actor_mask):
            previous_primary = primary
        else:
            previous_primary = None

        carved_internal_holes = np.zeros(actor_mask.shape, dtype=bool)
        if segmentation_mode == "edge_safe":
            carved_internal_holes = carve_internal_bg_holes(
                frame,
                actor_mask,
                bg_color,
                internal_hole_threshold,
                internal_hole_mode,
                min_internal_hole_area,
                max_internal_hole_area_ratio,
            )
            actor_alpha_mask = actor_mask & (~carved_internal_holes)
        else:
            actor_alpha_mask = layers.alpha_mask & actor_mask
        actor_detail_mask = layers.detail_mask & cv2.dilate(
            actor_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        ).astype(bool)

        bbox = mask_bbox(actor_mask)
        body_bbox = primary.bbox if primary is not None else bbox
        anchor = estimate_anchor(actor_mask, bbox, anchor_mode)
        center = bbox_center(bbox) if bbox is not None else None
        feature = silhouette_feature(actor_mask, bbox, feature_size)
        sharpness = sharpness_score(frame, bbox)
        quality = quality_score(actor_mask, bbox, len(components))
        h, w = actor_mask.shape
        edge_touch = bool(bbox is not None and (bbox[0] <= 1 or bbox[1] <= 1 or bbox[2] >= w - 1 or bbox[3] >= h - 1))
        tracked_masks.append(actor_mask)
        components_per_frame.append(components)
        observations.append(
            Observation(
                index=index,
                time=index / fps,
                bbox=bbox,
                body_bbox=body_bbox,
                anchor=anchor,
                raw_anchor=anchor,
                center=center,
                area=int(np.count_nonzero(actor_mask)),
                component_count=len(components),
                bound_component_count=len(bound),
                sharpness=sharpness,
                flow_energy=0.0,
                mask_delta=0.0,
                feature_delta=0.0,
                mask_quality=quality,
                edge_touch=edge_touch,
                feature=feature,
                alpha_mask=actor_alpha_mask,
                track_mask=actor_mask,
                detail_mask=actor_detail_mask,
                carved_internal_holes=carved_internal_holes,
            )
        )

    smoothed_anchors = smooth_points([obs.raw_anchor for obs in observations], window=5)
    for obs, anchor in zip(observations, smoothed_anchors):
        obs.anchor = anchor

    flow = compute_flow(frames, tracked_masks)
    for obs, value in zip(observations, flow):
        obs.flow_energy = float(value)

    frame_shape = frames[0].shape[:2]
    motion = compute_motion(observations, frame_shape)
    similarity = compute_similarity(observations, frame_shape)
    cycle = detect_cycle(
        observations,
        similarity,
        motion,
        fps,
        frame_shape,
        min_cycle_seconds,
        max_cycle_seconds,
        skip_edge_ratio,
    )
    params = {
        "bg_color": color_to_hex(bg_color),
        "requested_bg_color": "auto" if requested_bg_color == "auto" else color_to_hex(requested_bg_color),
        "observed_bg_color": color_to_hex(observed_bg_color),
        "segmentation_mode": segmentation_mode,
        "threshold": threshold,
        "effective_threshold": mask_layers[0].raw_threshold if mask_layers else threshold,
        "max_effective_threshold": threshold_cap,
        "detail_threshold_delta": detail_threshold_delta,
        "detail_threshold": mask_layers[0].detail_threshold if mask_layers else max(1, threshold - detail_threshold_delta),
        "internal_hole_mode": internal_hole_mode,
        "internal_hole_threshold": internal_hole_threshold,
        "min_internal_hole_area": min_internal_hole_area,
        "max_internal_hole_area_ratio": max_internal_hole_area_ratio,
        "morph_kernel": morph_kernel,
        "min_component_area": min_component_area,
        "attach_distance": attach_distance,
        "feature_size": feature_size,
        "anchor_mode": anchor_mode,
        "min_cycle_seconds": min_cycle_seconds,
        "max_cycle_seconds": max_cycle_seconds,
        "skip_edge_ratio": skip_edge_ratio,
    }
    return AnalysisResult(frames, fps, bg_color, observations, motion, similarity, cycle, params)


def observation_to_json(obs: Observation) -> dict[str, Any]:
    return {
        "index": obs.index,
        "time": obs.time,
        "bbox": list(obs.bbox) if obs.bbox else None,
        "body_bbox": list(obs.body_bbox) if obs.body_bbox else None,
        "anchor": list(obs.anchor) if obs.anchor else None,
        "raw_anchor": list(obs.raw_anchor) if obs.raw_anchor else None,
        "center": list(obs.center) if obs.center else None,
        "area": obs.area,
        "alpha_area": int(np.count_nonzero(obs.alpha_mask)),
        "track_area": int(np.count_nonzero(obs.track_mask)),
        "detail_area": int(np.count_nonzero(obs.detail_mask)),
        "carved_internal_hole_area": int(np.count_nonzero(obs.carved_internal_holes)),
        "component_count": obs.component_count,
        "bound_component_count": obs.bound_component_count,
        "sharpness": obs.sharpness,
        "flow_energy": obs.flow_energy,
        "mask_delta": obs.mask_delta,
        "feature_delta": obs.feature_delta,
        "mask_quality": obs.mask_quality,
        "edge_touch": obs.edge_touch,
        "valid": obs.valid,
    }


def save_analysis(result: AnalysisResult, input_path: Path, output_dir: Path, debug_mask_layers: bool = False) -> Path:
    ensure_dir(output_dir)
    payload = {
        "version": 2,
        "source_video": str(input_path.resolve()),
        "frame_count": len(result.frames),
        "fps": result.fps,
        "bg_color": color_to_hex(result.bg_color),
        "requested_bg_color": result.params.get("requested_bg_color", color_to_hex(result.bg_color)),
        "observed_bg_color": result.params.get("observed_bg_color", color_to_hex(result.bg_color)),
        "segmentation_mode": result.params.get("segmentation_mode", "edge_safe"),
        "effective_threshold": int(result.params.get("effective_threshold", 0)),
        "params": result.params,
        "cycle": result.cycle,
        "motion": [float(v) for v in result.motion],
        "observations": [observation_to_json(obs) for obs in result.observations],
    }
    path = output_dir / "analysis.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_motion_graph(result, output_dir / "motion-graph.png", selected_indices=[], cycle=result.cycle)
    save_similarity_heatmap(result.similarity, output_dir / "similarity-heatmap.png")
    if debug_mask_layers:
        save_mask_layer_debug(result, list(range(len(result.observations))), output_dir / "mask-layers")
    return path


def phase_values(motion: np.ndarray, start: int, end: int) -> np.ndarray:
    segment = motion[start : end + 1].astype(np.float32)
    if len(segment) == 0:
        return np.zeros((0,), dtype=np.float32)
    cumulative = np.cumsum(np.maximum(segment, 0.0))
    cumulative -= cumulative[0]
    total = float(cumulative[-1])
    if total <= 1e-8:
        return np.linspace(0.0, 1.0, len(segment), endpoint=True, dtype=np.float32)
    return cumulative / total


def pick_best_for_phase(
    observations: list[Observation],
    phases: np.ndarray,
    start: int,
    target: float,
    used: set[int],
    sharp_min: float,
    sharp_max: float,
) -> int:
    candidates: list[tuple[float, int]] = []
    for offset, phase in enumerate(phases):
        index = start + offset
        obs = observations[index]
        if not obs.valid:
            continue
        phase_error = abs(float(phase) - target)
        if phase_error > 0.18:
            continue
        sharp_norm = (obs.sharpness - sharp_min) / max(1e-6, sharp_max - sharp_min)
        blur_penalty = 1.0 - float(np.clip(sharp_norm, 0.0, 1.0))
        duplicate_penalty = 0.25 if index in used else 0.0
        score = phase_error + 0.055 * blur_penalty + 0.075 * (1.0 - obs.mask_quality) + duplicate_penalty
        candidates.append((score, index))
    if not candidates:
        return int(start + np.argmin(np.abs(phases - target)))
    candidates.sort(key=lambda item: item[0])
    for _, index in candidates:
        if index not in used:
            return index
    return candidates[0][1]


def replace_with_keyframes(selected: list[int], keyframes: list[int], start: int, phases: np.ndarray) -> list[int]:
    selected = sorted(selected)
    used = set(selected)
    for key in sorted(set(keyframes)):
        if key in used or any(abs(key - item) <= 1 for item in selected):
            continue
        key_phase = float(phases[key - start]) if 0 <= key - start < len(phases) else 0.0
        slot = min(range(len(selected)), key=lambda i: abs(float(phases[selected[i] - start]) - key_phase))
        candidate = selected.copy()
        candidate[slot] = key
        candidate = sorted(candidate)
        if len(set(candidate)) == len(candidate):
            selected = candidate
            used = set(selected)
    return selected


def select_phase_frames(result: AnalysisResult, frame_count: int) -> tuple[list[int], list[float]]:
    start = int(result.cycle["start"])
    end = int(result.cycle["end"])
    if end <= start:
        raise ValueError("Cycle end must be greater than start.")
    phases = phase_values(result.motion, start, end)
    sharp_values = np.asarray([obs.sharpness for obs in result.observations[start : end + 1] if obs.valid], dtype=np.float32)
    sharp_min = float(np.percentile(sharp_values, 5)) if len(sharp_values) else 0.0
    sharp_max = float(np.percentile(sharp_values, 95)) if len(sharp_values) else 1.0

    used: set[int] = set()
    selected: list[int] = []
    for target in np.linspace(0.0, 1.0, frame_count, endpoint=False):
        index = pick_best_for_phase(result.observations, phases, start, float(target), used, sharp_min, sharp_max)
        used.add(index)
        selected.append(index)

    window = result.observations[start : end + 1]
    valid_indices = [obs.index for obs in window if obs.valid]
    if valid_indices:
        widths = {obs.index: bbox_dimensions(obs.bbox)[0] for obs in window if obs.valid}
        centers_y = {obs.index: (obs.center[1] if obs.center else 0.0) for obs in window if obs.valid}
        flow = {obs.index: obs.flow_energy for obs in window if obs.valid}
        keyframes = [
            max(widths, key=widths.get),
            min(widths, key=widths.get),
            max(centers_y, key=centers_y.get),
            min(centers_y, key=centers_y.get),
        ]
        flow_peaks = sorted(flow, key=flow.get, reverse=True)[:2]
        keyframes.extend(flow_peaks)
        selected = replace_with_keyframes(selected, keyframes, start, phases)

    selected = sorted(selected)
    if len(selected) < frame_count:
        for index in range(start, end + 1):
            if result.observations[index].valid and index not in selected:
                selected.append(index)
                selected = sorted(selected)
                if len(selected) == frame_count:
                    break
    selected = selected[:frame_count]
    selected_phases = [float(phases[index - start]) for index in selected]
    return selected, selected_phases


def estimate_frame_bg_color(frame: np.ndarray, alpha_mask: np.ndarray, fallback: RGB) -> np.ndarray:
    dilated = cv2.dilate(alpha_mask.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1).astype(bool)
    candidates = frame[~dilated]
    if len(candidates) == 0:
        return np.asarray(fallback, dtype=np.float32)
    bg = np.asarray(fallback, dtype=np.float32)
    dist = np.linalg.norm(candidates.astype(np.float32) - bg[None, :], axis=1)
    keep = candidates[dist <= max(18.0, float(np.percentile(dist, 40)))]
    if len(keep) == 0:
        keep = candidates
    return np.median(keep.astype(np.float32), axis=0)


def apply_green_despill(rgb: np.ndarray, alpha: np.ndarray, bg_color: RGB, edge_mask: np.ndarray) -> tuple[np.ndarray, float]:
    if not (bg_color[1] > bg_color[0] + 40 and bg_color[1] > bg_color[2] + 40):
        return rgb, 0.0
    out = rgb.copy()
    visible = alpha > 0.01
    spill_region = visible & edge_mask
    if not np.any(spill_region):
        return out, 0.0
    before = out[:, :, 1].astype(np.float32) - np.maximum(out[:, :, 0], out[:, :, 2]).astype(np.float32)
    spill = spill_region & (before > 4.0)
    if np.any(spill):
        cap = np.maximum(out[:, :, 0], out[:, :, 2]).astype(np.float32) * 0.90 + 4.0
        out[:, :, 1] = np.where(spill, np.minimum(out[:, :, 1].astype(np.float32), cap), out[:, :, 1]).astype(np.uint8)
    after = out[:, :, 1].astype(np.float32) - np.maximum(out[:, :, 0], out[:, :, 2]).astype(np.float32)
    score = float(np.mean(np.maximum(after[spill_region], 0.0)) / 255.0) if np.any(spill_region) else 0.0
    return out, score


def propagate_foreground_rgb(frame: np.ndarray, hard_mask: np.ndarray, target_mask: np.ndarray, radius: int) -> np.ndarray:
    if not np.any(target_mask):
        return frame.copy()
    rgb = frame.copy()
    known = hard_mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(max(1, radius)):
        known_u8 = known.astype(np.uint8)
        dilated_known = cv2.dilate(known_u8, kernel, iterations=1).astype(bool)
        new_pixels = target_mask & (~known) & dilated_known
        if not np.any(new_pixels):
            known = dilated_known
            continue
        filled = rgb.copy()
        for channel in range(3):
            filled[:, :, channel] = cv2.dilate(rgb[:, :, channel], kernel, iterations=1)
        rgb[new_pixels] = filled[new_pixels]
        known |= new_pixels
    return rgb


def rgba_from_frame(
    frame: np.ndarray,
    alpha_mask: np.ndarray,
    detail_mask: np.ndarray,
    bg_color: RGB,
    threshold: int,
    detail_threshold: int,
    soft_edge_radius: int,
    soft_alpha: bool,
) -> tuple[Image.Image, dict[str, float]]:
    hard_mask = alpha_mask.astype(bool)
    rgb = frame.copy()
    hard_alpha = hard_mask.astype(np.float32)
    alpha = hard_alpha.copy()
    edge_mask = cv2.dilate(hard_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)

    soft_pixel_ratio = 0.0
    if soft_alpha and soft_edge_radius > 0 and np.any(hard_mask):
        kernel_size = soft_edge_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        shell = cv2.dilate(hard_mask.astype(np.uint8), kernel, iterations=1).astype(bool) & (~hard_mask)
        candidate = shell & detail_mask
        if np.any(candidate):
            key_bg = np.asarray(bg_color, dtype=np.float32)
            dist = np.linalg.norm(frame.astype(np.float32) - key_bg[None, None, :], axis=2)
            den = max(1.0, float(threshold - detail_threshold))
            soft = np.clip((dist - float(detail_threshold)) / den, 0.0, 1.0) * 0.65
            soft = np.where(candidate & (soft > 0.02), soft, 0.0)
            alpha = np.maximum(alpha, soft.astype(np.float32))

            soft_only = (alpha > 0.0) & (~hard_mask)
            if np.any(soft_only):
                propagated = propagate_foreground_rgb(frame, hard_mask, soft_only, soft_edge_radius)
                rgb[soft_only] = propagated[soft_only]
                soft_pixel_ratio = float(np.count_nonzero(soft_only)) / max(1.0, float(np.count_nonzero(hard_mask)))

    edge_kernel_size = max(3, soft_edge_radius * 2 + 3)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_kernel_size, edge_kernel_size))
    edge_mask = cv2.dilate((alpha > 0.0).astype(np.uint8), edge_kernel, iterations=1).astype(bool) & (
        ~cv2.erode((alpha > 0.0).astype(np.uint8), edge_kernel, iterations=1).astype(bool)
    )
    rgb, green_spill_score = apply_green_despill(rgb, alpha, bg_color, edge_mask)
    rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    return Image.fromarray(rgba, mode="RGBA"), {
        "edge_soft_pixel_ratio": soft_pixel_ratio,
        "green_spill_score": green_spill_score,
    }


def crop_with_padding(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    x0, y0, x1, y1 = box
    width = max(1, int(round(x1 - x0)))
    height = max(1, int(round(y1 - y0)))
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    src_x0 = max(0, int(math.floor(x0)))
    src_y0 = max(0, int(math.floor(y0)))
    src_x1 = min(img.width, int(math.ceil(x1)))
    src_y1 = min(img.height, int(math.ceil(y1)))
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return canvas
    crop = img.crop((src_x0, src_y0, src_x1, src_y1))
    dst_x = int(round(src_x0 - x0))
    dst_y = int(round(src_y0 - y0))
    canvas.alpha_composite(crop, (dst_x, dst_y))
    return canvas


def normalize_selected_frames(
    result: AnalysisResult,
    selected: list[int],
    phases: list[float],
    cell_size: int,
    fit_scale: float,
    anchor_mode: str,
    soft_edge_radius: int,
    soft_alpha: bool,
) -> tuple[list[Image.Image], list[dict[str, Any]], dict[str, Any]]:
    extents: list[tuple[float, float, float, float]] = []
    for index in selected:
        obs = result.observations[index]
        if not obs.valid or obs.bbox is None or obs.anchor is None:
            raise ValueError(f"Selected frame {index} is invalid.")
        x0, y0, x1, y1 = obs.bbox
        ax, ay = obs.anchor
        extents.append((x0 - ax, y0 - ay, x1 - ax, y1 - ay))

    left = min(item[0] for item in extents)
    top = min(item[1] for item in extents)
    right = max(item[2] for item in extents)
    bottom = max(item[3] for item in extents)
    width = max(1.0, right - left)
    height = max(1.0, bottom - top)
    margin_x = max(4.0, width * 0.08)
    margin_y = max(4.0, height * 0.08)
    left -= margin_x
    right += margin_x
    top -= margin_y
    bottom += margin_y
    width = max(1.0, right - left)
    height = max(1.0, bottom - top)

    scale = min((cell_size * fit_scale) / width, (cell_size * fit_scale) / height)
    pivot_x = cell_size * 0.50
    pivot_y = cell_size * (0.82 if anchor_mode == "feet" else 0.50)
    pad = max(2.0, cell_size * (1.0 - fit_scale) * 0.5)
    min_y = pivot_y + top * scale
    max_y = pivot_y + bottom * scale
    if min_y < pad:
        pivot_y += pad - min_y
    if max_y > cell_size - pad:
        pivot_y -= max_y - (cell_size - pad)
    min_x = pivot_x + left * scale
    max_x = pivot_x + right * scale
    if min_x < pad:
        pivot_x += pad - min_x
    if max_x > cell_size - pad:
        pivot_x -= max_x - (cell_size - pad)

    crop_w = int(round(width))
    crop_h = int(round(height))
    out_w = max(1, int(round(crop_w * scale)))
    out_h = max(1, int(round(crop_h * scale)))
    paste_x = int(round(pivot_x + left * scale))
    paste_y = int(round(pivot_y + top * scale))

    frames: list[Image.Image] = []
    details: list[dict[str, Any]] = []
    threshold = int(result.params.get("effective_threshold", result.params.get("threshold", 90)))
    detail_threshold = int(result.params.get("detail_threshold", max(1, threshold - int(result.params.get("detail_threshold_delta", 35)))))
    for slot, (index, phase) in enumerate(zip(selected, phases), start=1):
        obs = result.observations[index]
        assert obs.anchor is not None
        rgba, alpha_metrics = rgba_from_frame(
            result.frames[index],
            obs.alpha_mask,
            obs.detail_mask,
            result.bg_color,
            threshold,
            detail_threshold,
            soft_edge_radius,
            soft_alpha,
        )
        ax, ay = obs.anchor
        crop = crop_with_padding(rgba, (ax + left, ay + top, ax + right, ay + bottom))
        resized = crop.resize((out_w, out_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
        canvas.alpha_composite(resized, (paste_x, paste_y))
        frames.append(canvas)
        details.append(
            {
                "slot": slot,
                "source_frame": index,
                "phase": phase,
                "source_bbox": list(obs.bbox) if obs.bbox else None,
                "source_anchor": list(obs.anchor),
                "source_raw_anchor": list(obs.raw_anchor) if obs.raw_anchor else None,
                "mask_quality": obs.mask_quality,
                "alpha_area": int(np.count_nonzero(obs.alpha_mask)),
                "track_area": int(np.count_nonzero(obs.track_mask)),
                "detail_area": int(np.count_nonzero(obs.detail_mask)),
                "carved_internal_hole_area": int(np.count_nonzero(obs.carved_internal_holes)),
                "sharpness": obs.sharpness,
                "flow_energy": obs.flow_energy,
                "edge_soft_pixel_ratio": alpha_metrics["edge_soft_pixel_ratio"],
                "green_spill_score": alpha_metrics["green_spill_score"],
                "pivot": [pivot_x, pivot_y],
                "paste_position": [paste_x, paste_y],
                "output_size": [out_w, out_h],
            }
        )

    geometry = {
        "cell_size": cell_size,
        "fit_scale": fit_scale,
        "global_extent_from_anchor": [left, top, right, bottom],
        "global_crop_size": [crop_w, crop_h],
        "scale": scale,
        "pivot": [pivot_x, pivot_y],
        "paste_position": [paste_x, paste_y],
        "output_size": [out_w, out_h],
    }
    return frames, details, geometry


def compose_sheet(frames: list[Image.Image], rows: int, cols: int, cell_size: int) -> Image.Image:
    canvas = Image.new("RGBA", (cols * cell_size, rows * cell_size), (0, 0, 0, 0))
    for index, frame in enumerate(frames):
        row, col = divmod(index, cols)
        canvas.alpha_composite(frame, (col * cell_size, row * cell_size))
    return canvas


def save_transparent_gif(frames: list[Image.Image], out_path: Path, duration: int) -> None:
    if not frames:
        raise ValueError("No frames to encode.")
    key = (255, 0, 254)
    width, height = frames[0].size
    stacked = Image.new("RGB", (width, height * len(frames)), key)
    for index, frame in enumerate(frames):
        r, g, b, a = frame.split()
        hard_mask = a.point(lambda value: 255 if value >= 128 else 0)
        rgb = Image.merge("RGB", (r, g, b))
        stacked.paste(rgb, (0, index * height), hard_mask)
    paletted = stacked.convert("P", palette=Image.Palette.ADAPTIVE, colors=256, dither=Image.Dither.NONE)
    palette = list(paletted.getpalette() or [])
    while len(palette) < 256 * 3:
        palette.append(0)
    key_index = None
    for index in range(256):
        if palette[index * 3 : index * 3 + 3] == list(key):
            key_index = index
            break
    if key_index is None:
        best_index = 0
        best_dist = float("inf")
        for index in range(256):
            r, g, b = palette[index * 3 : index * 3 + 3]
            dist = (r - key[0]) ** 2 + (g - key[1]) ** 2 + (b - key[2]) ** 2
            if dist < best_dist:
                best_dist = dist
                best_index = index
        key_index = best_index
    paletted.putpalette(palette)
    gif_frames = [paletted.crop((0, i * height, width, (i + 1) * height)) for i in range(len(frames))]
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration,
        loop=0,
        transparency=key_index,
        disposal=2,
        optimize=False,
    )


def save_contact_sheet(frames: list[Image.Image], details: list[dict[str, Any]], path: Path) -> None:
    cell = frames[0].width if frames else 256
    label_h = 28
    contact = Image.new("RGBA", (cell * len(frames), cell + label_h), (35, 39, 48, 255))
    draw = ImageDraw.Draw(contact)
    for index, (frame, info) in enumerate(zip(frames, details)):
        x = index * cell
        contact.alpha_composite(frame, (x, 0))
        pivot = info.get("pivot", [cell / 2, cell * 0.82])
        draw.line((x, pivot[1], x + cell, pivot[1]), fill=(255, 80, 80, 150), width=1)
        draw.text((x + 6, cell + 7), f"{index + 1:02d} src:{info['source_frame']} p:{info['phase']:.2f}", fill=(255, 255, 255, 255))
    contact.save(path)


def save_anchor_overlay_gif(result: AnalysisResult, selected: list[int], path: Path, duration: int) -> None:
    frames: list[Image.Image] = []
    for index in selected:
        obs = result.observations[index]
        frame = Image.fromarray(result.frames[index]).convert("RGBA")
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        if obs.bbox:
            draw.rectangle(obs.bbox, outline=(255, 0, 0, 220), width=3)
        if obs.anchor:
            ax, ay = obs.anchor
            draw.line((ax - 18, ay, ax + 18, ay), fill=(255, 255, 0, 240), width=3)
            draw.line((ax, ay - 18, ax, ay + 18), fill=(255, 255, 0, 240), width=3)
        frame.alpha_composite(overlay)
        frames.append(frame.resize((min(512, frame.width), int(frame.height * min(512, frame.width) / frame.width)), Image.Resampling.LANCZOS))
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)


def line_points(values: np.ndarray, x0: int, y0: int, width: int, height: int) -> list[tuple[int, int]]:
    if len(values) == 0:
        return []
    vmax = float(np.max(values))
    vmin = float(np.min(values))
    denom = max(1e-8, vmax - vmin)
    points: list[tuple[int, int]] = []
    for i, value in enumerate(values):
        x = x0 + int(round(i * width / max(1, len(values) - 1)))
        y = y0 + height - int(round((float(value) - vmin) * height / denom))
        points.append((x, y))
    return points


def save_motion_graph(result: AnalysisResult, path: Path, selected_indices: list[int], cycle: dict[str, Any]) -> None:
    width, height = 1100, 360
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 54
    graph_w = width - pad_l - pad_r
    graph_h = height - pad_t - pad_b
    img = Image.new("RGB", (width, height), (24, 28, 34))
    draw = ImageDraw.Draw(img)
    draw.rectangle((pad_l, pad_t, pad_l + graph_w, pad_t + graph_h), outline=(90, 96, 108), width=1)
    points = line_points(result.motion, pad_l, pad_t, graph_w, graph_h)
    if len(points) >= 2:
        draw.line(points, fill=(96, 196, 255), width=2)
    n = max(1, len(result.motion) - 1)
    start = int(cycle.get("start", 0))
    end = int(cycle.get("end", n))
    for idx, color in [(start, (70, 255, 160)), (end, (255, 160, 70))]:
        x = pad_l + int(round(idx * graph_w / n))
        draw.line((x, pad_t, x, pad_t + graph_h), fill=color, width=2)
    for idx in selected_indices:
        x = pad_l + int(round(idx * graph_w / n))
        draw.line((x, pad_t, x, pad_t + graph_h), fill=(255, 255, 100), width=1)
    draw.text((pad_l, height - 36), "motion energy | green=start orange=end yellow=selected", fill=(230, 235, 245))
    draw.text((pad_l, 6), f"cycle {start}-{end} score={cycle.get('score')}", fill=(230, 235, 245))
    img.save(path)


def save_similarity_heatmap(matrix: np.ndarray, path: Path) -> None:
    if matrix.size == 0:
        Image.new("RGB", (64, 64), (0, 0, 0)).save(path)
        return
    m = matrix.copy()
    lo, hi = float(np.percentile(m, 3)), float(np.percentile(m, 97))
    m = np.clip((m - lo) / max(1e-8, hi - lo), 0.0, 1.0)
    # Dark means similar, bright means different.
    arr = (255 - (m * 255)).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((512, 512), Image.Resampling.NEAREST).convert("RGB")
    img.save(path)


def compute_jitter_scores(result: AnalysisResult, selected: list[int], geometry: dict[str, Any]) -> dict[str, float]:
    anchors = [result.observations[i].anchor for i in selected if result.observations[i].anchor is not None]
    heights = [bbox_dimensions(result.observations[i].bbox)[1] for i in selected if result.observations[i].bbox]
    if not anchors:
        return {"anchor_jitter": 1.0, "body_height_drift": 1.0, "loop_closure_score": 1.0}
    xs = np.asarray([p[0] for p in anchors], dtype=np.float32)
    ys = np.asarray([p[1] for p in anchors], dtype=np.float32)
    median_height = max(1.0, float(np.median(heights))) if heights else 1.0
    anchor_jitter = float((np.std(xs) + np.std(ys)) / median_height)
    height_drift = float((max(heights) - min(heights)) / median_height) if heights else 1.0
    start = int(result.cycle["start"])
    end = int(result.cycle["end"])
    loop = float(result.similarity[start, end]) if 0 <= start < len(result.observations) and 0 <= end < len(result.observations) else 1.0
    return {
        "anchor_jitter": anchor_jitter,
        "body_height_drift": height_drift,
        "loop_closure_score": loop,
    }


def compute_hole_leak_qa(result: AnalysisResult, selected: list[int]) -> dict[str, Any]:
    threshold = int(result.params.get("effective_threshold", result.params.get("threshold", 90)))
    bg = np.asarray(result.bg_color, dtype=np.float32)
    ratios: list[float] = []
    pixels = 0
    leaked = 0
    for index in selected:
        obs = result.observations[index]
        if obs.bbox is None:
            continue
        x0, y0, x1, y1 = obs.bbox
        frame = result.frames[index][y0:y1, x0:x1]
        alpha = obs.alpha_mask[y0:y1, x0:x1]
        if frame.size == 0:
            continue
        dist = np.linalg.norm(frame.astype(np.float32) - bg[None, None, :], axis=2)
        confident_bg = (dist <= max(12.0, threshold * 0.50)) & key_dominance_mask(frame, bg)
        connected_bg = edge_connected_background(confident_bg)
        if not np.any(connected_bg):
            continue
        leak = connected_bg & alpha
        leak_count = int(np.count_nonzero(leak))
        bg_count = int(np.count_nonzero(connected_bg))
        leaked += leak_count
        pixels += bg_count
        ratios.append(leak_count / max(1.0, float(bg_count)))

    mean_ratio = float(np.mean(ratios)) if ratios else 0.0
    max_ratio = float(np.max(ratios)) if ratios else 0.0
    return {
        "hole_leak_ratio": mean_ratio,
        "hole_leak_max_ratio": max_ratio,
        "hole_leak_pixels": leaked,
        "hole_bg_pixels": pixels,
        "leg_hole_leak": bool(max_ratio > 0.015 or mean_ratio > 0.006),
    }


def compute_internal_alpha_hole_qa(result: AnalysisResult, selected: list[int]) -> dict[str, Any]:
    ratios: list[float] = []
    pixels = 0
    for index in selected:
        obs = result.observations[index]
        if obs.bbox is None:
            continue
        internal_holes = obs.track_mask & (~obs.alpha_mask) & (~obs.carved_internal_holes)
        hole_count = int(np.count_nonzero(internal_holes))
        track_count = int(np.count_nonzero(obs.track_mask))
        pixels += hole_count
        ratios.append(hole_count / max(1.0, float(track_count)))

    mean_ratio = float(np.mean(ratios)) if ratios else 0.0
    max_ratio = float(np.max(ratios)) if ratios else 0.0
    return {
        "internal_alpha_hole_ratio": mean_ratio,
        "internal_alpha_hole_max_ratio": max_ratio,
        "internal_alpha_hole_pixels": pixels,
        "internal_alpha_hole_fail": bool(mean_ratio > 0.006 or max_ratio > 0.015),
    }


def compute_carved_internal_hole_qa(result: AnalysisResult, selected: list[int]) -> dict[str, Any]:
    ratios: list[float] = []
    pixels = 0
    for index in selected:
        obs = result.observations[index]
        carved_count = int(np.count_nonzero(obs.carved_internal_holes))
        track_count = int(np.count_nonzero(obs.track_mask))
        pixels += carved_count
        ratios.append(carved_count / max(1.0, float(track_count)))
    return {
        "carved_internal_hole_pixels": pixels,
        "carved_internal_hole_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "carved_internal_hole_max_ratio": float(np.max(ratios)) if ratios else 0.0,
    }


def compute_internal_bg_residue_qa(result: AnalysisResult, selected: list[int]) -> dict[str, Any]:
    threshold = int(result.params.get("internal_hole_threshold", 55))
    mode = str(result.params.get("internal_hole_mode", "conservative"))
    detect_mode = "conservative" if mode == "off" else mode
    ratios: list[float] = []
    pixels = 0
    visible_pixels = 0
    for index in selected:
        obs = result.observations[index]
        visible = obs.alpha_mask & obs.track_mask
        visible_count = int(np.count_nonzero(visible))
        if visible_count == 0:
            continue
        seed_bg, _ = internal_bg_candidate_masks(result.frames[index], result.bg_color, threshold, detect_mode)
        residue = visible & seed_bg
        residue_count = int(np.count_nonzero(residue))
        pixels += residue_count
        visible_pixels += visible_count
        ratios.append(residue_count / max(1.0, float(visible_count)))

    mean_ratio = float(np.mean(ratios)) if ratios else 0.0
    max_ratio = float(np.max(ratios)) if ratios else 0.0
    return {
        "internal_bg_residue_ratio": mean_ratio,
        "internal_bg_residue_max_ratio": max_ratio,
        "internal_bg_residue_pixels": pixels,
        "internal_bg_visible_pixels": visible_pixels,
        "internal_bg_residue_fail": bool(mean_ratio > 0.003),
    }


def video_motion_qa_gates(qa: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        "internal_bg_residue_ratio": {
            "max": 0.003,
            "actual": float(qa.get("internal_bg_residue_ratio", 1.0)),
            "pass": float(qa.get("internal_bg_residue_ratio", 1.0)) <= 0.003,
        },
        "internal_alpha_hole_ratio": {
            "max": 0.006,
            "actual": float(qa.get("internal_alpha_hole_ratio", 1.0)),
            "pass": float(qa.get("internal_alpha_hole_ratio", 1.0)) <= 0.006,
        },
        "internal_alpha_hole_max_ratio": {
            "max": 0.015,
            "actual": float(qa.get("internal_alpha_hole_max_ratio", 1.0)),
            "pass": float(qa.get("internal_alpha_hole_max_ratio", 1.0)) <= 0.015,
        },
    }


def save_mask_layer_debug(result: AnalysisResult, selected: list[int], output_dir: Path) -> None:
    ensure_dir(output_dir)
    for old_file in output_dir.glob("mask-layers-*.png"):
        old_file.unlink()
    for slot, index in enumerate(selected, start=1):
        obs = result.observations[index]
        frame = Image.fromarray(result.frames[index]).convert("RGB")
        max_w = 260
        scale = max_w / frame.width
        thumb_size = (max_w, max(1, int(round(frame.height * scale))))
        frame = frame.resize(thumb_size, Image.Resampling.LANCZOS)

        def mask_img(mask: np.ndarray, label: str) -> Image.Image:
            img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(thumb_size, Image.Resampling.NEAREST).convert("RGB")
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 88, 20), fill=(0, 0, 0))
            draw.text((5, 4), label, fill=(255, 255, 255))
            return img

        carved_overlay = frame.copy().convert("RGBA")
        if np.any(obs.carved_internal_holes):
            carved_img = Image.fromarray((obs.carved_internal_holes.astype(np.uint8) * 190), mode="L").resize(
                thumb_size, Image.Resampling.NEAREST
            )
            blue = Image.new("RGBA", thumb_size, (32, 112, 255, 0))
            blue.putalpha(carved_img)
            carved_overlay.alpha_composite(blue)
        draw = ImageDraw.Draw(carved_overlay)
        draw.rectangle((0, 0, 106, 20), fill=(0, 0, 0, 255))
        draw.text((5, 4), "carved holes", fill=(255, 255, 255, 255))

        hole_overlay = frame.copy().convert("RGBA")
        holes = obs.track_mask & (~obs.alpha_mask) & (~obs.carved_internal_holes)
        if np.any(holes):
            hole_img = Image.fromarray((holes.astype(np.uint8) * 190), mode="L").resize(thumb_size, Image.Resampling.NEAREST)
            red = Image.new("RGBA", thumb_size, (255, 32, 32, 0))
            red.putalpha(hole_img)
            hole_overlay.alpha_composite(red)
        draw = ImageDraw.Draw(hole_overlay)
        draw.rectangle((0, 0, 104, 20), fill=(0, 0, 0, 255))
        draw.text((5, 4), "alpha holes", fill=(255, 255, 255, 255))

        tiles = [
            frame,
            mask_img(obs.alpha_mask, "alpha"),
            mask_img(obs.detail_mask, "detail"),
            mask_img(obs.track_mask, "track"),
            carved_overlay.convert("RGB"),
            hole_overlay.convert("RGB"),
        ]
        canvas = Image.new("RGB", (thumb_size[0] * len(tiles), thumb_size[1]), (20, 22, 26))
        for tile_i, tile in enumerate(tiles):
            canvas.paste(tile, (tile_i * thumb_size[0], 0))
        canvas.save(output_dir / f"mask-layers-{slot:03d}-src-{index:06d}.png")


def extract_outputs(
    result: AnalysisResult,
    source_video: Path,
    output_dir: Path,
    frame_count: int,
    cell_size: int,
    fit_scale: float,
    duration: int,
    anchor_mode: str,
    soft_edge_radius: int,
    soft_alpha: bool,
    debug_mask_layers: bool,
    provenance: dict[str, Any],
) -> Path:
    ensure_dir(output_dir)
    ensure_dir(output_dir / "frames")
    selected, phases = select_phase_frames(result, frame_count)
    frames, details, geometry = normalize_selected_frames(
        result,
        selected,
        phases,
        cell_size,
        fit_scale,
        anchor_mode,
        soft_edge_radius,
        soft_alpha,
    )
    sheet = compose_sheet(frames, 1, len(frames), cell_size)
    sheet.save(output_dir / "sheet-transparent.png")
    save_transparent_gif(frames, output_dir / "animation.gif", duration)
    save_contact_sheet(frames, details, output_dir / "contact-sheet.png")
    save_anchor_overlay_gif(result, selected, output_dir / "anchor-overlay.gif", duration)
    save_motion_graph(result, output_dir / "motion-graph.png", selected_indices=selected, cycle=result.cycle)
    save_similarity_heatmap(result.similarity, output_dir / "similarity-heatmap.png")
    if debug_mask_layers:
        save_mask_layer_debug(result, selected, output_dir / "mask-layers")
    for slot, frame in enumerate(frames, start=1):
        frame.save(output_dir / "frames" / f"frame-{slot:03d}.png")

    qa = compute_jitter_scores(result, selected, geometry)
    alpha_qa = compute_hole_leak_qa(result, selected)
    internal_alpha_qa = compute_internal_alpha_hole_qa(result, selected)
    carved_hole_qa = compute_carved_internal_hole_qa(result, selected)
    internal_bg_residue_qa = compute_internal_bg_residue_qa(result, selected)
    soft_ratios = [float(item.get("edge_soft_pixel_ratio", 0.0)) for item in details]
    spill_scores = [float(item.get("green_spill_score", 0.0)) for item in details]
    qa.update(alpha_qa)
    qa.update(internal_alpha_qa)
    qa.update(carved_hole_qa)
    qa.update(internal_bg_residue_qa)
    qa["edge_soft_pixel_ratio"] = float(np.mean(soft_ratios)) if soft_ratios else 0.0
    qa["green_spill_score"] = float(np.mean(spill_scores)) if spill_scores else 0.0
    qa_gates = video_motion_qa_gates(qa)
    meta = {
        "version": 2,
        "source_video": str(source_video.resolve()),
        "fps": result.fps,
        "bg_color": color_to_hex(result.bg_color),
        "requested_bg_color": result.params.get("requested_bg_color", color_to_hex(result.bg_color)),
        "observed_bg_color": result.params.get("observed_bg_color", color_to_hex(result.bg_color)),
        "segmentation_mode": result.params.get("segmentation_mode", "edge_safe"),
        "effective_threshold": int(result.params.get("effective_threshold", 0)),
        "internal_hole_mode": result.params.get("internal_hole_mode", "conservative"),
        "internal_hole_threshold": int(result.params.get("internal_hole_threshold", 55)),
        "max_internal_hole_area_ratio": float(result.params.get("max_internal_hole_area_ratio", 0.06)),
        "alpha_mode": "soft" if soft_alpha else "hard",
        "soft_edge_radius": soft_edge_radius,
        "detail_threshold": int(result.params.get("detail_threshold", 0)),
        "loop": True,
        "cycle": result.cycle,
        "selected_frame_indices": selected,
        "selected_phases": phases,
        "geometry": geometry,
        "qa": qa,
        "qa_gates": qa_gates,
        "frames": details,
        "params": result.params,
    }
    meta_path = output_dir / "sprite-meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pipeline_meta = {
        "version": 2,
        "pipeline": "video_motion",
        "source_video": str(source_video.resolve()),
        "provider": provenance.get("provider", ""),
        "model_version": provenance.get("model_version", ""),
        "submit_id": provenance.get("submit_id", ""),
        "prompt": provenance.get("prompt", ""),
        "command": provenance.get("command", ""),
        "fps": result.fps,
        "bg_color": color_to_hex(result.bg_color),
        "requested_bg_color": result.params.get("requested_bg_color", color_to_hex(result.bg_color)),
        "observed_bg_color": result.params.get("observed_bg_color", color_to_hex(result.bg_color)),
        "segmentation_mode": result.params.get("segmentation_mode", "edge_safe"),
        "effective_threshold": int(result.params.get("effective_threshold", 0)),
        "internal_hole_mode": result.params.get("internal_hole_mode", "conservative"),
        "internal_hole_threshold": int(result.params.get("internal_hole_threshold", 55)),
        "max_internal_hole_area_ratio": float(result.params.get("max_internal_hole_area_ratio", 0.06)),
        "alpha_mode": "soft" if soft_alpha else "hard",
        "soft_edge_radius": soft_edge_radius,
        "loop": True,
        "cycle": result.cycle,
        "selected_frame_indices": selected,
        "selected_phases": phases,
        "geometry": geometry,
        "qa": qa,
        "qa_gates": qa_gates,
        "outputs": {
            "sheet": "sheet-transparent.png",
            "animation": "animation.gif",
            "frames_dir": "frames",
            "contact_sheet": "contact-sheet.png",
            "anchor_overlay": "anchor-overlay.gif",
            "motion_graph": "motion-graph.png",
            "similarity_heatmap": "similarity-heatmap.png",
            "sprite_meta": "sprite-meta.json",
        },
        "params": result.params,
    }
    (output_dir / "pipeline-meta.json").write_text(json.dumps(pipeline_meta, indent=2), encoding="utf-8")
    save_analysis(result, source_video, output_dir)
    return meta_path


def load_analysis_input(analysis_path: Path) -> dict[str, Any]:
    return json.loads(analysis_path.read_text(encoding="utf-8"))


def build_common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, type=Path, help="Source animation video.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bg-color", type=parse_color, default=parse_color("#00FF00"))
    parser.add_argument("--threshold", type=int, default=90)
    parser.add_argument("--segmentation-mode", choices=["edge_safe", "legacy"], default="edge_safe")
    parser.add_argument("--max-effective-threshold", type=int, default=140)
    parser.add_argument("--internal-hole-mode", choices=["off", "conservative", "aggressive"], default="conservative")
    parser.add_argument("--internal-hole-threshold", type=int, default=55)
    parser.add_argument("--min-internal-hole-area", type=int, default=12)
    parser.add_argument("--max-internal-hole-area-ratio", type=float, default=0.06)
    parser.add_argument("--detail-threshold-delta", type=int, default=35)
    parser.add_argument("--morph-kernel", type=int, default=3)
    parser.add_argument("--min-component-area", type=int, default=80)
    parser.add_argument("--attach-distance", type=float, default=48.0)
    parser.add_argument("--feature-size", type=int, default=64)
    parser.add_argument("--anchor", choices=["feet", "center"], default="feet")
    parser.add_argument("--min-cycle-seconds", type=float, default=0.80)
    parser.add_argument("--max-cycle-seconds", type=float, default=2.40)
    parser.add_argument("--skip-edge-ratio", type=float, default=0.08)
    parser.add_argument("--debug-mask-layers", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analyze a video and write analysis diagnostics.")
    build_common_parser(analyze)

    extract = subparsers.add_parser("extract", help="Extract a phase-aware sprite sheet from a video.")
    build_common_parser(extract)
    extract.add_argument("--analysis", type=Path, help="Optional existing analysis.json; params are reused when present.")
    extract.add_argument("--frames", type=int, default=8)
    extract.add_argument("--cell-size", type=int, default=256)
    extract.add_argument("--fit-scale", type=float, default=0.86)
    extract.add_argument("--duration", type=int, default=120)
    extract.add_argument("--soft-edge-radius", type=int, default=4)
    extract.add_argument("--disable-soft-alpha", action="store_true")
    extract.add_argument("--prompt-file", type=Path)
    extract.add_argument("--provider", default="external_video")
    extract.add_argument("--model-version", default="")
    extract.add_argument("--submit-id", default="")
    extract.add_argument("--command-file", type=Path)
    return parser


def args_to_analysis_result(args: argparse.Namespace) -> AnalysisResult:
    return analyze_video(
        input_path=args.input,
        bg_color_arg=args.bg_color,
        threshold=args.threshold,
        detail_threshold_delta=args.detail_threshold_delta,
        morph_kernel=args.morph_kernel,
        min_component_area=args.min_component_area,
        attach_distance=args.attach_distance,
        feature_size=args.feature_size,
        anchor_mode=args.anchor,
        min_cycle_seconds=args.min_cycle_seconds,
        max_cycle_seconds=args.max_cycle_seconds,
        skip_edge_ratio=args.skip_edge_ratio,
        segmentation_mode=args.segmentation_mode,
        max_effective_threshold=args.max_effective_threshold,
        internal_hole_mode=args.internal_hole_mode,
        internal_hole_threshold=args.internal_hole_threshold,
        min_internal_hole_area=args.min_internal_hole_area,
        max_internal_hole_area_ratio=args.max_internal_hole_area_ratio,
    )


def apply_analysis_defaults(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    params = payload.get("params") or {}
    if "bg_color" in params:
        args.bg_color = parse_color(params.get("requested_bg_color", params["bg_color"]))
    for name in [
        "threshold",
        "segmentation_mode",
        "max_effective_threshold",
        "internal_hole_mode",
        "internal_hole_threshold",
        "min_internal_hole_area",
        "max_internal_hole_area_ratio",
        "detail_threshold_delta",
        "morph_kernel",
        "min_component_area",
        "attach_distance",
        "feature_size",
        "min_cycle_seconds",
        "max_cycle_seconds",
        "skip_edge_ratio",
    ]:
        if name in params:
            setattr(args, name, params[name])
    if "anchor_mode" in params:
        args.anchor = params["anchor_mode"]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        result = args_to_analysis_result(args)
        path = save_analysis(result, args.input, args.output_dir, debug_mask_layers=args.debug_mask_layers)
        print(str(path.resolve()))
        return

    if args.command == "extract":
        if args.analysis:
            payload = load_analysis_input(args.analysis)
            apply_analysis_defaults(args, payload)
        result = args_to_analysis_result(args)
        provenance = {
            "provider": args.provider,
            "model_version": args.model_version,
            "submit_id": args.submit_id,
            "prompt": args.prompt_file.read_text(encoding="utf-8") if args.prompt_file and args.prompt_file.exists() else "",
            "command": args.command_file.read_text(encoding="utf-8") if args.command_file and args.command_file.exists() else "",
        }
        path = extract_outputs(
            result,
            source_video=args.input,
            output_dir=args.output_dir,
            frame_count=args.frames,
            cell_size=args.cell_size,
            fit_scale=args.fit_scale,
            duration=args.duration,
            anchor_mode=args.anchor,
            soft_edge_radius=args.soft_edge_radius,
            soft_alpha=not args.disable_soft_alpha,
            debug_mask_layers=args.debug_mask_layers,
            provenance=provenance,
        )
        print(str(path.resolve()))
        return


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
