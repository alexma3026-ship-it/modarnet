"""Virtual turntable, second version: geometry from four symbol corners.

A pose is the symbol's corner quad in preview pixels (480 wide, 640 high, as in
recordings 003 and 002). The sharp module grid is warped onto the 960x1280
sensor, blurred there, area-resized to the preview, mapped to measured dark and
light levels, and given Gaussian noise. Blur sigma is in preview pixels.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc11"))
from train_qr import ECCS, module_grid  # noqa: E402

PREVIEW = (480, 640)  # width, height
SENSOR = (960, 1280)
BORDER = 4
CELL = 8
PAYLOAD = "RK3568-QR-01"


def symbol_modules(grid):
    return grid.shape[0] - 2 * BORDER


def quad_from_pose(cx, cy, ppm, rot_deg, top_bottom, left_right, modules):
    """Corner quad TL, TR, BR, BL from centre, module size, rotation, keystone.

    top_bottom is top edge length over bottom edge length; left_right likewise.
    """
    side = ppm * modules
    half = side / 2.0
    t = 2.0 / (1.0 + top_bottom)
    s = 2.0 / (1.0 + left_right)
    top = half * top_bottom * t
    bottom = half * t
    left = half * left_right * s
    right = half * s
    pts = np.array([
        [-top, -left],
        [top, -right],
        [bottom, right],
        [-bottom, left],
    ], dtype=np.float64)
    theta = np.deg2rad(rot_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return pts @ rot.T + np.array([cx, cy])


def pose_from_quad(quad, modules):
    quad = np.asarray(quad, dtype=np.float64)
    top = np.linalg.norm(quad[1] - quad[0])
    right = np.linalg.norm(quad[2] - quad[1])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    ppm = (top + right + bottom + left) / 4.0 / modules
    edge = quad[1] - quad[0]
    rot = float(np.degrees(np.arctan2(edge[1], edge[0])))
    center = quad.mean(axis=0)
    return {
        "cx": float(center[0]), "cy": float(center[1]), "ppm": float(ppm), "rot": rot,
        "top_bottom": float(top / max(bottom, 1e-6)),
        "left_right": float(left / max(right, 1e-6)),
    }


def module_centers(quad, modules):
    """Preview coordinates of every symbol module centre (row-major)."""
    src = np.array([[0, 0], [modules, 0], [modules, modules], [0, modules]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, np.asarray(quad, np.float32))
    grid = (np.stack(np.meshgrid(np.arange(modules), np.arange(modules)), -1)
            .reshape(-1, 1, 2).astype(np.float32) + 0.5)
    return cv2.perspectiveTransform(grid, matrix).reshape(modules, modules, 2)


def motion_kernel(length, angle_deg):
    """Line kernel in sensor pixels; length is in preview pixels."""
    size = int(np.ceil(length * 2.0)) | 1
    kernel = np.zeros((size, size), np.float32)
    c = size // 2
    dx = np.cos(np.deg2rad(angle_deg))
    dy = np.sin(np.deg2rad(angle_deg))
    for t in np.linspace(-length, length, max(int(length * 8), 2)):
        x = int(round(c + t * dx))
        y = int(round(c + t * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    return kernel / kernel.sum()


def render(grid, quad, blur, dark, light, noise, rng=None, gamma=1.0, white=255.0, jpeg=0,
           motion=0.0, motion_angle=0.0):
    """Return a 640x480 preview frame (height x width) for one pose.

    white above 255 is a gain before clipping (an overexposed screen). jpeg > 0
    re-encodes the frame at that quality, standing in for the mp4 recording.
    motion is the full length of a linear motion blur in preview pixels.
    """
    modules = symbol_modules(grid)
    sharp = cv2.resize(grid, (grid.shape[1] * CELL, grid.shape[0] * CELL),
                       interpolation=cv2.INTER_NEAREST)
    a = BORDER * CELL
    b = (BORDER + modules) * CELL
    src = np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)
    dst = (np.asarray(quad, np.float32) + 0.5) * 2.0 - 0.5
    matrix = cv2.getPerspectiveTransform(src, dst)
    sensor = cv2.warpPerspective(sharp, matrix, SENSOR, flags=cv2.INTER_AREA,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    sensor = sensor.astype(np.float32)
    if blur > 0:
        sensor = cv2.GaussianBlur(sensor, (0, 0), blur * 2.0)
    if motion > 0:
        sensor = cv2.filter2D(sensor, -1, motion_kernel(motion, motion_angle),
                              borderType=cv2.BORDER_REPLICATE)
    preview = cv2.resize(sensor, PREVIEW, interpolation=cv2.INTER_AREA) / 255.0
    if gamma != 1.0:
        preview = np.power(np.clip(preview, 0, 1), gamma)
    top = light if white <= 255.0 else white
    preview = dark + (top - dark) * preview
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        preview = preview + rng.normal(0.0, noise, preview.shape)
    out = np.clip(np.round(preview), 0, 255).astype(np.uint8)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out


def payload_grid(payload=PAYLOAD, ecc=None):
    return module_grid(payload, ECCS[0] if ecc is None else ecc)
