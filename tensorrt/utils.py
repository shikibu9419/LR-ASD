"""Visualization utilities for LR-ASD active speaker detection."""

from __future__ import annotations
import cv2
import numpy as np
from typing import List, Tuple, Optional


def draw_dashed_line(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 10,
):
    """Draw a dashed line."""
    dist = ((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2) ** 0.5
    dashes = int(dist / dash_length)
    if dashes == 0:
        return
    for i in range(dashes):
        start = (
            int(pt1[0] + (pt2[0] - pt1[0]) * i / dashes),
            int(pt1[1] + (pt2[1] - pt1[1]) * i / dashes)
        )
        end = (
            int(pt1[0] + (pt2[0] - pt1[0]) * (i + 0.5) / dashes),
            int(pt1[1] + (pt2[1] - pt1[1]) * (i + 0.5) / dashes)
        )
        cv2.line(image, start, end, color, thickness)


def draw_dashed_rectangle(
    image: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 10,
):
    """Draw a dashed rectangle."""
    tl_tr = (bottom_right[0], top_left[1])
    bl_br = (top_left[0], bottom_right[1])
    draw_dashed_line(image, top_left, tl_tr, color, thickness, dash_length)
    draw_dashed_line(image, tl_tr, bottom_right, color, thickness, dash_length)
    draw_dashed_line(image, bottom_right, bl_br, color, thickness, dash_length)
    draw_dashed_line(image, bl_br, top_left, color, thickness, dash_length)


class FaceTrack:
    """Simple face tracking data structure."""
    
    def __init__(
        self,
        track_id: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        score: float = 0.0,
    ):
        self.track_id = track_id
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.score = score
    
    @property
    def center_x(self) -> int:
        return (self.x1 + self.x2) // 2
    
    @property
    def center_y(self) -> int:
        return (self.y1 + self.y2) // 2
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1


def visualize_asd(
    image: np.ndarray,
    face_tracks: List[FaceTrack],
    speaking_threshold: float = 0.0,
    elapsed_time: float = 0.0,
) -> np.ndarray:
    """
    Visualize LR-ASD active speaker detection results on image.
    
    Args:
        image: Input image (BGR)
        face_tracks: List of FaceTrack objects with speaking scores
        speaking_threshold: Threshold for determining active speaker (default: 0.0)
        elapsed_time: Elapsed time for FPS display
    
    Returns:
        Annotated image
    """
    debug_image = image.copy()
    
    for track in face_tracks:
        x1, y1, x2, y2 = track.x1, track.y1, track.x2, track.y2
        
        if track.score > speaking_threshold:
            color = (0, 255, 0)
            cv2.rectangle(debug_image, (x1, y1), (x2, y2), color, 2)
        else:
            color = (0, 0, 255)
            draw_dashed_rectangle(debug_image, (x1, y1), (x2, y2), color, 2)
        
        label = f"ASD:{track.score:.2f}"
        if track.track_id >= 0:
            label = f"ID:{track.track_id} {label}"
        
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(debug_image, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(debug_image, label, (x1, y1 - 4),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if elapsed_time > 0:
        fps = 1.0 / elapsed_time
        cv2.putText(debug_image, f"{elapsed_time*1000:.1f}ms ({fps:.1f}fps)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return debug_image


def crop_face_with_context(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    crop_scale: float = 0.4,
    output_size: int = 112,
) -> np.ndarray:
    """
    Crop face region with additional context padding.
    
    Args:
        image: Input image
        x1, y1, x2, y2: Face bounding box coordinates
        crop_scale: Scale factor for context padding (default: 0.4)
        output_size: Output face crop size (default: 112)
    
    Returns:
        Cropped and resized face image
    """
    h, w = image.shape[:2]
    
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    bs = max(x2 - x1, y2 - y1) / 2
    
    bsi = int(bs * (1 + 2 * crop_scale))
    
    padded = np.pad(
        image, 
        ((bsi, bsi), (bsi, bsi), (0, 0)) if len(image.shape) == 3 else ((bsi, bsi), (bsi, bsi)),
        mode='constant',
        constant_values=110
    )
    
    my = cy + bsi
    mx = cx + bsi
    
    face = padded[
        int(my - bs):int(my + bs * (1 + 2 * crop_scale)),
        int(mx - bs * (1 + crop_scale)):int(mx + bs * (1 + crop_scale))
    ]
    
    if face.size == 0:
        if len(image.shape) == 3:
            return np.zeros((output_size, output_size, 3), dtype=np.uint8)
        else:
            return np.zeros((output_size, output_size), dtype=np.uint8)
    
    face = cv2.resize(face, (output_size, output_size))
    
    return face


def extract_center_crop(
    face: np.ndarray,
    input_size: int = 224,
    output_size: int = 112,
) -> np.ndarray:
    """
    Extract center crop from face image (as done in Columbia_test.py).
    
    Args:
        face: Input face image
        input_size: Expected input size (default: 224)
        output_size: Output crop size (default: 112)
    
    Returns:
        Center-cropped face image
    """
    if face.shape[0] != input_size or face.shape[1] != input_size:
        face = cv2.resize(face, (input_size, input_size))
    
    offset = (input_size - output_size) // 2
    cropped = face[offset:offset + output_size, offset:offset + output_size]
    
    return cropped
