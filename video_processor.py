"""Person detection, tracking, crop extraction, and CLIP embedding."""

import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO

from storage import CROPS_DIR, PROCESSED_DIR

YOLO_MODEL = "yolo26n.pt"
CLIP_MODEL = "openai/clip-vit-base-patch32"
OBJECT_CLASSES = {
    0: {"label": "Human", "color": (46, 204, 113), "hex": "#2ecc71"},
    1: {"label": "Bicycle", "color": (15, 196, 241), "hex": "#f1c40f"},
    2: {"label": "Car", "color": (255, 0, 0), "hex": "#0000ff"},
    3: {
        "label": "Motorcycle / Scooter",
        "color": (255, 0, 255),
        "hex": "#ff00ff",
    },
    5: {"label": "Bus", "color": (0, 165, 255), "hex": "#ffA500"},
    7: {"label": "Truck", "color": (255, 255, 0), "hex": "#00ffff"},
    9: {"label": "Traffic light", "color": (128, 0, 255), "hex": "#ff0080"},
    11: {"label": "Stop sign", "color": (0, 0, 255), "hex": "#ff0000"},
}
DEFAULT_CLASS_IDS = tuple(OBJECT_CLASSES)


def ensure_browser_compatible(
    video_path: str | Path, target_path: str | Path | None = None
) -> Path:
    """Transcode an MP4 to H.264 for browser playback, once per output file."""
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file does not exist: {source}")
    if target_path is None and source.stem.endswith("_browser"):
        return source

    target = (
        Path(target_path)
        if target_path is not None
        else source.with_name(f"{source.stem}_browser.mp4")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target.with_name(f"{target.stem}.tmp.mp4")

    import imageio_ffmpeg

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(source),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(temporary_path),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
        if completed.returncode != 0:
            details = completed.stderr[-2000:].strip()
            raise RuntimeError(
                f"Could not convert video to browser-compatible H.264: {details}"
            )
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise RuntimeError("Video conversion produced an empty output file.")
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def _load_yolo() -> YOLO:
    return YOLO(YOLO_MODEL)


@lru_cache(maxsize=1)
def _load_clip() -> tuple[CLIPModel, CLIPProcessor, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    return model, processor, device


def embed_images(images: list[Image.Image]) -> np.ndarray:
    if not images:
        return np.empty((0, 512), dtype=np.float32)
    model, processor, device = _load_clip()
    inputs = processor(images=images, return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        features = model.get_image_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features, dim=-1)
    return features.cpu().numpy().astype(np.float32)


def process_video(
    video_path: str | Path,
    video_id: str,
    progress: Callable[[float], None] | None = None,
    sample_interval_seconds: float = 1.0,
    class_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Track people through a video and return sampled crop embeddings."""
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file does not exist: {source}")
    if sample_interval_seconds <= 0:
        raise ValueError("Sampling interval must be greater than zero.")
    class_ids = list(DEFAULT_CLASS_IDS) if class_ids is None else class_ids
    if not class_ids:
        raise ValueError("Select at least one object category to analyze.")
    unsupported_classes = set(class_ids) - set(OBJECT_CLASSES)
    if unsupported_classes:
        raise ValueError(f"Unsupported object class IDs: {sorted(unsupported_classes)}")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open the video: {source.name}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The video has invalid dimensions, frame rate, or duration.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crop_dir = CROPS_DIR / video_id
    crop_dir.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / f"{video_id}_processing.mp4"
    browser_path = PROCESSED_DIR / f"{video_id}_browser.mp4"
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("OpenCV could not create the annotated MP4 output.")

    sample_every = max(1, round(fps * sample_interval_seconds))
    observations: list[dict[str, Any]] = []
    pending_crops: list[dict[str, Any]] = []

    def embed_pending_crops() -> None:
        if not pending_crops:
            return
        images = []
        for item in pending_crops:
            with Image.open(item["crop_path"]) as image:
                images.append(image.convert("RGB"))
        vectors = embed_images(images)
        observations.extend(
            {**item, "embedding": vector}
            for item, vector in zip(pending_crops, vectors)
        )
        pending_crops.clear()
    frame_number = 0
    try:
        detector = _load_yolo()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = detector.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=class_ids,
                verbose=False,
            )[0]
            boxes = result.boxes
            should_sample = frame_number % sample_every == 0
            if boxes is not None and len(boxes) > 0:
                coordinates = boxes.xyxy.cpu().numpy().astype(int)
                detected_classes = boxes.cls.cpu().numpy().astype(int)
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if boxes.id is not None
                    else [None] * len(coordinates)
                )
                for object_index, (box, track_id) in enumerate(
                    zip(coordinates, track_ids)
                ):
                    class_id = int(detected_classes[object_index])
                    class_info = OBJECT_CLASSES[class_id]
                    x1, y1, x2, y2 = box.tolist()
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if class_id == 0 and should_sample and x2 > x1 and y2 > y1:
                        crop = frame[y1:y2, x1:x2].copy()
                        crop_name = (
                            f"frame_{frame_number:08d}_person_{object_index:03d}.jpg"
                        )
                        crop_path = crop_dir / crop_name
                        if not cv2.imwrite(str(crop_path), crop):
                            raise OSError(f"Could not save person crop: {crop_path}")
                        pending_crops.append(
                            {
                                "timestamp": frame_number / fps,
                                "frame_number": frame_number,
                                "track_id": (
                                    int(track_id) if track_id is not None else None
                                ),
                                "bbox": [x1, y1, x2, y2],
                                "crop_path": str(crop_path),
                            }
                        )
                        if len(pending_crops) >= 32:
                            embed_pending_crops()
                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2), class_info["color"], 2
                    )
                    label = class_info["label"]
                    if track_id is not None:
                        label = f"{label} {track_id}"
                    cv2.putText(
                        frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, class_info["color"], 2,
                    )
            writer.write(frame)
            frame_number += 1
            if progress and frame_number % max(1, round(fps)) == 0:
                progress(min(frame_number / frame_count, 1.0))

        embed_pending_crops()
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        writer.release()

    if frame_number == 0:
        output_path.unlink(missing_ok=True)
        raise ValueError("The uploaded video contains no readable frames.")
    try:
        ensure_browser_compatible(output_path, browser_path)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise
    output_path.unlink(missing_ok=True)
    if progress:
        progress(1.0)
    return {
        "processed_path": str(browser_path),
        "duration": frame_number / fps,
        "frame_count": frame_number,
        "detections": observations,
    }
