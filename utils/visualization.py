"""Render the final tracker IDs and boxes without changing tracking results."""
import colorsys
import configparser
from pathlib import Path

import cv2
import numpy as np


def sequence_fps(seq_dir, override=None):
    if override is not None:
        if not np.isfinite(override) or override <= 0:
            raise ValueError("Visualization FPS must be a finite positive number.")
        return float(override)
    ini = configparser.ConfigParser()
    ini.read(str(Path(seq_dir) / "seqinfo.ini"))
    fps = ini.getfloat("Sequence", "frameRate", fallback=30.0)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid frameRate in {seq_dir}/seqinfo.ini: {fps}")
    return fps


def track_color(track_id):
    """Stable BGR color for an output ID, including ID zero."""
    rgb = colorsys.hsv_to_rgb((int(track_id) * 0.61803398875) % 1.0, 0.75, 1.0)
    return tuple(int(channel * 255) for channel in reversed(rgb))


class TrackingVisualizer:
    def __init__(self, outputs_dir, seq_dir, save_images=False, save_video=False,
                 fps=None, image_stride=1):
        if image_stride < 1:
            raise ValueError("Visualization image stride must be at least 1.")
        self.seq_name = Path(seq_dir).name
        self.image_dir = Path(outputs_dir) / "visualizations" / "images" / self.seq_name
        self.video_path = Path(outputs_dir) / "visualizations" / "videos" / f"{self.seq_name}.mp4"
        self.save_images = save_images
        self.save_video = save_video
        self.fps = sequence_fps(seq_dir, fps)
        self.image_stride = image_stride
        self.writer = None
        self.video_size = None
        self.frame_count = 0
        if save_images:
            self.image_dir.mkdir(parents=True, exist_ok=True)
        if save_video:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.writer is not None:
            self.writer.release()

    def write(self, rgb_image, boxes, track_ids, frame_id):
        # SeqDataset returns RGB; OpenCV encoders and drawing functions use BGR.
        canvas = cv2.cvtColor(np.asarray(rgb_image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        height, width = canvas.shape[:2]
        thickness = max(2, round(min(width, height) / 500))
        font_scale = max(0.5, min(width, height) / 1000)
        if len(boxes) != len(track_ids):
            raise ValueError("Visualization boxes and IDs must have equal length.")
        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, x2 = np.clip([x1, x2], 0, width - 1).tolist()
            y1, y2 = np.clip([y1, y2], 0, height - 1).tolist()
            color = track_color(track_id)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            label = f"ID {int(track_id)}"
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            label_y = max(text_h + 5, y1)
            cv2.rectangle(canvas, (x1, label_y - text_h - 5),
                          (min(width - 1, x1 + text_w + 6), min(height - 1, label_y + baseline)), color, -1)
            cv2.putText(canvas, label, (x1 + 3, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        title = f"{self.seq_name} | frame {frame_id} | tracks {len(track_ids)}"
        cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        if self.save_images and self.frame_count % self.image_stride == 0:
            image_path = self.image_dir / f"{frame_id:06d}.jpg"
            if not cv2.imwrite(str(image_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Failed to save visualization: {image_path}")
        if self.save_video:
            # MPEG-4 needs even dimensions. Pad instead of resizing the boxes.
            canvas = cv2.copyMakeBorder(canvas, 0, height % 2, 0, width % 2,
                                        cv2.BORDER_CONSTANT, value=(0, 0, 0))
            size = (canvas.shape[1], canvas.shape[0])
            if self.writer is None:
                self.video_size = size
                self.writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
                if not self.writer.isOpened():
                    raise OSError(f"Cannot open MP4 encoder: {self.video_path}")
            if size != self.video_size:
                raise ValueError(f"Frame size changed in sequence {self.seq_name}: {size} != {self.video_size}")
            self.writer.write(canvas)
        self.frame_count += 1


def inference_output_options(config):
    """Options shared by evaluation and submission, including training-time eval."""
    return {
        "save_images": config.get("SAVE_TRACK_IMAGES", False),
        "save_video": config.get("SAVE_TRACK_VIDEO", False),
        "visualization_fps": config.get("VISUALIZATION_FPS"),
        "visualization_image_stride": config.get("VISUALIZATION_IMAGE_STRIDE", 1),
        "max_frames": config.get("INFERENCE_MAX_FRAMES", 0),
        "num_workers": config.get("NUM_WORKERS", 4),
        "temporal_detr": config.get("TEMPORAL_DETR", False),
    }
