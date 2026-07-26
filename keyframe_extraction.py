"""Command-line keyframe extraction for the Video Retrieval Multimedia project.

This module migrates the core logic from ``KeyFrameExtraction.ipynb`` into a
reusable CLI.  The current implementation supports TransNetV2 scene detection
and centered keyframe sampling per detected scene.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from dataclasses import dataclass
from typing import Sequence

import cv2
from tqdm import tqdm

LOGGER = logging.getLogger("keyframe_extraction")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


class KeyframeExtractionError(RuntimeError):
    """Raised when keyframe extraction cannot continue safely."""


@dataclass(frozen=True)
class VideoProcessResult:
    """Summary for one processed video."""

    video_path: Path
    scenes: int
    keyframes: int
    output_dir: Path


class SceneDetectionModel(ABC):
    """Interface for scene detection backends."""

    @abstractmethod
    def detect_scenes(self, video_path: Path) -> list[tuple[int, int]]:
        """Return inclusive ``(start_frame, end_frame)`` scene boundaries."""


class TransNetSceneDetector(SceneDetectionModel):
    """TransNetV2 scene detector wrapper.

    The official TransNetV2 repository exposes ``TransNetV2`` from
    ``inference.transnetv2``.  Install it with ``pip install git+...`` or clone
    the repository and install it in editable mode before running this script.
    """

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        if device == "cpu":
            # Hide CUDA before TensorFlow initializes when CPU is requested.
            import os

            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

        try:
            # Package name used by the pip/GitHub installation.
            from transnetv2 import TransNetV2  # type: ignore
        except ImportError:
            try:
                # Layout used when running from a cloned TransNetV2 repository.
                from TransNetV2.inference.transnetv2 import TransNetV2  # type: ignore
            except ImportError:
                try:
                    # Layout used by the original notebook after cloning the repo in Colab.
                    from inference.transnetv2 import TransNetV2  # type: ignore
                except ImportError as exc:
                    raise KeyframeExtractionError(
                        "TransNetV2 is not installed. Install it with:\n"
                        "  pip install git+https://github.com/soCzech/TransNetV2.git\n"
                        "or clone the repository and run `pip install -e .`."
                    ) from exc

        LOGGER.info("Loading TransNetV2 model on %s", device)
        self.model = TransNetV2()

    def detect_scenes(self, video_path: Path) -> list[tuple[int, int]]:
        """Detect scenes in ``video_path`` using TransNetV2."""
        LOGGER.info("Detecting scenes for %s", video_path.name)
        _, predictions, _ = self.model.predict_video(str(video_path))
        scenes = self.model.predictions_to_scenes(predictions)
        return [(int(start), int(end)) for start, end in scenes.tolist()]




def ensure_ffmpeg_available() -> None:
    """Ensure an ffmpeg executable is available for TransNetV2/ffmpeg-python.

    TransNetV2 uses ffmpeg-python, which launches an ``ffmpeg`` binary from
    PATH. The Python package ``ffmpeg-python`` is only a wrapper and does not
    ship the executable, so we use ``imageio-ffmpeg`` as a portable fallback.
    """
    import os
    import shutil

    if shutil.which("ffmpeg"):
        return

    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise KeyframeExtractionError(
            "ffmpeg executable was not found in PATH. Install ffmpeg system-wide "
            "or install the Python fallback with `pip install imageio-ffmpeg`."
        ) from exc

    ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not ffmpeg_exe.exists():
        raise KeyframeExtractionError(f"imageio-ffmpeg returned a missing ffmpeg path: {ffmpeg_exe}")

    # ffmpeg-python launches a command literally named "ffmpeg". On Windows,
    # imageio-ffmpeg ships a versioned executable such as
    # ffmpeg-win-x86_64-v7.1.exe, so create a local ffmpeg.exe copy as a shim.
    shim_dir = Path.cwd() / ".ffmpeg-bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    shim_path = shim_dir / shim_name
    if not shim_path.exists():
        import shutil as _shutil

        _shutil.copy2(ffmpeg_exe, shim_path)

    os.environ["PATH"] = str(shim_dir) + os.pathsep + str(ffmpeg_exe.parent) + os.pathsep + os.environ.get("PATH", "")
    LOGGER.debug("Added bundled ffmpeg to PATH: %s", shim_path)


def build_scene_detector(model_name: str, device: str) -> SceneDetectionModel:
    """Create a scene detector by model name.

    New models can be added by implementing ``SceneDetectionModel`` and adding a
    branch here or replacing this function with a registry.
    """
    normalized = model_name.lower().strip()
    if normalized == "transnet":
        return TransNetSceneDetector(device=device)
    raise KeyframeExtractionError(
        f"Unsupported model '{model_name}'. Currently supported models: transnet"
    )


def discover_videos(input_path: Path, recursive: bool = False) -> list[Path]:
    """Return sorted video files from a single video file or a directory.

    ``--input`` supports two modes:

    1. A single video file, for example ``video/L27_V001.mp4``.
    2. A directory containing many videos, for example ``video`` or ``videos``.

    When a directory is provided, every supported video extension in that
    directory is processed and each video receives its own output subdirectory.
    Use ``--recursive`` to include videos in nested subdirectories.
    """
    input_path = input_path.expanduser().resolve()

    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(VIDEO_EXTENSIONS))
            raise KeyframeExtractionError(
                f"Input file is not a supported video: {input_path}. Supported extensions: {supported}"
            )
        LOGGER.info("Input mode: single video file")
        return [input_path]

    if not input_path.is_dir():
        raise KeyframeExtractionError(f"Input path does not exist: {input_path}")

    LOGGER.info("Input mode: directory%s", " (recursive)" if recursive else "")
    pattern = "**/*" if recursive else "*"
    videos = sorted(
        p.resolve()
        for p in input_path.glob(pattern)
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise KeyframeExtractionError(
            f"No supported videos found in {input_path}. Supported extensions: {supported}"
        )
    return videos


def get_video_metadata(video_path: Path) -> dict[str, float | int]:
    """Read basic metadata from a video with OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise KeyframeExtractionError(f"Could not open video: {video_path}")
    metadata = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return metadata


def get_centered_frame_positions(
    start_frame: int, end_frame: int, keyframe_count: int
) -> list[int]:
    """Return evenly spaced centered frame positions inside a scene.

    This preserves the notebook behavior: frames are sampled away from scene
    boundaries using ``num_frames / (keyframe_count + 1)``.
    """
    num_frames = end_frame - start_frame + 1
    if num_frames <= 0:
        return []
    count = min(keyframe_count, num_frames)
    step = num_frames / (count + 1)
    positions = [int(start_frame + round(step * (i + 1))) for i in range(count)]
    return [min(max(pos, start_frame), end_frame) for pos in positions]


def output_subdir_for_video(output_dir: Path, video_path: Path) -> Path:
    """Return output directory for one video.

    The notebook saved frames under ``<save_root>/<video_stem>/`` and this CLI
    preserves that layout.
    """
    return output_dir / video_path.stem


def write_scene_metadata(save_dir: Path, scenes: Sequence[tuple[int, int]]) -> None:
    """Write ``scene_metadata.json`` compatible with the notebook output."""
    metadata = [
        {
            "scene_id": scene_idx,
            "start_frame": int(start_frame),
            "end_frame": int(end_frame),
            "num_frames": int(end_frame - start_frame + 1),
        }
        for scene_idx, (start_frame, end_frame) in enumerate(scenes)
    ]
    with (save_dir / "scene_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


def write_scenes_json(output_dir: Path, video_path: Path, scenes: Sequence[tuple[int, int]]) -> None:
    """Write raw scene boundaries using the notebook's ``scenes/<batch>/<id>.json`` style when possible."""
    scenes_dir = output_dir / "scenes"
    parts = video_path.stem.split("_", maxsplit=1)
    if len(parts) == 2:
        batch, video_id = parts
        scene_file = scenes_dir / batch / f"{video_id}.json"
    else:
        scene_file = scenes_dir / f"{video_path.stem}.json"
    scene_file.parent.mkdir(parents=True, exist_ok=True)
    with scene_file.open("w", encoding="utf-8") as f:
        json.dump([[int(s), int(e)] for s, e in scenes], f)


def extract_keyframes(
    video_path: Path,
    scenes: Sequence[tuple[int, int]],
    save_dir: Path,
    frames_per_scene: int,
    overwrite: bool = False,
) -> int:
    """Extract centered keyframes from scenes and return the number saved."""
    save_dir.mkdir(parents=True, exist_ok=True)
    existing_frames = list(save_dir.glob("scene_*.jpg"))
    if existing_frames and not overwrite:
        raise KeyframeExtractionError(
            f"Output already contains keyframes: {save_dir}. Use --overwrite to replace/add files."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise KeyframeExtractionError(f"Could not open video: {video_path}")

    saved = 0
    try:
        for scene_idx, (start_frame, end_frame) in enumerate(
            tqdm(scenes, desc=f"Extracting {video_path.name}", unit="scene", leave=False)
        ):
            positions = get_centered_frame_positions(start_frame, end_frame, frames_per_scene)
            for i, frame_num in enumerate(positions):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    LOGGER.warning(
                        "Could not read frame %s from %s", frame_num, video_path.name
                    )
                    continue
                filename = f"scene_{scene_idx:04d}_frame_{frame_num:06d}_{i}.jpg"
                if cv2.imwrite(str(save_dir / filename), frame):
                    saved += 1
                else:
                    LOGGER.warning("Could not write keyframe %s", save_dir / filename)
    finally:
        cap.release()

    return saved


def process_video(
    video_path: Path,
    output_dir: Path,
    detector: SceneDetectionModel,
    frames_per_scene: int,
    overwrite: bool,
) -> VideoProcessResult:
    """Run scene detection, metadata writing, and keyframe extraction for one video."""
    metadata = get_video_metadata(video_path)
    LOGGER.info(
        "Processing %s (%s frames, %.2f fps, %sx%s)",
        video_path.name,
        metadata["frame_count"],
        metadata["fps"],
        metadata["width"],
        metadata["height"],
    )
    scenes = detector.detect_scenes(video_path)
    if not scenes:
        LOGGER.warning("No scenes detected for %s; using the full video as one scene", video_path.name)
        frame_count = int(metadata["frame_count"])
        if frame_count <= 0:
            raise KeyframeExtractionError(f"No frames available in {video_path}")
        scenes = [(0, frame_count - 1)]

    write_scenes_json(output_dir, video_path, scenes)
    save_dir = output_subdir_for_video(output_dir, video_path)
    saved = extract_keyframes(video_path, scenes, save_dir, frames_per_scene, overwrite)
    write_scene_metadata(save_dir, scenes)
    LOGGER.info("%s finished: %s scenes, %s keyframes saved", video_path.name, len(scenes), saved)
    return VideoProcessResult(
        video_path=video_path,
        scenes=len(scenes),
        keyframes=saved,
        output_dir=save_dir,
    )


def process_videos(
    videos: Sequence[Path],
    output_dir: Path,
    detector: SceneDetectionModel,
    frames_per_scene: int,
    overwrite: bool,
) -> list[VideoProcessResult]:
    """Process one or more videos and return per-video summaries.

    This shared path supports both input modes:

    - ``--input`` is one video file.
    - ``--input`` is a directory containing multiple videos.

    For each video, output is written to ``<output>/<video_stem>/`` and raw
    scene JSON is written under ``<output>/scenes/``.
    """
    results: list[VideoProcessResult] = []
    for index, video_path in enumerate(tqdm(videos, desc="Videos", unit="video"), start=1):
        LOGGER.info("Current video %s/%s: %s", index, len(videos), video_path.name)
        result = process_video(
            video_path=video_path,
            output_dir=output_dir,
            detector=detector,
            frames_per_scene=frames_per_scene,
            overwrite=overwrite,
        )
        results.append(result)
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract keyframes from videos using scene detection."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to one video file or to a directory containing videos.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--model", required=True, choices=["transnet"], help="Keyframe extraction model."
    )
    parser.add_argument(
        "--frames-per-scene",
        required=True,
        type=int,
        help="Number of keyframes extracted for each detected scene. Minimum: 2.",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Device to use.")
    parser.add_argument("--recursive", action="store_true", help="Search input directory recursively.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into existing output folders.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    if args.frames_per_scene < 2:
        raise argparse.ArgumentTypeError("--frames-per-scene must be at least 2")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    try:
        args = parse_args(argv)
        logging.basicConfig(
            level=getattr(logging, args.log_level),
            format="%(asctime)s | %(levelname)s | %(message)s",
        )
        videos = discover_videos(args.input, recursive=args.recursive)
        ensure_ffmpeg_available()
        args.output.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Found %s video(s)", len(videos))
        for video in videos:
            LOGGER.info("Queued video: %s", video)
        detector = build_scene_detector(args.model, args.device)

        results = process_videos(
            videos=videos,
            output_dir=args.output,
            detector=detector,
            frames_per_scene=args.frames_per_scene,
            overwrite=args.overwrite,
        )
        total_scenes = sum(result.scenes for result in results)
        total_keyframes = sum(result.keyframes for result in results)
        LOGGER.info(
            "All done: %s video(s), %s scene(s), %s keyframe(s). Output: %s",
            len(results),
            total_scenes,
            total_keyframes,
            args.output,
        )
        return 0
    except argparse.ArgumentTypeError as exc:
        print(f"Argument error: {exc}", file=sys.stderr)
        return 2
    except KeyframeExtractionError as exc:
        LOGGER.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.error("Interrupted by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
