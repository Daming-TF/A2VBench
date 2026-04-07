from math import ceil, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import subprocess
import shutil
import tqdm

import cv2
import numpy as np


Test_list = {
    "LTX2--wo_ref": "/root/autodl-tmp/outputs/ltx2/MochaBenchMark/wo_ref_image",
    "LTX2--w_ref": "/root/autodl-tmp/outputs/ltx2/MochaBenchMark/ref_image",
    "LTX2.3--wo_ref": "/root/autodl-tmp/outputs/ltx2_3/MochaBenchMark/wo_ref_image",
    "LTX2.3--w_ref": "/root/autodl-tmp/outputs/ltx2_3/MochaBenchMark/ref_image",
}
VIDEODIR = "/root/autodl-tmp/project/MoChaBench/benchmark/speeches"
OUTDIR = "/root/autodl-tmp/outputs/concat_video"

# Label style controls (increase LABEL_SCALE_MULTIPLIER to make text larger)
LABEL_SCALE_MULTIPLIER = 1.8


def _collect_relative_mp4s(root: Path) -> Dict[str, Path]:
    """Map each mp4 to a root-relative key so different model outputs can be aligned."""
    mapping: Dict[str, Path] = {}
    for path in root.rglob("*.mp4"):
        rel = path.relative_to(root).as_posix()
        mapping[rel] = path
    return mapping


def _draw_label(frame: np.ndarray, label: str) -> np.ndarray:
    """Draw a readable top-left label for each model tile."""
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_scale = max(0.5, min(out.shape[0], out.shape[1]) / 900.0)
    scale = base_scale * LABEL_SCALE_MULTIPLIER
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

    margin = max(8, int(round(8 * LABEL_SCALE_MULTIPLIER)))
    pad = max(6, int(round(6 * LABEL_SCALE_MULTIPLIER)))
    x, y = margin, margin
    cv2.rectangle(out, (x - pad, y - pad), (x + tw + pad, y + th + baseline + pad), (0, 0, 0), -1)
    cv2.putText(out, label, (x, y + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _make_grid(frames: List[np.ndarray]) -> np.ndarray:
    """Pack N frames into a near-square grid canvas."""
    n = len(frames)
    cols = int(ceil(sqrt(n)))
    rows = int(ceil(n / cols))

    tile_h, tile_w = frames[0].shape[:2]
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for idx, frame in enumerate(frames):
        r, c = divmod(idx, cols)
        y1, y2 = r * tile_h, (r + 1) * tile_h
        x1, x2 = c * tile_w, (c + 1) * tile_w
        canvas[y1:y2, x1:x2] = frame
    return canvas


def _resolve_audio_path(audio_root: Path, rel_video_path: str) -> Optional[Path]:
    rel = Path(rel_video_path)
    base_dir = audio_root / rel.parent
    stem = rel.stem

    candidates = [
        base_dir / f"{stem}_speech.wav",
        base_dir / f"{stem}.wav",
        base_dir / f"{stem}.mp3",
        base_dir / f"{stem}.m4a",
        base_dir / f"{stem}.aac",
    ]

    for p in candidates:
        if p.exists():
            return p

    for p in sorted(base_dir.glob(f"{stem}*")):
        if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".aac"}:
            return p
    return None 


def _concat_one_sample(model_items: List[Tuple[str, Path]], out_path: Path, audio_path: Optional[Path]) -> bool:
    """Concatenate same-sample videos from multiple models into one labeled grid video."""
    caps = [(name, cv2.VideoCapture(str(path))) for name, path in model_items]
    if any(not cap.isOpened() for _, cap in caps):
        for _, cap in caps:
            cap.release()
        return False

    fps_candidates = [cap.get(cv2.CAP_PROP_FPS) for _, cap in caps]
    fps_valid = [fps for fps in fps_candidates if fps and fps > 1e-6]
    fps = min(fps_valid) if fps_valid else 25.0

    ok, first_frame = caps[0][1].read()
    if not ok or first_frame is None:
        for _, cap in caps:
            cap.release()
        return False

    tile_h, tile_w = first_frame.shape[:2]
    caps[0][1].set(cv2.CAP_PROP_POS_FRAMES, 0)

    labeled_first = _draw_label(cv2.resize(first_frame, (tile_w, tile_h)), caps[0][0])
    grid_shape = _make_grid([labeled_first] * len(caps)).shape[:2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    silent_out = out_path.with_suffix(".video_only.mp4")
    writer = cv2.VideoWriter(
        str(silent_out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (grid_shape[1], grid_shape[0]),
    )

    if not writer.isOpened():
        for _, cap in caps:
            cap.release()
        return False

    wrote_frames = False
    try:
        reached_end = False
        while True:
            tiles = []
            for name, cap in caps:
                ok, frame = cap.read()
                if not ok or frame is None:
                    reached_end = True
                    break
                frame = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                tiles.append(_draw_label(frame, name))

            if reached_end:
                break

            canvas = _make_grid(tiles)
            writer.write(canvas)
            wrote_frames = True
    finally:
        writer.release()
        for _, cap in caps:
            cap.release()

    if not wrote_frames:
        silent_out.unlink(missing_ok=True)
        return False

    if audio_path is None or not audio_path.exists():
        print(f"[WARN] Audio not found, keeping silent video: {out_path.name}")
        shutil.move(str(silent_out), str(out_path))
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(silent_out),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    ret = subprocess.run(cmd)
    silent_out.unlink(missing_ok=True)
    return ret.returncode == 0


def main():
    model_roots = {name: Path(root) for name, root in Test_list.items()}
    for name, root in model_roots.items():
        if not root.exists():
            raise FileNotFoundError(f"Model '{name}' path not found: {root}")

    model_files = {name: _collect_relative_mp4s(root) for name, root in model_roots.items()}
    common_rel_paths = sorted(set.intersection(*(set(files.keys()) for files in model_files.values())))

    if not common_rel_paths:
        print("No common mp4 samples found across all model paths.")
        return

    out_root = Path(OUTDIR)
    out_root.mkdir(parents=True, exist_ok=True)
    audio_root = Path(VIDEODIR)

    done, failed = 0, 0
    for rel in tqdm.tqdm(common_rel_paths, desc="Processing samples"):
        inputs = [(name, model_files[name][rel]) for name in Test_list.keys()]
        out_path = out_root / rel
        audio_path = _resolve_audio_path(audio_root, rel)
        ok = _concat_one_sample(inputs, out_path, audio_path)
        if ok:
            done += 1
        else:
            failed += 1
            print(f"[WARN] Failed to concat: {rel}")

    print(f"Done. success={done}, failed={failed}, output={out_root}")


if __name__ == "__main__":
    main()