"""
Build voxel samples and linear / angular velocity targets from a sequence for a single time window and save them to a .npz file.

Usage: python make_samples_vel.py datasets/rpg_boxes_translation --windowlength 3 --crop 180 180
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tonic
from scipy.spatial.transform import Rotation

SENSOR_SIZE = (240, 180)  # (W, H) of the DAVIS240C sensor

def load_events(path):
    raw = np.loadtxt(path)
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("t", np.int64), ("p", np.int8)])
    events = np.zeros(len(raw), dtype=dtype)
    events["t"] = np.round(raw[:, 0] * 1e6)  # convert to microseconds
    events["x"] = raw[:, 1]
    events["y"] = raw[:, 2]
    events["p"] = raw[:, 3]
    return events

def center_crop(events, sensor_size=(240, 180), size=(180, 180)):
    """Keep events inside a centred size[0] x size[1] window and shift them to start at (0, 0)."""
    x0 = (sensor_size[0] - size[0]) // 2  # 30 for 240 -> 180
    y0 = (sensor_size[1] - size[1]) // 2  # 0 for 180 -> 180
    keep = ((events["x"] >= x0) & (events["x"] < x0 + size[0]) &
            (events["y"] >= y0) & (events["y"] < y0 + size[1]))
    cropped = events[keep].copy()
    cropped["x"] -= x0
    cropped["y"] -= y0
    return cropped

def load_groundtruth(path):
    raw = np.loadtxt(path)
    dtype = np.dtype([("x", np.float64), ("y", np.float64), ("z", np.float64),
                      ("qx", np.float64), ("qy", np.float64), ("qz", np.float64), ("qw", np.float64),
                      ("t", np.int64)])
    gt = np.zeros(len(raw), dtype=dtype)
    gt["t"] = np.round(raw[:, 0] * 1e6)  # convert to microseconds
    gt["x"] = raw[:, 1]
    gt["y"] = raw[:, 2]
    gt["z"] = raw[:, 3]
    gt["qx"] = raw[:, 4]
    gt["qy"] = raw[:, 5]
    gt["qz"] = raw[:, 6]
    gt["qw"] = raw[:, 7]
    return gt

def center_crop(events, size, sensor_size=SENSOR_SIZE):
    """Keep events inside a centred size[0] x size[1] (W x H) window and shift them so it starts at (0, 0)."""
    x0 = (sensor_size[0] - size[0]) // 2
    y0 = (sensor_size[1] - size[1]) // 2
    keep = ((events["x"] >= x0) & (events["x"] < x0 + size[0]) &
            (events["y"] >= y0) & (events["y"] < y0 + size[1]))
    cropped = events[keep].copy()
    cropped["x"] -= x0
    cropped["y"] -= y0
    return cropped

def make_samples(events, gt, windowlength, sensor_size=(*SENSOR_SIZE, 2), n_bins=10):
    """
    Build voxels and velocity targets over overlapping ground truth windows, one starting at every pose.

    Returns, with k the window length in ground truth intervals, dt = t[i+k] - t[i] in seconds and N = len(gt) - k:
      - voxels of shape (N, n_bins, 1, H, W) as float32
      - linear velocities (p[i+k] - p[i]) / dt of shape (N, 3), (vx, vy, vz) in the world frame, in m/s
      - angular velocities log(R[i]^T R[i+k]) / dt of shape (N, 3), (wx, wy, wz) in the body frame at the
        window start, in rad/s
    """
    to_voxel = tonic.transforms.ToVoxelGrid(sensor_size=sensor_size, n_time_bins=n_bins)
    empty_voxel = np.zeros((n_bins, 1, sensor_size[1], sensor_size[0]), dtype=np.float32)

    p = np.stack([gt[a] for a in ("x", "y", "z")], axis=1)  # (len(gt), 3)
    rot = Rotation.from_quat(np.stack([gt[a] for a in ("qx", "qy", "qz", "qw")], axis=1))  # scalar-last
    dt = (gt["t"][windowlength:] - gt["t"][:-windowlength]) * 1e-6  # seconds, (N,)
    if np.any(dt <= 0):
        raise ValueError("ground truth timestamps must be strictly increasing")

    slicer = tonic.slicers.SliceAtTimePoints(start_tw=gt["t"][:-windowlength], end_tw=gt["t"][windowlength:])
    events_sliced = slicer.slice(events, None)[0]
    X = np.stack([to_voxel(s).astype(np.float32)
                  if len(s) > 1 and s["t"][-1] > s["t"][0]
                  else empty_voxel
                  for s in events_sliced])
    v = (p[windowlength:] - p[:-windowlength]) / dt[:, None]  # mean linear velocity over k GT intervals
    rel = rot[:-windowlength].inv() * rot[windowlength:]  # rotation from window start to end, body frame
    w = rel.as_rotvec() / dt[:, None]  # mean angular velocity over k GT intervals
    return X, v, w

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="sequence directory containing events.txt and groundtruth.txt")
    parser.add_argument("-w", "--windowlength", type=int, required=True, help="number of ground truth intervals per sample")
    parser.add_argument("-o", "--output", type=Path,
                        help="output .npz path (default: samples/<dataset>_windowlength<windowlength>_6dofvel.npz, "
                             "with _<W>x<H> appended when --crop is given)")
    parser.add_argument("-c", "--crop", type=int, nargs=2, metavar=("W", "H"),
                        help=f"centre-crop the events to W x H pixels (sensor is {SENSOR_SIZE[0]}x{SENSOR_SIZE[1]})")
    args = parser.parse_args()

    if args.windowlength < 1:
        parser.error("--windowlength must be at least 1")
    if args.crop and not (0 < args.crop[0] <= SENSOR_SIZE[0] and 0 < args.crop[1] <= SENSOR_SIZE[1]):
        parser.error(f"--crop must be between 1x1 and {SENSOR_SIZE[0]}x{SENSOR_SIZE[1]}")
    size = tuple(args.crop) if args.crop else SENSOR_SIZE

    # np.loadtxt raises OSError on unreadable files and ValueError on malformed rows,
    # the column indexing raises IndexError on files with too few rows or columns
    load_errors = (OSError, ValueError, IndexError, MemoryError)

    gt_path = args.dataset / "groundtruth.txt"
    try:
        gt = load_groundtruth(gt_path)
    except load_errors as e:
        sys.exit(f"Failed to load {gt_path}: {e}")
    print("Successfully loaded the groundtruth")
    if args.windowlength >= len(gt):
        parser.error(f"--windowlength must be smaller than the {len(gt)} ground truth poses in {args.dataset}")

    events_path = args.dataset / "events.txt"
    try:
        events = load_events(events_path)
    except load_errors as e:
        sys.exit(f"Failed to load {events_path}: {e}")
    print("Successfully loaded the events")

    if args.crop:
        events = center_crop(events, size)
        print(f"Cropped the events to {size[0]}x{size[1]}")

    try:
        voxels, velocities, angular_velocities = make_samples(events, gt, args.windowlength, sensor_size=(*size, 2))
    except (ValueError, IndexError, MemoryError) as e:
        sys.exit(f"Failed to build voxels from {args.dataset}: {e}")
    if not voxels.any():
        sys.exit(f"Failed to build voxels from {args.dataset}: no events fall inside the ground truth windows")

    crop_suffix = f"_{size[0]}x{size[1]}" if args.crop else ""
    output = args.output or (Path("samples") / f"{args.dataset.resolve().name}_windowlength{args.windowlength}"
                                               f"_6dofvel{crop_suffix}.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, voxels=voxels, velocities=velocities, angular_velocities=angular_velocities,
                        windowlength=args.windowlength, resolution=np.array(size))
    print(f"Saved {output}: voxels {voxels.shape}, velocities {velocities.shape}, "
          f"angular_velocities {angular_velocities.shape}")

if __name__ == "__main__":
    main()
