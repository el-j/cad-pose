# Linux AR camera demo

A native Linux demo that opens a V4L2 camera, runs `cad-pose` visual tracking, and overlays a green cube above the printed marker.

## Prerequisites

- A Linux desktop with a webcam and V4L2 access (normally `/dev/video0`).
- Rust 1.100.1 or newer.
- X11 or Wayland development/runtime support for `minifb`.
- Permission to access the camera device. On many distributions this is the `video` group.

No OpenCV is required.

## Run

From the repository root:

```bash
cargo run --release --manifest-path apps/linux/Cargo.toml
```

Useful options:

```bash
cargo run --release --manifest-path apps/linux/Cargo.toml -- \
  --camera 0 --width 640 --height 480 --fps 30 \
  --marker-mm 80 --fov 65
```

- `--camera`: V4L2 camera index.
- `--width`, `--height`, `--fps`: requested capture format. The closest supported format is used.
- `--marker-mm`: physical size of the printed dark square.
- `--fov`: estimated horizontal field of view in degrees. Calibrated intrinsics are recommended for accurate metric pose.

Keyboard controls:

- `R`: reset the tracker to search for a new initial lock.
- `Esc`: quit.

## Expected behavior

The title bar reports state, marker detection, pose-fit RMSE, projected marker area, light
estimate, feature count, and plane count. After the marker is detected, the wireframe cube should
remain attached while the camera moves around it.

If it does not lock:

- Increase ambient light and remove reflections.
- Confirm the dark square is exactly 80 mm.
- Keep all four edges and the white border visible.
- Move the camera closer, then more slowly.
- Adjust `--fov`; inaccurate calibration changes position and scale.
- Try another camera index or inspect `/dev/video*` availability.
