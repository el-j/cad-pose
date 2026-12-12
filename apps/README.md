# Native AR demo apps

These source applications demonstrate the current `cad-pose` crate with a live room camera:

- [`android/`](android/) — native Android CameraX app. Kotlin owns camera/UI; Rust through JNI owns tracking.
- [`linux/`](linux/) — native Linux V4L2 camera app with a Rust framebuffer window.
- [`native-demo-core/`](native-demo-core/) — platform-neutral `ArSession` wrapper shared by both apps.

Neither app implements a separate pose algorithm. Both feed contiguous grayscale frames and intrinsics into the same `cad-pose` `ArSession`, then project the same 80 mm virtual cube from the resulting pose. Their status output also shows the latest marker reprojection RMSE and projected area so users can judge the quality of the lock.

The separately runnable [`markerless_pose.rs`](../examples/markerless_pose.rs) example demonstrates
the backend-independent v0.2 detector-to-CAD handoff, including correspondence and inlier diagnostics.

## First run

1. Open [`marker-80mm.svg`](marker-80mm.svg).
2. Print it at **100% / actual size**. Disable “fit to page,” and verify the black square is exactly **80 mm × 80 mm** with a ruler.
3. Keep the paper flat in a bright kitchen, office, or other room. Avoid glare and keep the white margin visible.
4. Build and launch either platform app below.
5. Point the camera at the marker. The status should move from searching to `Tracking`, and a green cube should lock to the paper.

The marker is deliberately only a dark square. The crate's quad detector locates it without a marker library or encoded payload; the printed physical size initializes metric scale.

## Accuracy note

The demos estimate camera intrinsics from a command-line/constant field-of-view. Replace that estimate with calibrated `fx`, `fy`, `cx`, and `cy` values for production accuracy.

## Linux

```bash
cargo run --release --manifest-path apps/linux/Cargo.toml
```

See [`linux/README.md`](linux/README.md) for camera, FOV, marker-size, and package prerequisites.

## Android

See [`android/README.md`](android/README.md) for Android Studio/SDK/NDK, Rust Android target, `cargo-ndk`, build, and device run instructions.
