# cad-pose Android CameraX demo

This is a minimal native Android demonstration of live grayscale tracking. CameraX sends the
`ImageProxy` Y plane to the Rust JNI bridge without converting it to RGB. The Kotlin overlay
projects the cube returned by `DemoTracker` over CameraX `PreviewView`. The on-screen status
includes v0.3 pose-fit RMSE and marker-area diagnostics.

## Which `cad-pose` version is used?

The app intentionally does **not** use the released crates.io package. Its dependency chain is:

```text
Android app -> android-rust JNI crate -> native-demo-core -> ../../../cad-pose
```

Both Rust demo crates use local `path` dependencies. Rebuilding the APK therefore tests the
current repository source on `main`, including changes that have not been published yet. This is
the recommended way to validate a crate change on a physical device before tagging a release.

## What this demo does

This app demonstrates one narrow but important part of an AR pipeline: given a known physical
target, estimate the camera's 6DoF pose relative to it and project CAD-space geometry into the
live camera image.

The green wireframe is an 80 mm cube drawn relative to the printed square. It is **not** an object
placed freely in the room:

1. Print `marker-80mm.svg` at exactly 100% and keep the entire dark square and white border visible.
2. Point the camera at the marker. `SEARCHING` changes to `TRACKING MARKER`.
3. Move the phone left, right, closer, or farther away while keeping the marker visible. The
   cube should stay attached to the marker and expose the expected sides as the viewing angle changes.
4. You cannot view "under" the marker. The cube extends from the marker's plane toward the camera.
   Looking behind or underneath the paper is outside the demo's visible reference setup.
5. Once the marker leaves the image, the status changes to `TRACKING VISUAL FALLBACK`. The
   internal visual-inertial tracker may continue briefly, but it is only a relative fallback and
   can drift. This does not create a persistent world map.

The in-app guide can be hidden or shown by tapping the screen. Home/backgrounding the app resets
tracking; reopening or returning to the app searches for the marker again.

Use the top controls to run each supplied scenario:

- `Test: ...` selects single, moving, multiple, continuity, or marker-loss guidance.
- `Guide` restores the scenario instructions.
- `Reset` discards the tracker state and starts a new initial lock.
- Tap the camera preview to request autofocus and auto-exposure metering at that point.

The multi-marker demo renders every detected candidate: the continuity-selected cube is green and
other candidates are amber. Multiple equal unidentified quads intentionally report ambiguity.
Identified product markers should supply stable IDs and per-marker 3D layouts rather than rely on
the anonymous quad demo.

## What this demo is not

- It is not ARCore, ARKit, Visual SLAM, or room mapping.
- It does not reconstruct room surfaces or create a persistent coordinate system.
- It does not provide occlusion, collision, lighting estimation for realistic rendering, or
  arbitrary "tap to place" interaction.
- It does not recognize a CAD part without a detector. Markerless initialization requires a
  separate detector that returns stable 2D keypoints mapped to 3D CAD points.
- It does not use Android's IMU samples or calibrated per-device camera intrinsics yet.

Those capabilities belong in the consuming application and platform integrations. `cad-pose`
provides the reusable geometry and optimization pieces: PnP initialization, CAD edge/pose
refinement, filtering, VIO primitives, and projection into camera space.

## Reading the overlay

- `TRACKING MARKER`: the square is visible and supplies a direct metric pose reference.
- `TRACKING VISUAL FALLBACK`: the session is continuing from visual motion without a currently
  visible marker; position/orientation may drift.
- `AMBIGUOUS MARKERS`: multiple similar unencoded quads are visible and the app will not guess.
- `MARKER TIMEOUT`: visual fallback exceeded the configured validated-marker age.
- `fit`: marker reprojection RMSE in pixels. Lower is better, but lighting and camera calibration
  still affect accuracy.
- `area`: projected marker area in pixels squared; a tiny value means the marker is too far or
  unreliable.
- `points` / `planes` / `light`: tracking diagnostics, not a complete room reconstruction.
- `camera`: `calibrated` means Camera2 intrinsic/distortion metadata was used; `estimated` is the
  FOV fallback.

## Build

Requirements:

- Android SDK 37 and NDK
- JDK 17 (`JAVA_HOME` must point to it)
- Rust with the Android targets installed
- `cargo-ndk` 4.1 or newer on `PATH`

On macOS the build script detects `~/Library/Android/sdk` and JDK 17 automatically. On
Linux, set `ANDROID_HOME`/`ANDROID_SDK_ROOT` if the SDK is not in `~/Android/Sdk`.

Build the four ABI libraries and debug APK:

```sh
cd apps/android
./scripts/build-android.sh
```

To build only the Rust libraries:

```sh
../android-rust/scripts/build-rust.sh
```

The output is `app/build/outputs/apk/debug/app-debug.apk`; install it with
`adb install -r app/build/outputs/apk/debug/app-debug.apk`. Grant camera permission on first run.

CI builds the same APK, and release workflows attach it to the GitHub release as a
debug artifact for easy device testing. Production applications must replace the debug
signing key and calibrated camera model before distribution.

Pressing Home or stopping the app resets the tracker. On the next frame after returning,
the app searches for the marker again.

## Marker

Print the [shared 80 mm marker SVG](../marker-80mm.svg) at 100% scale (disable “fit to page”).
The black square must be exactly 80 mm per side to match `MARKER_SIZE_METERS`.

The current CameraX intrinsics use a 60-degree horizontal-FOV approximation. Replace that with
calibrated camera intrinsics for a production application.
