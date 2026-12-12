# cad-pose Android CameraX demo

This is a minimal native Android demonstration of live grayscale tracking. CameraX sends the
`ImageProxy` Y plane to the Rust JNI bridge without converting it to RGB. The Kotlin overlay
projects the cube returned by `DemoTracker` over CameraX `PreviewView`. The on-screen status
includes v0.2 pose-fit RMSE and marker-area diagnostics.

## Build

Requirements:

- Android SDK 36 and NDK
- JDK 17 (`JAVA_HOME` must point to it)
- Rust with the Android targets installed
- `- `cargo-ndk` 4.1 or newer on `PATH`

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
