# Android Rust JNI bridge

Build from this directory with `cargo ndk -o ../android/app/src/main/jniLibs build --release`.
The targets and minimum platform are selected by `scripts/build-rust.sh`.

This crate is deliberately a thin `cdylib`. Tracking and image interpretation live in the
shared `native-demo-core` crate at `../native-demo-core`.
