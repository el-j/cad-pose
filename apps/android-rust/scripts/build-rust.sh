#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CRATE_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
ANDROID_DIR=$(CDPATH= cd -- "$CRATE_DIR/../android" && pwd)

if [ -z "${ANDROID_HOME:-}" ]; then
  if [ -d "$HOME/Library/Android/sdk" ]; then
    ANDROID_HOME="$HOME/Library/Android/sdk"
  elif [ -d "$HOME/Android/Sdk" ]; then
    ANDROID_HOME="$HOME/Android/Sdk"
  fi
fi
if [ -n "${ANDROID_HOME:-}" ]; then
  export ANDROID_HOME
  export ANDROID_SDK_ROOT="$ANDROID_HOME"
fi

cd "$CRATE_DIR"
cargo +1.100.1 ndk \
  --target armeabi-v7a \
  --target arm64-v8a \
  --target x86 \
  --target x86_64 \
  --platform 26 \
  -o "$ANDROID_DIR/app/src/main/jniLibs" \
  build --release
