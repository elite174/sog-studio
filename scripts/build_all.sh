#!/usr/bin/env bash
set -euo pipefail

SKIP_RUST=0
DEBUG_BUILD=0
INSTALL=0

for arg in "$@"; do
  case "$arg" in
    --skip-rust) SKIP_RUST=1 ;;
    --debug) DEBUG_BUILD=1 ;;
    --install) INSTALL=1 ;;
    -h|--help)
      echo "Usage: $0 [--skip-rust] [--debug] [--install]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BRUSH_DIR="$ROOT/third_party/brush"
ANDROID_DIR="$ROOT/android"
JNI_OUT="$ANDROID_DIR/app/src/main/jniLibs"

SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$SDK_DIR" && -f "$ANDROID_DIR/local.properties" ]]; then
  SDK_DIR="$(grep -E '^sdk\.dir=' "$ANDROID_DIR/local.properties" | head -n1 | cut -d'=' -f2- | sed 's/\\:/:/g; s/\\\\/\//g')"
fi
if [[ -z "$SDK_DIR" ]]; then
  for candidate in "$HOME/Android/Sdk" "$HOME/Library/Android/sdk"; do
    if [[ -d "$candidate" ]]; then
      SDK_DIR="$candidate"
      break
    fi
  done
fi
if [[ -z "$SDK_DIR" || ! -d "$SDK_DIR" ]]; then
  echo "Error: Android SDK not found. Set ANDROID_HOME or ANDROID_SDK_ROOT." >&2
  exit 1
fi

NDK_DIR="${ANDROID_NDK_HOME:-}"
if [[ -z "$NDK_DIR" && -d "$SDK_DIR/ndk" ]]; then
  NDK_DIR="$(find "$SDK_DIR/ndk" -mindepth 1 -maxdepth 1 -type d | sort -r | head -n1)"
fi

export ANDROID_HOME="$SDK_DIR"
export ANDROID_SDK_ROOT="$SDK_DIR"
[[ -n "$NDK_DIR" ]] && export ANDROID_NDK_HOME="$NDK_DIR"

if [[ "$SKIP_RUST" -eq 0 ]]; then
  if [[ -z "$NDK_DIR" || ! -d "$NDK_DIR" ]]; then
    echo "Error: Android NDK not found under $SDK_DIR/ndk. Install via SDK Manager or set ANDROID_NDK_HOME." >&2
    exit 1
  fi
  echo "==> Building libsog_engine.so (arm64-v8a release) using NDK $NDK_DIR ..."
  (
    cd "$BRUSH_DIR"
    cargo ndk -t arm64-v8a -P 28 -o "$JNI_OUT" build -p sog-android --release
  )
  ABI_DIR="$JNI_OUT/arm64-v8a"
  rm -f "$ABI_DIR"/libturso*.so
  STRIP_BIN="$(find "$NDK_DIR/toolchains/llvm/prebuilt" -name 'llvm-strip' -type f 2>/dev/null | head -n1 || true)"
  if [[ -n "$STRIP_BIN" && -f "$ABI_DIR/libsog_engine.so" ]]; then
    "$STRIP_BIN" --strip-unneeded "$ABI_DIR/libsog_engine.so"
  fi
fi

if [[ "$DEBUG_BUILD" -eq 1 ]]; then
  GRADLE_TASK="assembleDebug"
  APK_REL="app/build/outputs/apk/debug/app-debug.apk"
else
  GRADLE_TASK="assembleRelease"
  APK_REL="app/build/outputs/apk/release/app-release.apk"
fi

echo "==> Building Android APK ($GRADLE_TASK) ..."
(
  cd "$ANDROID_DIR"
  ./gradlew "$GRADLE_TASK" --no-daemon
)

APK_PATH="$ANDROID_DIR/$APK_REL"
echo "==> APK ready: $APK_PATH"

if [[ "$INSTALL" -eq 1 ]]; then
  ADB="$SDK_DIR/platform-tools/adb"
  echo "==> Installing to connected device via ADB ..."
  "$ADB" install -r "$APK_PATH"
  "$ADB" shell am start -n com.sogscanner.app/.MainActivity
fi
