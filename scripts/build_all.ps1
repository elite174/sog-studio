param(
    [switch]$SkipRust,
    [switch]$DebugBuild,
    [switch]$Install,
    [string]$SdkDir = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BrushDir = Join-Path $Root "third_party\brush"
$AndroidDir = Join-Path $Root "android"
$JniOut = Join-Path $AndroidDir "app\src\main\jniLibs"

# Resolve Android SDK path portably (CLI arg -> env vars -> local.properties -> default Windows SDK path)
if ([string]::IsNullOrWhiteSpace($SdkDir)) {
    if ($env:ANDROID_HOME -and (Test-Path $env:ANDROID_HOME)) {
        $SdkDir = $env:ANDROID_HOME
    } elseif ($env:ANDROID_SDK_ROOT -and (Test-Path $env:ANDROID_SDK_ROOT)) {
        $SdkDir = $env:ANDROID_SDK_ROOT
    } else {
        $LocalProps = Join-Path $AndroidDir "local.properties"
        if (Test-Path $LocalProps) {
            $sdkLine = Get-Content $LocalProps | Where-Object { $_ -match '^sdk\.dir=' } | Select-Object -First 1
            if ($sdkLine) {
                $parsed = ($sdkLine -replace '^sdk\.dir=', '').Trim() -replace '\\\\', '\' -replace '\\:', ':'
                if (Test-Path $parsed) {
                    $SdkDir = $parsed
                }
            }
        }
    }
    if ([string]::IsNullOrWhiteSpace($SdkDir) -and $env:LOCALAPPDATA) {
        $defaultSdk = Join-Path $env:LOCALAPPDATA "Android\Sdk"
        if (Test-Path $defaultSdk) {
            $SdkDir = $defaultSdk
        }
    }
}

if ([string]::IsNullOrWhiteSpace($SdkDir) -or -not (Test-Path $SdkDir)) {
    throw "Android SDK not found. Set ANDROID_HOME, create android/local.properties, or pass -SdkDir <path>."
}

$NdkRoot = Join-Path $SdkDir "ndk"
if ($env:ANDROID_NDK_HOME -and (Test-Path $env:ANDROID_NDK_HOME)) {
    $NdkDir = $env:ANDROID_NDK_HOME
} elseif (Test-Path $NdkRoot) {
    $NdkDir = Get-ChildItem $NdkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
} else {
    $NdkDir = ""
}

$env:ANDROID_HOME = $SdkDir
$env:ANDROID_SDK_ROOT = $SdkDir
if ($NdkDir) {
    $env:ANDROID_NDK_HOME = $NdkDir
}

if (-not $SkipRust) {
    if ([string]::IsNullOrWhiteSpace($NdkDir) -or -not (Test-Path $NdkDir)) {
        throw "Android NDK not found under $NdkRoot. Install NDK via Android Studio SDK Manager or set ANDROID_NDK_HOME."
    }
    Write-Host "==> Building libsog_engine.so (arm64-v8a release) using NDK $NdkDir ..." -ForegroundColor Cyan
    Push-Location $BrushDir
    try {
        cargo ndk -t arm64-v8a -P 28 -o $JniOut build -p sog-android --release
        if ($LASTEXITCODE -ne 0) { throw "cargo ndk build failed with code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
    # Remove unused transitive .so files copied by cargo-ndk and strip debug symbols
    $AbiDir = Join-Path $JniOut "arm64-v8a"
    Get-ChildItem $AbiDir -Filter "libturso*.so" -ErrorAction SilentlyContinue | Remove-Item -Force
    $Strip = Join-Path $NdkDir "toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
    if (Test-Path $Strip) {
        & $Strip --strip-unneeded (Join-Path $AbiDir "libsog_engine.so")
    }
}

$GradleTask = if ($DebugBuild) { "assembleDebug" } else { "assembleRelease" }
$ApkRel = if ($DebugBuild) { "app\build\outputs\apk\debug\app-debug.apk" } else { "app\build\outputs\apk\release\app-release.apk" }
Write-Host "==> Building Android APK ($GradleTask) ..." -ForegroundColor Cyan
Push-Location $AndroidDir
try {
    .\gradlew.bat $GradleTask --no-daemon
    if ($LASTEXITCODE -ne 0) { throw "Gradle build failed with code $LASTEXITCODE" }
} finally {
    Pop-Location
}

$ApkPath = Join-Path $AndroidDir $ApkRel
$ApkMb = [math]::Round((Get-Item $ApkPath).Length / 1MB, 2)
Write-Host "==> APK ready ($ApkMb MB): $ApkPath" -ForegroundColor Green

if ($Install) {
    $Adb = Join-Path $SdkDir "platform-tools\adb.exe"
    Write-Host "==> Installing to connected device via ADB ..." -ForegroundColor Cyan
    & $Adb install -r $ApkPath
    if ($LASTEXITCODE -ne 0) { throw "adb install failed with code $LASTEXITCODE" }
    & $Adb shell am start -n com.sogscanner.app/.MainActivity
}
