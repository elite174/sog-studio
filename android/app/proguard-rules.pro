-keep class com.sogscanner.app.engine.** { *; }
-keep class * implements com.sogscanner.app.engine.NativeProgressListener { *; }
-keep class * implements com.sogscanner.app.engine.TurntableFrameListener { *; }
-keepattributes *Annotation*
-keepclasseswithmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}
