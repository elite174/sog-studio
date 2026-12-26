package com.sogscanner.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

// Optical Darkroom Palette — inspired by precision camera hardware & OLED studio darkrooms
val PureBlack = Color(0xFF000000)
val CarbonSurface = Color(0xFF111114)
val CarbonElevated = Color(0xFF1A1A1E)
val CarbonControl = Color(0xFF25252B)
val HairlineSubtle = Color(0x18FFFFFF)
val HairlineStrong = Color(0x2CFFFFFF)

val InkPrimary = Color(0xFFF5F4F0)
val InkSecondary = Color(0xFF9E9BA4)
val InkTertiary = Color(0xFF64616B)

// Warm optical focus amber + physical tally red + spatial signal green
val OpticAmber = Color(0xFFF5A623)
val ShutterRed = Color(0xFFFF3B30)
val SignalGreen = Color(0xFF32D760)

private val OpticalDarkScheme = darkColorScheme(
    primary = InkPrimary,
    onPrimary = PureBlack,
    secondary = OpticAmber,
    onSecondary = PureBlack,
    tertiary = SignalGreen,
    background = PureBlack,
    onBackground = InkPrimary,
    surface = CarbonSurface,
    onSurface = InkPrimary,
    surfaceVariant = CarbonElevated,
    onSurfaceVariant = InkSecondary,
    outline = HairlineSubtle,
    error = ShutterRed
)

val TabularNumStyle = TextStyle(
    fontFeatureSettings = "tnum"
)

private val SogTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 30.sp,
        lineHeight = 34.sp,
        letterSpacing = (-0.8).sp
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 21.sp,
        lineHeight = 26.sp,
        letterSpacing = (-0.4).sp
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = (-0.2).sp
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp
    )
)

@Composable
fun SogStudioTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = OpticalDarkScheme,
        typography = SogTypography,
        content = content
    )
}
