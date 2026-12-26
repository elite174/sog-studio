package com.sogscanner.app.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.sogscanner.app.service.SogTrainingService
import com.sogscanner.app.ui.theme.CarbonElevated
import com.sogscanner.app.ui.theme.CarbonSurface
import com.sogscanner.app.ui.theme.InkPrimary
import com.sogscanner.app.ui.theme.InkSecondary
import com.sogscanner.app.ui.theme.InkTertiary
import com.sogscanner.app.ui.theme.OpticAmber
import com.sogscanner.app.ui.theme.PureBlack
import com.sogscanner.app.ui.theme.ShutterRed
import com.sogscanner.app.ui.theme.SignalGreen
import com.sogscanner.app.ui.theme.TabularNumStyle

@Composable
fun TrainingScreen(
    onHideToGallery: () -> Unit,
    onCancel: () -> Unit,
    onOpenCompleted: (String) -> Unit
) {
    val state by SogTrainingService.jobState.collectAsState()
    val previewBitmap by SogTrainingService.previewBitmap.collectAsState()

    LaunchedEffect(state.completedSceneId) {
        state.completedSceneId?.let { id ->
            onOpenCompleted(id)
        }
    }

    val elapsedSec = state.elapsedMs / 1000L
    val elapsedText = String.format("%d:%02d", elapsedSec / 60, elapsedSec % 60)

    val calmStage = state.stageLabel

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(PureBlack)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 24.dp, vertical = 18.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.SpaceBetween
    ) {
        // Minimal top title
        Text(
            text = state.sceneName.ifBlank { "New Scene" },
            color = InkPrimary,
            fontSize = 19.sp,
            fontWeight = FontWeight.SemiBold,
            letterSpacing = (-0.3).sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(top = 8.dp)
        )

        // Hero Live 3D Materialization Stage
        Column(
            modifier = Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            val errMsg = state.errorMessage
            if (errMsg != null) {
                Icon(
                    imageVector = Icons.Rounded.ErrorOutline,
                    contentDescription = null,
                    tint = ShutterRed,
                    modifier = Modifier.size(48.dp)
                )
                Spacer(modifier = Modifier.height(16.dp))
                Text(
                    text = errMsg,
                    color = InkPrimary,
                    fontSize = 15.sp,
                    textAlign = TextAlign.Center
                )
            } else if (state.stage == "done") {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(CircleShape)
                        .background(SignalGreen.copy(alpha = 0.16f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Check,
                        contentDescription = null,
                        tint = SignalGreen,
                        modifier = Modifier.size(34.dp)
                    )
                }
                Spacer(modifier = Modifier.height(16.dp))
                Text(
                    text = "3D scene ready",
                    color = InkPrimary,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.SemiBold
                )
            } else {
                // Full-width borderless live GPU preview stage
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(0.95f)
                        .clip(RoundedCornerShape(28.dp))
                        .background(CarbonSurface),
                    contentAlignment = Alignment.Center
                ) {
                    val liveBmp = previewBitmap
                    if (liveBmp != null) {
                        Image(
                            bitmap = liveBmp,
                            contentDescription = "Live build preview",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.fillMaxSize()
                        )
                    } else {
                        CircularProgressIndicator(
                            color = OpticAmber,
                            trackColor = CarbonElevated,
                            strokeWidth = 2.5.dp,
                            modifier = Modifier.size(36.dp)
                        )
                    }
                }

                Spacer(modifier = Modifier.height(26.dp))

                // Precision hairline progress track
                LinearProgressIndicator(
                    progress = { state.progressFraction },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(3.dp)
                        .clip(CircleShape),
                    color = OpticAmber,
                    trackColor = CarbonElevated
                )

                Spacer(modifier = Modifier.height(14.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = calmStage,
                        color = InkPrimary,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Medium
                    )
                    Text(
                        text = "${(state.progressFraction * 100).toInt()}%",
                        style = TabularNumStyle,
                        color = OpticAmber,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }

                Spacer(modifier = Modifier.height(6.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = if (state.splatCount > 0) "${state.splatCount / 1000}K splats" else "",
                        style = TabularNumStyle,
                        color = InkSecondary,
                        fontSize = 12.sp
                    )
                    Text(
                        text = buildString {
                            append(elapsedText)
                            if (state.stepsPerSec > 1f) {
                                append("  ${state.stepsPerSec.toInt()} it/s")
                            }
                        },
                        style = TabularNumStyle,
                        color = InkTertiary,
                        fontSize = 12.sp
                    )
                }
            }
        }

        // Calm bottom controls
        if (state.isRunning) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                TextButton(onClick = onCancel) {
                    Text(
                        text = "Cancel",
                        color = InkSecondary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium
                    )
                }
                TextButton(onClick = onHideToGallery) {
                    Text(
                        text = "Run in background",
                        color = InkPrimary,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium
                    )
                }
            }
        } else {
            Button(
                onClick = onHideToGallery,
                shape = CircleShape,
                colors = ButtonDefaults.buttonColors(
                    containerColor = InkPrimary,
                    contentColor = PureBlack
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp)
            ) {
                Text("Back to library", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
            }
        }
    }
}
