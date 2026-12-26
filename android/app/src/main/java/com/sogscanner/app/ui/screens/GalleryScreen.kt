package com.sogscanner.app.ui.screens

import android.content.Context
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Sort
import androidx.compose.material.icons.automirrored.rounded.ViewList
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Checklist
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.GridOn
import androidx.compose.material.icons.rounded.GridView
import androidx.compose.material.icons.rounded.IosShare
import androidx.compose.material.icons.rounded.MoreHoriz
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.SelectAll
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.sogscanner.app.data.SogScene
import com.sogscanner.app.data.ThumbnailCache
import com.sogscanner.app.export.SceneExportSheetHost
import com.sogscanner.app.service.SogTrainingService
import com.sogscanner.app.service.TrainingJobState
import com.sogscanner.app.ui.theme.CarbonControl
import com.sogscanner.app.ui.theme.CarbonElevated
import com.sogscanner.app.ui.theme.CarbonSurface
import com.sogscanner.app.ui.theme.InkPrimary
import com.sogscanner.app.ui.theme.InkSecondary
import com.sogscanner.app.ui.theme.InkTertiary
import com.sogscanner.app.ui.theme.OpticAmber
import com.sogscanner.app.ui.theme.PureBlack
import com.sogscanner.app.ui.theme.ShutterRed
import com.sogscanner.app.ui.theme.TabularNumStyle
import kotlin.math.cos
import kotlin.math.sin

private enum class GalleryLayoutMode(val id: String, val label: String) {
    GRID_3("grid3", "3× Grid"),
    LIST("list", "List"),
    GRID_2("grid2", "2× Grid");

    fun next(): GalleryLayoutMode = when (this) {
        GRID_3 -> LIST
        LIST -> GRID_2
        GRID_2 -> GRID_3
    }

    companion object {
        fun fromId(id: String?): GalleryLayoutMode =
            entries.find { it.id == id } ?: GRID_3
    }
}

private enum class GalleryFilter(val label: String) {
    ALL("All"),
    OBJECT("Objects"),
    SPACE("Spaces")
}

private enum class GallerySort(val id: String, val label: String) {
    NEWEST("newest", "Newest"),
    NAME("name", "A–Z"),
    SIZE("size", "Size");

    fun next(): GallerySort = when (this) {
        NEWEST -> NAME
        NAME -> SIZE
        SIZE -> NEWEST
    }

    companion object {
        fun fromId(id: String?): GallerySort =
            entries.find { it.id == id } ?: NEWEST
    }
}

private const val GALLERY_PREFS = "sog_gallery_ui_prefs"
private const val KEY_LAYOUT = "layout_mode"
private const val KEY_SORT = "sort_mode"

private fun formatBytesTotal(bytes: Long): String = when {
    bytes >= 1_073_741_824L -> String.format(java.util.Locale.US, "%.2f GB", bytes / 1_073_741_824.0)
    bytes >= 1_048_576L -> String.format(java.util.Locale.US, "%.1f MB", bytes / 1_048_576.0)
    bytes >= 1024L -> String.format(java.util.Locale.US, "%.0f KB", bytes / 1024.0)
    else -> "$bytes B"
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GalleryScreen(
    scenes: List<SogScene>,
    onOpenScene: (SogScene) -> Unit,
    onStartScan: () -> Unit,
    onImportPhotos: () -> Unit,
    onImportVideo: () -> Unit,
    onOpenTraining: () -> Unit,
    onImportSog: () -> Unit,
    onShareScene: (SogScene) -> Unit,
    onRenameScene: (SogScene, String) -> Unit,
    onDeleteScene: (SogScene) -> Unit,
    onDeleteScenes: (Set<String>) -> Unit
) {
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val prefs = remember(context) {
        context.getSharedPreferences(GALLERY_PREFS, Context.MODE_PRIVATE)
    }

    var layoutMode by remember {
        mutableStateOf(GalleryLayoutMode.fromId(prefs.getString(KEY_LAYOUT, GalleryLayoutMode.GRID_3.id)))
    }
    var sortMode by remember {
        mutableStateOf(GallerySort.fromId(prefs.getString(KEY_SORT, GallerySort.NEWEST.id)))
    }
    var filterMode by remember { mutableStateOf(GalleryFilter.ALL) }
    var searchOpen by remember { mutableStateOf(false) }
    var searchQuery by remember { mutableStateOf("") }

    var selectionMode by remember { mutableStateOf(false) }
    var selectedIds by remember { mutableStateOf<Set<String>>(emptySet()) }

    var menuScene by remember { mutableStateOf<SogScene?>(null) }
    var renameTargetScene by remember { mutableStateOf<SogScene?>(null) }
    var exportScene by remember { mutableStateOf<SogScene?>(null) }
    var confirmDeleteScene by remember { mutableStateOf<SogScene?>(null) }
    var confirmBatchDelete by remember { mutableStateOf(false) }
    var showAddSourceSheet by remember { mutableStateOf(false) }

    // Prune stale IDs if scenes list changes externally
    LaunchedEffect(scenes) {
        if (selectedIds.isNotEmpty()) {
            val existing = scenes.mapTo(HashSet()) { it.id }
            val filtered = selectedIds.intersect(existing)
            if (filtered.size != selectedIds.size) {
                selectedIds = filtered
                if (filtered.isEmpty()) selectionMode = false
            }
        }
    }

    // Predictive Back exits selection mode or search bar cleanly instead of closing the app
    BackHandler(enabled = selectionMode || searchOpen) {
        if (selectionMode) {
            selectionMode = false
            selectedIds = emptySet()
        } else if (searchOpen) {
            searchQuery = ""
            searchOpen = false
        }
    }

    val objectCount = remember(scenes) { scenes.count { !it.isDemo && it.scanMode == "object" } }
    val spaceCount = remember(scenes) { scenes.count { !it.isDemo && it.scanMode != "object" } }
    val totalStorageBytes = remember(scenes) { scenes.sumOf { it.fileSizeBytes } }

    val visibleScenes = remember(scenes, filterMode, searchQuery, sortMode) {
        val q = searchQuery.trim().lowercase()
        val filtered = scenes.filter { s ->
            val matchesFilter = when (filterMode) {
                GalleryFilter.ALL -> true
                GalleryFilter.OBJECT -> !s.isDemo && s.scanMode == "object"
                GalleryFilter.SPACE -> !s.isDemo && s.scanMode != "object"
            }
            val matchesSearch = q.isEmpty() || s.name.lowercase().contains(q)
            matchesFilter && matchesSearch
        }
        when (sortMode) {
            GallerySort.NEWEST -> filtered.sortedWith(
                compareBy<SogScene> { it.isDemo }.thenByDescending { it.createdAtMs }
            )
            GallerySort.NAME -> filtered.sortedWith(
                compareBy<SogScene> { it.isDemo }.thenBy { it.name.lowercase() }
            )
            GallerySort.SIZE -> filtered.sortedWith(
                compareBy<SogScene> { it.isDemo }.thenByDescending { it.fileSizeBytes }
            )
        }
    }

    val selectableVisibleIds = remember(visibleScenes) {
        visibleScenes.filter { !it.isDemo }.map { it.id }
    }

    val focusManager = LocalFocusManager.current
    LaunchedEffect(selectionMode) {
        if (selectionMode) {
            focusManager.clearFocus()
        }
    }

    // Never keep hidden filtered-out scenes silently selected for batch deletion
    LaunchedEffect(visibleScenes, selectionMode) {
        if (selectionMode && selectedIds.isNotEmpty()) {
            val vis = visibleScenes.mapTo(HashSet()) { it.id }
            val pruned = selectedIds.intersect(vis)
            if (pruned.size != selectedIds.size) {
                selectedIds = pruned
                if (pruned.isEmpty()) selectionMode = false
            }
        }
    }

    fun toggleSelect(scene: SogScene) {
        if (scene.isDemo) {
            Toast.makeText(context, "Built-in demo scene cannot be deleted", Toast.LENGTH_SHORT).show()
            return
        }
        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        val next = if (scene.id in selectedIds) selectedIds - scene.id else selectedIds + scene.id
        selectedIds = next
        if (next.isEmpty()) {
            selectionMode = false
        }
    }

    val gridColumns = when (layoutMode) {
        GalleryLayoutMode.GRID_3 -> GridCells.Adaptive(minSize = 104.dp)
        GalleryLayoutMode.GRID_2 -> GridCells.Adaptive(minSize = 156.dp)
        GalleryLayoutMode.LIST -> GridCells.Fixed(1)
    }
    val itemSpacing = when (layoutMode) {
        GalleryLayoutMode.GRID_3 -> 8.dp
        GalleryLayoutMode.LIST -> 7.dp
        GalleryLayoutMode.GRID_2 -> 10.dp
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(PureBlack)
            .imePadding()
    ) {
        LazyVerticalGrid(
            columns = gridColumns,
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding(),
            contentPadding = PaddingValues(
                start = 14.dp,
                end = 14.dp,
                top = 8.dp,
                bottom = 138.dp
            ),
            horizontalArrangement = Arrangement.spacedBy(itemSpacing),
            verticalArrangement = Arrangement.spacedBy(itemSpacing)
        ) {
            // Full-span compact header + search + filter/sort bar
            item(
                key = "header_controls",
                span = { GridItemSpan(maxLineSpan) }
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 4.dp)
                ) {
                    if (selectionMode) {
                        val selectedBytes = remember(scenes, selectedIds) {
                            scenes.filter { it.id in selectedIds }.sumOf { it.fileSizeBytes }
                        }
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            IconButton(
                                onClick = {
                                    selectionMode = false
                                    selectedIds = emptySet()
                                },
                                modifier = Modifier.size(48.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Close,
                                    contentDescription = "Cancel selection",
                                    tint = InkPrimary
                                )
                            }
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Selected: ${selectedIds.size}",
                                    style = TabularNumStyle,
                                    color = InkPrimary,
                                    fontSize = 16.sp,
                                    fontWeight = FontWeight.SemiBold
                                )
                                if (selectedBytes > 0L) {
                                    Text(
                                        text = formatBytesTotal(selectedBytes),
                                        style = TabularNumStyle,
                                        color = InkSecondary,
                                        fontSize = 12.sp
                                    )
                                }
                            }
                            if (selectableVisibleIds.isNotEmpty()) {
                                val allSelected = selectableVisibleIds.all { it in selectedIds }
                                IconButton(
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        selectedIds = if (allSelected) {
                                            selectedIds - selectableVisibleIds.toSet()
                                        } else {
                                            selectedIds + selectableVisibleIds
                                        }
                                    },
                                    modifier = Modifier.size(48.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.SelectAll,
                                        contentDescription = "Select all",
                                        tint = if (allSelected) OpticAmber else InkPrimary
                                    )
                                }
                            }
                            Surface(
                                onClick = {
                                    if (selectedIds.isNotEmpty()) {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        confirmBatchDelete = true
                                    }
                                },
                                enabled = selectedIds.isNotEmpty(),
                                shape = CircleShape,
                                color = if (selectedIds.isNotEmpty()) ShutterRed.copy(alpha = 0.18f) else CarbonSurface
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.DeleteOutline,
                                        contentDescription = null,
                                        tint = if (selectedIds.isNotEmpty()) ShutterRed else InkTertiary,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Text(
                                        text = "Delete",
                                        color = if (selectedIds.isNotEmpty()) ShutterRed else InkTertiary,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                            }
                        }
                    } else {
                        // Normal compact top bar
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(52.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Sog",
                                    color = InkPrimary,
                                    fontSize = 26.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    letterSpacing = (-0.8).sp
                                )
                                if (scenes.isNotEmpty()) {
                                    Text(
                                        text = "${scenes.size} · ${formatBytesTotal(totalStorageBytes)}",
                                        style = TabularNumStyle,
                                        color = InkSecondary,
                                        fontSize = 12.sp
                                    )
                                }
                            }

                            // Search toggle (48dp target)
                            IconButton(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    if (searchOpen) {
                                        searchQuery = ""
                                        searchOpen = false
                                    } else {
                                        searchOpen = true
                                    }
                                },
                                modifier = Modifier.size(48.dp)
                            ) {
                                Icon(
                                    imageVector = if (searchOpen) Icons.Rounded.Close else Icons.Rounded.Search,
                                    contentDescription = "Search scenes",
                                    tint = if (searchOpen || searchQuery.isNotBlank()) OpticAmber else InkPrimary,
                                    modifier = Modifier.size(21.dp)
                                )
                            }

                            // Layout density toggle: 3× Grid -> List -> 2× Grid (48dp target)
                            IconButton(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    val next = layoutMode.next()
                                    layoutMode = next
                                    prefs.edit().putString(KEY_LAYOUT, next.id).apply()
                                },
                                modifier = Modifier.size(48.dp)
                            ) {
                                Icon(
                                    imageVector = when (layoutMode) {
                                        GalleryLayoutMode.GRID_3 -> Icons.Rounded.GridOn
                                        GalleryLayoutMode.LIST -> Icons.AutoMirrored.Rounded.ViewList
                                        GalleryLayoutMode.GRID_2 -> Icons.Rounded.GridView
                                    },
                                    contentDescription = "Gallery layout: ${layoutMode.label}",
                                    tint = InkPrimary,
                                    modifier = Modifier.size(20.dp)
                                )
                            }

                            // Import / Open source menu (48dp target)
                            IconButton(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    showAddSourceSheet = true
                                },
                                modifier = Modifier
                                    .size(48.dp)
                                    .padding(4.dp)
                                    .clip(CircleShape)
                                    .background(CarbonSurface)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Add,
                                    contentDescription = "Import photos, video, or .sog",
                                    tint = InkPrimary,
                                    modifier = Modifier.size(20.dp)
                                )
                            }
                        }
                    }

                    // Expandable instant search bar
                    AnimatedVisibility(
                        visible = searchOpen && !selectionMode,
                        enter = expandVertically() + fadeIn(),
                        exit = shrinkVertically() + fadeOut()
                    ) {
                        val focusRequester = remember { FocusRequester() }
                        LaunchedEffect(Unit) {
                            runCatching { focusRequester.requestFocus() }
                        }
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = { if (!selectionMode) searchQuery = it },
                            singleLine = true,
                            placeholder = {
                                Text("Search by name…", color = InkTertiary, fontSize = 14.sp)
                            },
                            leadingIcon = {
                                Icon(
                                    imageVector = Icons.Rounded.Search,
                                    contentDescription = null,
                                    tint = InkSecondary,
                                    modifier = Modifier.size(18.dp)
                                )
                            },
                            trailingIcon = {
                                if (searchQuery.isNotEmpty()) {
                                    IconButton(onClick = { searchQuery = "" }) {
                                        Icon(
                                            imageVector = Icons.Rounded.Close,
                                            contentDescription = "Clear search",
                                            tint = InkSecondary,
                                            modifier = Modifier.size(18.dp)
                                        )
                                    }
                                }
                            },
                            shape = RoundedCornerShape(14.dp),
                            colors = OutlinedTextFieldDefaults.colors(
                                focusedContainerColor = CarbonSurface,
                                unfocusedContainerColor = CarbonSurface,
                                focusedTextColor = InkPrimary,
                                unfocusedTextColor = InkPrimary,
                                focusedBorderColor = OpticAmber.copy(alpha = 0.7f),
                                unfocusedBorderColor = CarbonElevated,
                                cursorColor = OpticAmber
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(top = 6.dp, bottom = 4.dp)
                                .focusRequester(focusRequester)
                        )
                    }

                    // Filter chips + Sort chip row
                    if (scenes.size > 1 && !selectionMode) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(top = 6.dp, bottom = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Row(
                                modifier = Modifier
                                    .weight(1f)
                                    .horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                FilterChipPill(
                                    label = GalleryFilter.ALL.label,
                                    count = scenes.size,
                                    selected = filterMode == GalleryFilter.ALL,
                                    onClick = { filterMode = GalleryFilter.ALL }
                                )
                                FilterChipPill(
                                    label = GalleryFilter.OBJECT.label,
                                    count = objectCount,
                                    selected = filterMode == GalleryFilter.OBJECT,
                                    onClick = { filterMode = GalleryFilter.OBJECT }
                                )
                                FilterChipPill(
                                    label = GalleryFilter.SPACE.label,
                                    count = spaceCount,
                                    selected = filterMode == GalleryFilter.SPACE,
                                    onClick = { filterMode = GalleryFilter.SPACE }
                                )
                            }

                            Spacer(modifier = Modifier.width(8.dp))

                            Surface(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    val next = sortMode.next()
                                    sortMode = next
                                    prefs.edit().putString(KEY_SORT, next.id).apply()
                                },
                                shape = CircleShape,
                                color = CarbonSurface
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.AutoMirrored.Rounded.Sort,
                                        contentDescription = "Sort",
                                        tint = InkSecondary,
                                        modifier = Modifier.size(15.dp)
                                    )
                                    Text(
                                        text = sortMode.label,
                                        color = InkSecondary,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.Medium
                                    )
                                }
                            }
                        }
                    }
                }
            }

            if (scenes.isEmpty()) {
                item(
                    key = "empty_stage",
                    span = { GridItemSpan(maxLineSpan) }
                ) {
                    EmptyDarkroomStage(
                        onStartScan = onStartScan,
                        modifier = Modifier.padding(top = 36.dp)
                    )
                }
            } else if (visibleScenes.isEmpty()) {
                item(
                    key = "empty_filter",
                    span = { GridItemSpan(maxLineSpan) }
                ) {
                    EmptyFilterPlaceholder(
                        query = searchQuery,
                        onReset = {
                            searchQuery = ""
                            filterMode = GalleryFilter.ALL
                        },
                        modifier = Modifier.padding(top = 36.dp)
                    )
                }
            } else {
                items(
                    items = visibleScenes,
                    key = { it.id }
                ) { scene ->
                    val isSelected = scene.id in selectedIds
                    when (layoutMode) {
                        GalleryLayoutMode.GRID_3 -> {
                            DenseGridTile(
                                scene = scene,
                                selectionMode = selectionMode,
                                isSelected = isSelected,
                                onClick = {
                                    if (selectionMode) {
                                        toggleSelect(scene)
                                    } else {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        onOpenScene(scene)
                                    }
                                },
                                onLongClick = {
                                    if (!scene.isDemo) {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        selectionMode = true
                                        selectedIds = selectedIds + scene.id
                                    } else {
                                        menuScene = scene
                                    }
                                },
                                onMore = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    menuScene = scene
                                }
                            )
                        }

                        GalleryLayoutMode.LIST -> {
                            DenseListRow(
                                scene = scene,
                                selectionMode = selectionMode,
                                isSelected = isSelected,
                                onClick = {
                                    if (selectionMode) {
                                        toggleSelect(scene)
                                    } else {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        onOpenScene(scene)
                                    }
                                },
                                onLongClick = {
                                    if (!scene.isDemo) {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        selectionMode = true
                                        selectedIds = selectedIds + scene.id
                                    } else {
                                        menuScene = scene
                                    }
                                },
                                onMore = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    menuScene = scene
                                }
                            )
                        }

                        GalleryLayoutMode.GRID_2 -> {
                            MediumGridTile(
                                scene = scene,
                                selectionMode = selectionMode,
                                isSelected = isSelected,
                                onClick = {
                                    if (selectionMode) {
                                        toggleSelect(scene)
                                    } else {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        onOpenScene(scene)
                                    }
                                },
                                onLongClick = {
                                    if (!scene.isDemo) {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        selectionMode = true
                                        selectedIds = selectedIds + scene.id
                                    } else {
                                        menuScene = scene
                                    }
                                },
                                onMore = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    menuScene = scene
                                }
                            )
                        }
                    }
                }
            }
        }

        // Bottom atmospheric fade behind floating dock
        if (!selectionMode) {
            Box(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .height(126.dp)
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Transparent, PureBlack.copy(alpha = 0.88f), PureBlack)
                        )
                    )
            )

            GalleryBottomDock(
                onOpenTraining = onOpenTraining,
                onStartScan = {
                    haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                    onStartScan()
                },
                onImportPhotos = {
                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    onImportPhotos()
                },
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(bottom = 16.dp)
            )
        }
    }

    if (showAddSourceSheet) {
        val addSheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        val trainingRunning = SogTrainingService.jobState.collectAsState().value.isRunning
        ModalBottomSheet(
            onDismissRequest = { showAddSourceSheet = false },
            sheetState = addSheetState,
            containerColor = CarbonSurface,
            dragHandle = {
                Box(
                    modifier = Modifier
                        .padding(top = 12.dp, bottom = 8.dp)
                        .size(width = 36.dp, height = 4.dp)
                        .clip(CircleShape)
                        .background(InkTertiary)
                )
            }
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "Create or Open 3D",
                    color = InkPrimary,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(modifier = Modifier.height(6.dp))
                SheetActionRow(
                    icon = Icons.Rounded.PhotoLibrary,
                    label = if (trainingRunning) "3D from Photos (build running…)" else "3D from Photo Set (3+ angles)",
                    tint = if (trainingRunning) InkTertiary else OpticAmber,
                    enabled = !trainingRunning,
                    onClick = {
                        showAddSourceSheet = false
                        onImportPhotos()
                    }
                )
                SheetActionRow(
                    icon = Icons.Rounded.VideoLibrary,
                    label = if (trainingRunning) "3D from Video (build running…)" else "3D from Gallery Video",
                    tint = if (trainingRunning) InkTertiary else InkPrimary,
                    enabled = !trainingRunning,
                    onClick = {
                        showAddSourceSheet = false
                        onImportVideo()
                    }
                )
                SheetActionRow(
                    icon = Icons.Rounded.FolderOpen,
                    label = "Open Existing .sog File",
                    tint = InkSecondary,
                    onClick = {
                        showAddSourceSheet = false
                        onImportSog()
                    }
                )
                Spacer(modifier = Modifier.height(12.dp))
            }
        }
    }

    // Item context sheet: Rename, Export, Multi-Select, Delete
    menuScene?.let { scene ->
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet(
            onDismissRequest = { menuScene = null },
            sheetState = sheetState,
            containerColor = CarbonSurface,
            dragHandle = {
                Box(
                    modifier = Modifier
                        .padding(top = 12.dp, bottom = 8.dp)
                        .size(width = 36.dp, height = 4.dp)
                        .clip(CircleShape)
                        .background(InkTertiary)
                )
            }
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = scene.name,
                    color = InkPrimary,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = buildString {
                        append(scene.formatBadge)
                        if (scene.splatCount > 0) {
                            append("  ·  ${scene.formattedSplats} splats")
                        }
                        append("  ·  ${scene.formattedSize}")
                        if (!scene.isDemo) {
                            append("  ·  ${scene.formattedDate}")
                        }
                    },
                    style = TabularNumStyle,
                    color = InkSecondary,
                    fontSize = 12.5.sp
                )

                Spacer(modifier = Modifier.height(8.dp))

                if (!scene.isDemo) {
                    SheetActionRow(
                        icon = Icons.Rounded.Edit,
                        label = "Rename",
                        tint = InkPrimary,
                        onClick = {
                            menuScene = null
                            renameTargetScene = scene
                        }
                    )
                }

                SheetActionRow(
                    icon = Icons.Rounded.IosShare,
                    label = "Save / Export",
                    tint = InkPrimary,
                    onClick = {
                        menuScene = null
                        exportScene = scene
                    }
                )

                if (!scene.isDemo) {
                    SheetActionRow(
                        icon = Icons.Rounded.Checklist,
                        label = "Select Multiple",
                        tint = InkSecondary,
                        onClick = {
                            menuScene = null
                            selectionMode = true
                            selectedIds = setOf(scene.id)
                        }
                    )

                    SheetActionRow(
                        icon = Icons.Rounded.DeleteOutline,
                        label = "Delete from Device",
                        tint = ShutterRed,
                        onClick = {
                            menuScene = null
                            confirmDeleteScene = scene
                        }
                    )
                }

                Spacer(modifier = Modifier.height(10.dp))
            }
        }
    }

    renameTargetScene?.let { target ->
        var draft by remember(target.id) { mutableStateOf(target.name) }
        AlertDialog(
            onDismissRequest = { renameTargetScene = null },
            containerColor = CarbonElevated,
            title = {
                Text(
                    text = "Rename scene",
                    color = InkPrimary,
                    fontWeight = FontWeight.SemiBold
                )
            },
            text = {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it.take(64) },
                    singleLine = true,
                    placeholder = { Text("Scene name", color = InkTertiary) },
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = InkPrimary,
                        unfocusedTextColor = InkPrimary,
                        focusedBorderColor = OpticAmber,
                        unfocusedBorderColor = CarbonControl,
                        cursorColor = OpticAmber
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        val clean = draft.trim()
                        if (clean.isNotEmpty() && clean != target.name) {
                            onRenameScene(target, clean)
                        }
                        renameTargetScene = null
                    }
                ) {
                    Text("Save", color = OpticAmber, fontWeight = FontWeight.SemiBold)
                }
            },
            dismissButton = {
                TextButton(onClick = { renameTargetScene = null }) {
                    Text("Cancel", color = InkSecondary)
                }
            }
        )
    }

    exportScene?.let { scene ->
        SceneExportSheetHost(
            scene = scene,
            onShareSog = onShareScene,
            onFeedback = { msg ->
                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            },
            onDismiss = { exportScene = null }
        )
    }

    confirmDeleteScene?.let { scene ->
        AlertDialog(
            onDismissRequest = { confirmDeleteScene = null },
            containerColor = CarbonElevated,
            title = {
                Text(
                    text = "Delete \"${scene.name}\"?",
                    color = InkPrimary,
                    fontWeight = FontWeight.SemiBold
                )
            },
            text = {
                Text(
                    text = "This scene (${scene.formattedSize}) will be permanently deleted from your device.",
                    color = InkSecondary
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        onDeleteScene(scene)
                        confirmDeleteScene = null
                    }
                ) {
                    Text("Delete", color = ShutterRed, fontWeight = FontWeight.SemiBold)
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmDeleteScene = null }) {
                    Text("Cancel", color = InkSecondary)
                }
            }
        )
    }

    if (confirmBatchDelete && selectedIds.isNotEmpty()) {
        val batchBytes = scenes.filter { it.id in selectedIds }.sumOf { it.fileSizeBytes }
        AlertDialog(
            onDismissRequest = { confirmBatchDelete = false },
            containerColor = CarbonElevated,
            title = {
                Text(
                    text = "Delete selected (${selectedIds.size})?",
                    color = InkPrimary,
                    fontWeight = FontWeight.SemiBold
                )
            },
            text = {
                Text(
                    text = "This will free ${formatBytesTotal(batchBytes)}. This action cannot be undone.",
                    color = InkSecondary
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        val idsToDelete = selectedIds
                        confirmBatchDelete = false
                        selectionMode = false
                        selectedIds = emptySet()
                        onDeleteScenes(idsToDelete)
                    }
                ) {
                    Text("Delete all", color = ShutterRed, fontWeight = FontWeight.SemiBold)
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmBatchDelete = false }) {
                    Text("Cancel", color = InkSecondary)
                }
            }
        )
    }
}

@Composable
private fun FilterChipPill(
    label: String,
    count: Int,
    selected: Boolean,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        shape = CircleShape,
        color = if (selected) InkPrimary else CarbonSurface
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Text(
                text = label,
                color = if (selected) PureBlack else InkPrimary,
                fontSize = 12.5.sp,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium
            )
            Text(
                text = "$count",
                style = TabularNumStyle,
                color = if (selected) PureBlack.copy(alpha = 0.65f) else InkSecondary,
                fontSize = 11.5.sp
            )
        }
    }
}

/**
 * Compact 3-column square tile — fits 9–12 scanned items on screen simultaneously.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun DenseGridTile(
    scene: SogScene,
    selectionMode: Boolean,
    isSelected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    onMore: () -> Unit
) {
    val shape = RoundedCornerShape(13.dp)
    val thumb by produceState(
        initialValue = ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 300),
        key1 = scene.thumbFile?.absolutePath,
        key2 = scene.thumbLastModified
    ) {
        value = if (scene.thumbFile == null) {
            null
        } else {
            ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 300)
                ?: ThumbnailCache.load(scene.thumbFile, scene.thumbLastModified, 300)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .clip(shape)
            .background(CarbonSurface)
            .then(
                if (isSelected) Modifier.border(2.dp, OpticAmber, shape) else Modifier
            )
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick
            )
    ) {
        val bmp = thumb
        if (bmp != null) {
            Image(
                bitmap = bmp,
                contentDescription = scene.name,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            SculpturalDemoBackdrop(modifier = Modifier.fillMaxSize())
        }

        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(54.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Transparent, PureBlack.copy(alpha = 0.88f))
                    )
                )
        )

        // Micro scenario indicator top-left
        Row(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(7.dp)
                .clip(CircleShape)
                .background(PureBlack.copy(alpha = 0.54f))
                .padding(horizontal = 6.dp, vertical = 2.5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(5.dp)
                    .clip(CircleShape)
                    .background(if (scene.scanMode == "object") OpticAmber else InkPrimary.copy(alpha = 0.8f))
            )
            Text(
                text = scene.compactBadge,
                color = InkPrimary.copy(alpha = 0.92f),
                fontSize = 9.sp,
                fontWeight = FontWeight.Medium
            )
        }

        if (selectionMode) {
            if (!scene.isDemo) {
                SelectionCheckBadge(
                    selected = isSelected,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(7.dp)
                )
            }
        } else {
            Box(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .size(38.dp)
                    .clickable(onClick = onMore),
                contentAlignment = Alignment.TopEnd
            ) {
                Box(
                    modifier = Modifier
                        .padding(6.dp)
                        .size(24.dp)
                        .clip(CircleShape)
                        .background(PureBlack.copy(alpha = 0.48f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.MoreHoriz,
                        contentDescription = "Scene actions",
                        tint = InkPrimary,
                        modifier = Modifier.size(14.dp)
                    )
                }
            }
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 7.dp)
        ) {
            Text(
                text = scene.name,
                color = InkPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = scene.formattedSize,
                style = TabularNumStyle,
                color = InkPrimary.copy(alpha = 0.68f),
                fontSize = 10.5.sp,
                maxLines = 1
            )
        }
    }
}

/**
 * High-density scannable list row — shows full scene names, mode, splat count, size, and date.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun DenseListRow(
    scene: SogScene,
    selectionMode: Boolean,
    isSelected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    onMore: () -> Unit
) {
    val shape = RoundedCornerShape(14.dp)
    val thumb by produceState(
        initialValue = ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 240),
        key1 = scene.thumbFile?.absolutePath,
        key2 = scene.thumbLastModified
    ) {
        value = if (scene.thumbFile == null) {
            null
        } else {
            ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 240)
                ?: ThumbnailCache.load(scene.thumbFile, scene.thumbLastModified, 240)
        }
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(if (isSelected) CarbonElevated else CarbonSurface)
            .then(
                if (isSelected) Modifier.border(1.5.dp, OpticAmber, shape) else Modifier
            )
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick
            )
            .padding(start = 8.dp, top = 7.dp, bottom = 7.dp, end = 4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .size(52.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(CarbonElevated)
        ) {
            val bmp = thumb
            if (bmp != null) {
                Image(
                    bitmap = bmp,
                    contentDescription = null,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize()
                )
            } else {
                SculpturalDemoBackdrop(modifier = Modifier.fillMaxSize())
            }
        }

        Spacer(modifier = Modifier.width(12.dp))

        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = scene.name,
                color = InkPrimary,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Spacer(modifier = Modifier.height(2.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Text(
                    text = scene.compactBadge,
                    color = if (scene.scanMode == "object") OpticAmber else InkSecondary,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.Medium
                )
                Text(
                    text = buildString {
                        append("· ")
                        if (scene.splatCount > 0) {
                            append("${scene.formattedSplats} · ")
                        }
                        append(scene.formattedSize)
                        if (!scene.isDemo) {
                            append(" · ${scene.formattedDate}")
                        }
                    },
                    style = TabularNumStyle,
                    color = InkSecondary,
                    fontSize = 11.5.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        if (selectionMode) {
            if (!scene.isDemo) {
                Box(
                    modifier = Modifier.size(48.dp),
                    contentAlignment = Alignment.Center
                ) {
                    SelectionCheckBadge(selected = isSelected)
                }
            } else {
                Spacer(modifier = Modifier.width(12.dp))
            }
        } else {
            IconButton(
                onClick = onMore,
                modifier = Modifier.size(48.dp)
            ) {
                Icon(
                    imageVector = Icons.Rounded.MoreVert,
                    contentDescription = "Scene actions",
                    tint = InkSecondary,
                    modifier = Modifier.size(19.dp)
                )
            }
        }
    }
}

/**
 * Medium 2-column card when the user toggles larger previews.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun MediumGridTile(
    scene: SogScene,
    selectionMode: Boolean,
    isSelected: Boolean,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    onMore: () -> Unit
) {
    val shape = RoundedCornerShape(16.dp)
    val thumb by produceState(
        initialValue = ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 480),
        key1 = scene.thumbFile?.absolutePath,
        key2 = scene.thumbLastModified
    ) {
        value = if (scene.thumbFile == null) {
            null
        } else {
            ThumbnailCache.getCached(scene.thumbFile, scene.thumbLastModified, 480)
                ?: ThumbnailCache.load(scene.thumbFile, scene.thumbLastModified, 480)
        }
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(0.94f)
            .clip(shape)
            .background(CarbonSurface)
            .then(
                if (isSelected) Modifier.border(2.dp, OpticAmber, shape) else Modifier
            )
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick
            )
    ) {
        val bmp = thumb
        if (bmp != null) {
            Image(
                bitmap = bmp,
                contentDescription = scene.name,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            SculpturalDemoBackdrop(modifier = Modifier.fillMaxSize())
        }

        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(78.dp)
                .background(
                    Brush.verticalGradient(
                        colors = listOf(Color.Transparent, PureBlack.copy(alpha = 0.88f))
                    )
                )
        )

        Surface(
            color = PureBlack.copy(alpha = 0.52f),
            shape = CircleShape,
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(10.dp)
        ) {
            Text(
                text = scene.formatBadge,
                color = if (scene.scanMode == "object") OpticAmber else InkPrimary.copy(alpha = 0.9f),
                fontSize = 10.5.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
            )
        }

        if (selectionMode) {
            if (!scene.isDemo) {
                SelectionCheckBadge(
                    selected = isSelected,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(10.dp)
                )
            }
        } else {
            IconButton(
                onClick = onMore,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .size(48.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(30.dp)
                        .clip(CircleShape)
                        .background(PureBlack.copy(alpha = 0.46f)),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.MoreHoriz,
                        contentDescription = "Scene actions",
                        tint = InkPrimary,
                        modifier = Modifier.size(16.dp)
                    )
                }
            }
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .fillMaxWidth()
                .padding(12.dp)
        ) {
            Text(
                text = scene.name,
                color = InkPrimary,
                fontSize = 14.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Spacer(modifier = Modifier.height(2.dp))
            Text(
                text = buildString {
                    if (scene.splatCount > 0) append("${scene.formattedSplats} · ")
                    append(scene.formattedSize)
                },
                style = TabularNumStyle,
                color = InkPrimary.copy(alpha = 0.68f),
                fontSize = 11.5.sp
            )
        }
    }
}

@Composable
private fun SelectionCheckBadge(
    selected: Boolean,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .size(22.dp)
            .clip(CircleShape)
            .background(if (selected) OpticAmber else PureBlack.copy(alpha = 0.55f))
            .border(
                width = 1.5.dp,
                color = if (selected) OpticAmber else InkPrimary.copy(alpha = 0.7f),
                shape = CircleShape
            ),
        contentAlignment = Alignment.Center
    ) {
        if (selected) {
            Icon(
                imageVector = Icons.Rounded.Check,
                contentDescription = "Selected",
                tint = PureBlack,
                modifier = Modifier.size(14.dp)
            )
        }
    }
}

@Composable
private fun EmptyFilterPlaceholder(
    query: String,
    onReset: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(CarbonSurface)
            .padding(horizontal = 24.dp, vertical = 32.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = if (query.isNotBlank()) "No scenes match \"$query\"" else "No scenes in this category yet",
            color = InkPrimary,
            fontSize = 15.sp,
            fontWeight = FontWeight.Medium,
            textAlign = TextAlign.Center
        )
        Spacer(modifier = Modifier.height(10.dp))
        TextButton(onClick = onReset) {
            Text("Show all scenes", color = OpticAmber, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun SculpturalDemoBackdrop(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier.background(Color(0xFF0A0A0C))) {
        val cx = size.width * 0.5f
        val cy = size.height * 0.45f
        val baseR = size.minDimension * 0.28f

        drawCircle(
            brush = Brush.radialGradient(
                colors = listOf(
                    OpticAmber.copy(alpha = 0.16f),
                    Color(0xFF1A1B20).copy(alpha = 0.22f),
                    Color.Transparent
                ),
                center = Offset(cx, cy),
                radius = baseR * 2.1f
            ),
            radius = baseR * 2.1f,
            center = Offset(cx, cy)
        )

        drawCircle(
            color = InkPrimary.copy(alpha = 0.06f),
            radius = baseR * 1.38f,
            center = Offset(cx, cy),
            style = Stroke(width = 1.2f)
        )
        drawCircle(
            color = InkPrimary.copy(alpha = 0.09f),
            radius = baseR * 0.96f,
            center = Offset(cx, cy),
            style = Stroke(width = 1.2f)
        )

        val steps = 84
        for (i in 0 until steps) {
            val u = (i.toFloat() / steps) * (2f * Math.PI.toFloat())
            val r = baseR * (0.68f + 0.30f * cos(3f * u))
            val x = cx + r * cos(2f * u)
            val y = cy + r * sin(2f * u) * 0.84f + baseR * 0.18f * sin(3f * u)
            val depth = 0.5f + 0.5f * sin(3f * u)
            val dotColor = if (depth > 0.72f) OpticAmber.copy(alpha = 0.78f) else InkPrimary.copy(alpha = 0.18f + 0.52f * depth)
            drawCircle(
                color = dotColor,
                radius = 1.6f + 3.0f * depth,
                center = Offset(x, y)
            )
        }
    }
}

@Composable
private fun GalleryBottomDock(
    onOpenTraining: () -> Unit,
    onStartScan: () -> Unit,
    onImportPhotos: () -> Unit,
    modifier: Modifier = Modifier
) {
    val trainingState by SogTrainingService.jobState.collectAsState()
    Column(
        modifier = modifier,
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (trainingState.isRunning) {
            ActiveTrainingIsland(
                state = trainingState,
                onClick = onOpenTraining
            )
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            CaptureDockButton(
                enabled = !trainingState.isRunning,
                onClick = onStartScan
            )

            if (!trainingState.isRunning) {
                Surface(
                    onClick = onImportPhotos,
                    shape = CircleShape,
                    color = CarbonElevated,
                    shadowElevation = 12.dp,
                    modifier = Modifier.height(52.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 18.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhotoLibrary,
                            contentDescription = "3D from Photos",
                            tint = OpticAmber,
                            modifier = Modifier.size(18.dp)
                        )
                        Text(
                            text = "From Photos",
                            color = InkPrimary,
                            fontSize = 14.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            letterSpacing = (-0.2).sp
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ActiveTrainingIsland(
    state: TrainingJobState,
    onClick: () -> Unit
) {
    val thumb by SogTrainingService.previewBitmap.collectAsState()

    Surface(
        onClick = onClick,
        shape = CircleShape,
        color = CarbonElevated,
        shadowElevation = 12.dp
    ) {
        Row(
            modifier = Modifier.padding(start = 8.dp, end = 16.dp, top = 7.dp, bottom = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(28.dp)
                    .clip(CircleShape)
                    .background(CarbonSurface),
                contentAlignment = Alignment.Center
            ) {
                val islandBmp = thumb
                if (islandBmp != null) {
                    Image(
                        bitmap = islandBmp,
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize()
                    )
                } else {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .clip(CircleShape)
                            .background(OpticAmber)
                    )
                }
            }

            Text(
                text = state.sceneName.ifBlank { "Building" },
                color = InkPrimary,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            Text(
                text = "${(state.progressFraction * 100).toInt()}%",
                style = TabularNumStyle,
                color = OpticAmber,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun CaptureDockButton(
    enabled: Boolean,
    onClick: () -> Unit
) {
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed) 0.94f else 1f,
        animationSpec = spring(stiffness = Spring.StiffnessMedium),
        label = "dockScale"
    )

    Surface(
        onClick = onClick,
        enabled = enabled,
        interactionSource = interaction,
        shape = CircleShape,
        color = if (enabled) InkPrimary else CarbonElevated,
        shadowElevation = 14.dp,
        modifier = Modifier
            .scale(scale)
            .height(52.dp)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 24.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(9.dp)
        ) {
            Icon(
                imageVector = Icons.Rounded.Videocam,
                contentDescription = null,
                tint = if (enabled) PureBlack else InkSecondary,
                modifier = Modifier.size(19.dp)
            )
            Text(
                text = if (enabled) "Scan" else "Building…",
                color = if (enabled) PureBlack else InkSecondary,
                fontSize = 14.5.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = (-0.2).sp
            )
        }
    }
}

@Composable
private fun SheetActionRow(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    tint: Color,
    enabled: Boolean = true,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(14.dp),
        color = CarbonElevated,
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = tint,
                modifier = Modifier.size(20.dp)
            )
            Text(
                text = label,
                color = tint,
                fontSize = 15.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }
}

@Composable
private fun EmptyDarkroomStage(
    onStartScan: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(20.dp))
            .background(CarbonSurface)
            .clickable(onClick = onStartScan)
            .padding(horizontal = 24.dp, vertical = 40.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = "Create your first 3D scene",
            color = InkPrimary,
            fontSize = 19.sp,
            fontWeight = FontWeight.SemiBold
        )
        Spacer(modifier = Modifier.height(8.dp))
        Text(
            text = "Scan a 360° object or walk through a space — everything runs 100% offline on your device.",
            color = InkSecondary,
            fontSize = 14.sp,
            textAlign = TextAlign.Center
        )
    }
}
