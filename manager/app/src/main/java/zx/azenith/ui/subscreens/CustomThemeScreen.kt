/*
 * Copyright (C) 2026-2027 Zexshia
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

@file:OptIn(ExperimentalMaterial3ExpressiveApi::class, ExperimentalMaterial3Api::class)

package zx.azenith.ui.subscreens

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Contrast
import androidx.compose.material.icons.filled.FormatSize
import androidx.compose.material.icons.filled.RoundedCorner
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material.icons.outlined.Straighten
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.navigation.NavController
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import top.yukonga.miuix.kmp.basic.Card as MiuixCard
import top.yukonga.miuix.kmp.basic.CardDefaults as MiuixCardDefaults
import top.yukonga.miuix.kmp.basic.MiuixScrollBehavior
import top.yukonga.miuix.kmp.basic.ScrollBehavior as MiuixBarScrollBehavior
import top.yukonga.miuix.kmp.basic.TopAppBar as MiuixTopAppBar
import top.yukonga.miuix.kmp.basic.rememberTopAppBarState as rememberMiuixTopAppBarState
import top.yukonga.miuix.kmp.theme.MiuixTheme
import zx.azenith.R
import zx.azenith.ui.component.CardItem
import zx.azenith.ui.component.ExpressiveColumn
import zx.azenith.ui.component.ExpressiveDropdownItem
import zx.azenith.ui.component.ExpressiveListItem
import zx.azenith.ui.component.ExpressiveSwitchItem
import zx.azenith.ui.component.JumpRow
import zx.azenith.ui.component.LabeledSlider
import zx.azenith.ui.component.MediaBannerEditorDialog
import zx.azenith.ui.component.MiuixArrowBack
import zx.azenith.ui.component.MiuixArrowRight
import zx.azenith.ui.component.RegisterGamepadActions
import zx.azenith.ui.component.ScaffoldContainerColor
import zx.azenith.ui.component.ScaffoldContentColor
import zx.azenith.ui.component.ZenithSnackbarHost
import zx.azenith.ui.component.appBarFade
import zx.azenith.ui.component.cornerLabel
import zx.azenith.ui.component.gamepadNotFocusable
import zx.azenith.ui.component.gamepadScreenEntry
import zx.azenith.ui.component.hazePageSource
import zx.azenith.ui.component.searchJumpTarget
import zx.azenith.ui.navigation.safePopBackStack
import zx.azenith.ui.theme.ColorMode
import zx.azenith.ui.theme.CornerStyle
import zx.azenith.ui.theme.NAV_CENTER
import zx.azenith.ui.theme.NAV_SCALE_DEFAULT
import zx.azenith.ui.theme.NAV_SCALE_MAX
import zx.azenith.ui.theme.NAV_SCALE_MIN
import zx.azenith.ui.theme.NAV_SPACING_MAX
import zx.azenith.ui.theme.NAV_SPACING_MIN
import zx.azenith.ui.theme.NavLabelMode
import zx.azenith.ui.theme.Personalization
import zx.azenith.ui.theme.ThemeController
import zx.azenith.ui.theme.navScalePercent
import zx.azenith.ui.util.clearHeaderImage
import zx.azenith.ui.util.getBannerGradientAlpha
import zx.azenith.ui.util.isBannerImageEnabled
import zx.azenith.ui.util.saveHeaderImage
import zx.azenith.ui.util.setBannerGradientAlpha
import zx.azenith.ui.util.setBannerImageEnabled

private val PERS_ROW_ITEMS: Map<String, Int> = mapOf(
    "pers.section_colors" to 0,
    "pers.roundness" to 2,
    "pers.text_scale" to 2,
    "pers.section_interface" to 3,
    "pers.nav_shape" to 3,
    "pers.nav_spacing" to 3,
    "pers.nav_size" to 3,
    "pers.nav_vibrant" to 3,
    "pers.nav_labels" to 3,
    "pers.banner" to 4,
    "pers.blur" to 4,
    "pers.scroll_animation" to 4
)

@Composable
fun ColorPaletteScreen(navController: NavController) {
    val context = LocalContext.current
    val configuration = LocalConfiguration.current
    val isLandscape = configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE

    val prefs = remember { context.getSharedPreferences("settings", Context.MODE_PRIVATE) }
    val snackbarHostState = remember { SnackbarHostState() }
    val coroutineScope = rememberCoroutineScope()

    var isBannerEnabled by rememberSaveable {
        mutableStateOf(context.isBannerImageEnabled())
    }
    var bannerGradientAlpha by rememberSaveable {
        mutableFloatStateOf(context.getBannerGradientAlpha())
    }
    var pendingEditorUri by remember {
        mutableStateOf<Uri?>(null)
    }
    var isBlurEnabled by rememberSaveable {
        mutableStateOf(prefs.getBoolean("expressive_blur_ui", false))
    }
    var useScrollAnimation by rememberSaveable {
        mutableStateOf(prefs.getBoolean("use_scroll_animation", true))
    }

    var personalization by remember { mutableStateOf(Personalization.read(context)) }
    val persistPersonalization: (Personalization) -> Unit = { next ->
        personalization = next
        prefs.edit()
            .putFloat(Personalization.PREF_TEXT, next.textScale)
            .putString(Personalization.PREF_ROUNDNESS, next.cornerStyle.ordinal.toString())
            .putString(Personalization.PREF_ACCENT, next.accentIntensity.ordinal.toString())
            .putFloat(Personalization.PREF_NAV_SHAPE, next.navRadius)
            .putString(Personalization.PREF_NAV_LABELS, next.navLabels.ordinal.toString())
            .putBoolean(Personalization.PREF_NAV_VIBRANT, next.vibrantNav)
            .putFloat(Personalization.PREF_NAV_SCALE, next.navScale)
            .putFloat(Personalization.PREF_NAV_SPACING, next.navSpacing)
            .apply()
    }

    val savedSettings = remember { ThemeController.getAppSettings(context) }
    var currentColorMode by remember { mutableStateOf(savedSettings.colorMode) }
    val onColorModeChange: (ColorMode) -> Unit = { mode ->
        currentColorMode = mode
        coroutineScope.launch(Dispatchers.IO) {
            prefs.edit().putInt("color_mode", mode.value).commit()
        }
    }
    val isDark = currentColorMode.getDarkThemeValue(isSystemInDarkTheme())

    val lazyListState = rememberLazyListState()
    RegisterGamepadActions(
        enabled = true,
        onBack = {
            navController.safePopBackStack()
            true
        },
        scrollState = lazyListState,
    )
    val scrollBehavior = MiuixScrollBehavior(state = rememberMiuixTopAppBarState())

    val jumpPulse = lazyListState.searchJumpTarget(
        owns = { it.startsWith("pers.") },
        indexOf = { id -> PERS_ROW_ITEMS[id] }
    )

    val imagePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        uri?.let { sourceUri ->
            var sizeBytes = 0L
            context.contentResolver.query(sourceUri, null, null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val sizeIndex = cursor.getColumnIndex(OpenableColumns.SIZE)
                    if (sizeIndex != -1) {
                        sizeBytes = cursor.getLong(sizeIndex)
                    }
                }
            }
            val maxSize = 150 * 1024 * 1024L
            if (sizeBytes > maxSize) {
                coroutineScope.launch {
                    snackbarHostState.showSnackbar(context.getString(R.string.str_max_video_size))
                }
                return@let
            }
            pendingEditorUri = sourceUri
        }
    }

    pendingEditorUri?.let { editUri ->
        MediaBannerEditorDialog(
            sourceUri = editUri,
            onDismiss = { pendingEditorUri = null },
            onSaved = { savedUri ->
                context.saveHeaderImage(savedUri)
                pendingEditorUri = null
                coroutineScope.launch {
                    snackbarHostState.showSnackbar(context.getString(R.string.str_banner_updated))
                }
            }
        )
    }

    val enter = expandVertically(animationSpec = tween(300)) + fadeIn(animationSpec = tween(250))
    val exit = shrinkVertically(animationSpec = tween(250)) + fadeOut(animationSpec = tween(200))

    Scaffold(
        modifier = Modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        snackbarHost = { ZenithSnackbarHost(snackbarHostState) },
        topBar = {
            PaletteTopAppBar(
                onBack = { navController.safePopBackStack() },
                scrollBehavior = scrollBehavior
            )
        },
        contentColor = ScaffoldContentColor(),
        containerColor = ScaffoldContainerColor(MaterialTheme.colorScheme.surface)
    ) { innerPadding ->
        LazyColumn(
            state = lazyListState,
            modifier = Modifier
                .fillMaxSize()
                .hazePageSource()
                .gamepadScreenEntry(scopeKey = "subscreen:color_palette"),
            contentPadding = PaddingValues(
                top = innerPadding.calculateTopPadding() + 8.dp,
                start = 16.dp,
                end = 16.dp,
                bottom = 24.dp + WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
            ),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // 0: KowSU-style Light / Dark visual mode selector
            item(key = "themePreviews") {
                JumpRow(activeId = jumpPulse, entryId = "pers.section_colors") {
                    ThemeModePreviews(
                        isDark = isDark,
                        wide = isLandscape,
                        onSelectLight = { onColorModeChange(ColorMode.LIGHT) },
                        onSelectDark = { onColorModeChange(ColorMode.DARK) }
                    )
                }
            }

            // 1: Follow System card
            item(key = "themePreferences") {
                ExpressiveColumn(
                    content = listOf {
                        ExpressiveSwitchItem(
                            title = stringResource(R.string.common_follow_system),
                            checked = currentColorMode == ColorMode.SYSTEM,
                            onCheckedChange = { followSystem ->
                                val nextMode = if (followSystem) {
                                    ColorMode.SYSTEM
                                } else if (isDark) {
                                    ColorMode.DARK
                                } else {
                                    ColorMode.LIGHT
                                }
                                onColorModeChange(nextMode)
                            }
                        )
                    }
                )
            }

            // 2: Shape & Text card
            item(key = "shapeAndText") {
                val cornerLabels = CornerStyle.entries.map { stringResource(it.labelRes) }
                ExpressiveColumn(
                    content = listOf(
                        {
                            JumpRow(activeId = jumpPulse, entryId = "pers.roundness") {
                                ExpressiveDropdownItem(
                                    title = stringResource(R.string.pers_roundness),
                                    items = cornerLabels,
                                    selectedIndex = personalization.cornerStyle.ordinal,
                                    onItemSelected = { index ->
                                        val style = CornerStyle.entries.getOrElse(index) { CornerStyle.Rounded }
                                        persistPersonalization(personalization.copy(cornerStyle = style))
                                    },
                                    focusKey = "pers.roundness"
                                )
                            }
                        },
                        {
                            CardItem {
                                JumpRow(activeId = jumpPulse, entryId = "pers.text_scale") {
                                    LabeledSlider(
                                        icon = Icons.Filled.FormatSize,
                                        label = stringResource(R.string.pers_text_scale),
                                        value = personalization.textScale,
                                        valueText = "${(personalization.textScale * 100).toInt()}%",
                                        valueRange = 0.85f..1.3f,
                                        steps = 8,
                                        resetDefault = 1f,
                                        commitOnRelease = true,
                                        valueTextOf = { "${(it * 100).toInt()}%" },
                                        onValueChange = {
                                            persistPersonalization(personalization.copy(textScale = it))
                                        }
                                    )
                                }
                            }
                        }
                    )
                )
            }

            // 3: Navigation Bar card
            item(key = "navigationBar") {
                val labelModeItems = NavLabelMode.entries.map { stringResource(it.labelRes) }
                val vibrantBlocked = isBlurEnabled
                JumpRow(activeId = jumpPulse, entryId = "pers.section_interface") {
                    ExpressiveColumn(
                        content = listOf(
                            {
                                CardItem {
                                    JumpRow(activeId = jumpPulse, entryId = "pers.nav_shape") {
                                        LabeledSlider(
                                            icon = Icons.Filled.RoundedCorner,
                                            label = stringResource(R.string.pers_nav_shape),
                                            value = personalization.navRadius,
                                            valueText = cornerLabel(personalization.navRadius, NAV_CENTER),
                                            valueRange = 0f..1f,
                                            steps = 0,
                                            snapTo = NAV_CENTER,
                                            resetDefault = NAV_CENTER,
                                            onValueChange = {
                                                persistPersonalization(personalization.copy(navRadius = it))
                                            }
                                        )
                                    }
                                }
                            },
                            {
                                CardItem {
                                    JumpRow(activeId = jumpPulse, entryId = "pers.nav_spacing") {
                                        LabeledSlider(
                                            icon = Icons.Filled.SwapHoriz,
                                            label = stringResource(R.string.pers_nav_spacing),
                                            value = personalization.navSpacing,
                                            valueText = "${(personalization.navSpacing * 100).toInt()}%",
                                            valueRange = NAV_SPACING_MIN..NAV_SPACING_MAX,
                                            steps = 0,
                                            snapTo = 1f,
                                            resetDefault = 1f,
                                            commitOnRelease = true,
                                            valueTextOf = { "${(it * 100).toInt()}%" },
                                            onValueChange = {
                                                persistPersonalization(personalization.copy(navSpacing = it))
                                            }
                                        )
                                    }
                                }
                            },
                            {
                                CardItem {
                                    JumpRow(activeId = jumpPulse, entryId = "pers.nav_size") {
                                        LabeledSlider(
                                            icon = Icons.Outlined.Straighten,
                                            label = stringResource(R.string.pers_nav_size),
                                            value = personalization.navScale,
                                            valueText = "${navScalePercent(personalization.navScale)}%",
                                            valueRange = NAV_SCALE_MIN..NAV_SCALE_MAX,
                                            steps = 0,
                                            snapTo = NAV_SCALE_DEFAULT,
                                            resetDefault = NAV_SCALE_DEFAULT,
                                            commitOnRelease = true,
                                            valueTextOf = { "${navScalePercent(it)}%" },
                                            onValueChange = {
                                                persistPersonalization(personalization.copy(navScale = it))
                                            }
                                        )
                                    }
                                }
                            },
                            {
                                JumpRow(activeId = jumpPulse, entryId = "pers.nav_vibrant") {
                                    ExpressiveSwitchItem(
                                        title = stringResource(R.string.pers_nav_vibrant),
                                        summary = stringResource(
                                            if (vibrantBlocked) R.string.pers_nav_vibrant_summary_blur
                                            else R.string.pers_nav_vibrant_summary
                                        ),
                                        checked = personalization.vibrantNav && !vibrantBlocked,
                                        enabled = !vibrantBlocked,
                                        onDisabledClick = {
                                            coroutineScope.launch {
                                                snackbarHostState.showSnackbar(
                                                    context.getString(R.string.pers_nav_vibrant_blur_conflict)
                                                )
                                            }
                                        },
                                        onCheckedChange = {
                                            persistPersonalization(personalization.copy(vibrantNav = it))
                                        }
                                    )
                                }
                            },
                            {
                                JumpRow(activeId = jumpPulse, entryId = "pers.nav_labels") {
                                    ExpressiveDropdownItem(
                                        title = stringResource(R.string.pers_nav_labels),
                                        items = labelModeItems,
                                        selectedIndex = personalization.navLabels.ordinal,
                                        onItemSelected = { index ->
                                            val mode = NavLabelMode.entries.getOrElse(index) { NavLabelMode.Always }
                                            persistPersonalization(personalization.copy(navLabels = mode))
                                        },
                                        focusKey = "pers.nav_labels"
                                    )
                                }
                            }
                        )
                    )
                }
            }

            // 4: Banner & Interface card
            item(key = "bannerAndInterface") {
                ExpressiveColumn(
                    content = listOf(
                        {
                            Column(modifier = Modifier.fillMaxWidth()) {
                                JumpRow(activeId = jumpPulse, entryId = "pers.banner") {
                                    ExpressiveSwitchItem(
                                        title = stringResource(R.string.str_enable_banner),
                                        checked = isBannerEnabled,
                                        onCheckedChange = {
                                            isBannerEnabled = it
                                            coroutineScope.launch(Dispatchers.IO) {
                                                context.setBannerImageEnabled(it)
                                            }
                                        }
                                    )
                                }
                                AnimatedVisibility(visible = isBannerEnabled, enter = enter, exit = exit) {
                                    Column(modifier = Modifier.fillMaxWidth()) {
                                        ExpressiveListItem(
                                            onClick = {
                                                imagePicker.launch(
                                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo)
                                                )
                                            },
                                            focusKey = "pers.banner.pick_media",
                                            headlineContent = { Text(stringResource(R.string.str_pick_media)) },
                                            trailingContent = { MiuixArrowRight() }
                                        )
                                        ExpressiveListItem(
                                            onClick = {
                                                context.clearHeaderImage()
                                                coroutineScope.launch {
                                                    snackbarHostState.showSnackbar(
                                                        context.getString(R.string.str_default_banner_toast)
                                                    )
                                                }
                                            },
                                            focusKey = "pers.banner.default",
                                            headlineContent = { Text(stringResource(R.string.default_label)) },
                                            trailingContent = { MiuixArrowRight() }
                                        )
                                        CardItem {
                                            LabeledSlider(
                                                icon = Icons.Filled.Contrast,
                                                label = stringResource(R.string.str_gradient_opacity),
                                                value = bannerGradientAlpha,
                                                valueText = stringResource(
                                                    R.string.str_bannergradientalpha_100_toint,
                                                    (bannerGradientAlpha * 100).toInt()
                                                ),
                                                valueRange = 0f..1f,
                                                steps = 0,
                                                snapTo = 0.5f,
                                                resetDefault = 0.5f,
                                                onValueChange = { newValue ->
                                                    val snapped = if (newValue in 0.47f..0.53f) 0.5f else newValue
                                                    bannerGradientAlpha = snapped
                                                    coroutineScope.launch(Dispatchers.IO) {
                                                        context.setBannerGradientAlpha(snapped)
                                                    }
                                                }
                                            )
                                        }
                                    }
                                }
                            }
                        },
                        {
                            JumpRow(activeId = jumpPulse, entryId = "pers.blur") {
                                ExpressiveSwitchItem(
                                    title = stringResource(R.string.str_expressive_blur),
                                    summary = stringResource(R.string.str_expressive_blur_summary),
                                    checked = isBlurEnabled,
                                    onCheckedChange = {
                                        isBlurEnabled = it
                                        if (it) {
                                            persistPersonalization(personalization.copy(vibrantNav = false))
                                        }
                                        coroutineScope.launch(Dispatchers.IO) {
                                            prefs.edit().putBoolean("expressive_blur_ui", it).commit()
                                        }
                                    }
                                )
                            }
                        },
                        {
                            JumpRow(activeId = jumpPulse, entryId = "pers.scroll_animation") {
                                ExpressiveSwitchItem(
                                    title = stringResource(R.string.str_use_scroll_animation),
                                    summary = stringResource(R.string.str_use_scroll_animation_summary),
                                    checked = useScrollAnimation,
                                    onCheckedChange = {
                                        useScrollAnimation = it
                                        coroutineScope.launch(Dispatchers.IO) {
                                            prefs.edit().putBoolean("use_scroll_animation", it).commit()
                                        }
                                    }
                                )
                            }
                        }
                    )
                )
            }
        }
    }
}

@Composable
private fun ThemeModePreviews(
    isDark: Boolean,
    wide: Boolean,
    onSelectLight: () -> Unit,
    onSelectDark: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        ThemeModePreview(
            title = stringResource(R.string.theme_mode_light),
            dark = false,
            wide = wide,
            selected = !isDark,
            onClick = onSelectLight,
            modifier = Modifier.weight(1f)
        )
        ThemeModePreview(
            title = stringResource(R.string.theme_mode_dark),
            dark = true,
            wide = wide,
            selected = isDark,
            onClick = onSelectDark,
            modifier = Modifier.weight(1f)
        )
    }
}

@Composable
private fun ThemeModePreview(
    title: String,
    dark: Boolean,
    wide: Boolean,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val accent = MiuixTheme.colorScheme.primary
    val outerShape = RoundedCornerShape(24.dp)

    MiuixCard(
        modifier = modifier.selectable(
            selected = selected,
            interactionSource = null,
            indication = null,
            role = Role.RadioButton,
            onClick = onClick
        ),
        cornerRadius = 24.dp,
        insideMargin = PaddingValues(bottom = 6.dp),
        colors = MiuixCardDefaults.defaultColors(color = Color.Transparent)
    ) {
        ThemeModeIllustration(
            dark = dark,
            wide = wide,
            modifier = Modifier
                .fillMaxWidth()
                .border(
                    width = 3.dp,
                    color = if (selected) accent else Color.Transparent,
                    shape = outerShape
                )
                .padding(6.dp)
        )
        Text(
            text = title,
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 8.dp),
            color = if (selected) accent else MiuixTheme.colorScheme.onSurfaceSecondary,
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.Medium,
            textAlign = TextAlign.Center
        )
    }
}

@Composable
private fun ThemeModeIllustration(
    dark: Boolean,
    wide: Boolean,
    modifier: Modifier = Modifier
) {
    val gradient = remember {
        Brush.verticalGradient(listOf(Color(0xFF406EFF), Color(0xFF55B9FA)))
    }
    val panelColor = if (dark) Color.Black.copy(alpha = 0.28f) else Color.White.copy(alpha = 0.24f)
    val lineColor = if (dark) Color.White.copy(alpha = 0.35f) else Color(0xFF285ABC).copy(alpha = 0.6f)

    Canvas(
        modifier = modifier
            .aspectRatio(if (wide) 2f else 1f)
            .clip(RoundedCornerShape(18.dp))
    ) {
        drawRect(brush = gradient)

        val illustrationWidth = size.width * if (wide) 0.7f else 1f
        val start = (size.width - illustrationWidth) / 2f
        val unitX = illustrationWidth / 680f
        val unitY = size.height / 680f
        val cornerUnit = minOf(unitX, unitY)
        repeat(2) { panel ->
            val top = 148f + 208f * panel
            drawRoundRect(
                color = panelColor,
                topLeft = Offset(start + 48f * unitX, top * unitY),
                size = Size(584f * unitX, 176f * unitY),
                cornerRadius = CornerRadius(44f * cornerUnit)
            )
            repeat(2) { line ->
                drawRoundRect(
                    color = lineColor,
                    topLeft = Offset(start + 112f * unitX, (top + 52f + 48f * line) * unitY),
                    size = Size((if (line == 0) 460f else 312f) * unitX, 24f * unitY),
                    cornerRadius = CornerRadius(12f * cornerUnit)
                )
            }
        }
    }
}

@Composable
fun PaletteTopAppBar(
    onBack: () -> Unit,
    scrollBehavior: MiuixBarScrollBehavior
) {
    val colorScheme = MaterialTheme.colorScheme

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .gamepadNotFocusable()
            .appBarFade(colorScheme.surface, scrollBehavior.state.overlappedFraction)
    ) {
        MiuixTopAppBar(
            title = stringResource(R.string.personalization_title),
            color = Color.Transparent,
            scrollBehavior = scrollBehavior,
            defaultWindowInsetsPadding = true,
            navigationIcon = {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier
                        .padding(start = 8.dp)
                        .focusProperties { canFocus = false }
                ) {
                    MiuixArrowBack()
                }
            }
        )
    }
}
