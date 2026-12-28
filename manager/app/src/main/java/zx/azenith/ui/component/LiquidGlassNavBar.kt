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

package zx.azenith.ui.component

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.pager.PagerState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.focusProperties
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.kyant.backdrop.Backdrop
import com.kyant.backdrop.backdrops.layerBackdrop
import com.kyant.backdrop.backdrops.rememberCombinedBackdrop
import com.kyant.backdrop.backdrops.rememberLayerBackdrop
import com.kyant.backdrop.drawBackdrop
import com.kyant.backdrop.effects.blur
import com.kyant.backdrop.effects.lens
import com.kyant.backdrop.effects.vibrancy
import com.kyant.backdrop.highlight.Highlight
import com.kyant.backdrop.shadow.Shadow
import kotlinx.coroutines.launch
import zx.azenith.NavItem
import zx.azenith.ui.theme.NavLabelMode
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.tanh

/**
 * Floating Liquid Glass bottom navigation bar with an interactive, draggable
 * refractive lens indicator inspired by iOS 26 Liquid Glass tab bars.
 *
 * At rest, the active tab sits over a crisp translucent pill inside the frosted
 * glass capsule. Pressing or dragging lifts a real refractive lens on top of the
 * tabs that magnifies and bends the icons underneath, tracks the finger with
 * elastic stretch/squash + rubber-band edge damping, ticks haptically across
 * tab boundaries, and switches pages on release.
 */
@Composable
fun LiquidGlassNavBar(
    items: List<NavItem>,
    selectedRoute: String,
    backdrop: Backdrop,
    onItemSelected: (String) -> Unit,
    modifier: Modifier = Modifier,
    pagerState: PagerState? = null,
    selectionRouteOverride: String? = null,
    navScale: Float = 1f,
    navSpacing: Float = 1f,
    navShape: Float = 0.5f,
    navLabels: NavLabelMode = NavLabelMode.SelectedOnly,
    vibrantNav: Boolean = false,
    interactive: Boolean = true,
    applySystemNavInset: Boolean = true
) {
    if (items.isEmpty()) return

    val coroutineScope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val density = LocalDensity.current
    val colorScheme = MaterialTheme.colorScheme
    val isDark = colorScheme.surface.luminanceApprox() < 0.5f

    val latestItems by rememberUpdatedState(items)
    val latestOnItemSelected by rememberUpdatedState(onItemSelected)

    val tabCount = items.size
    val selectedIndex = remember(items, selectedRoute, selectionRouteOverride) {
        val target = selectionRouteOverride ?: selectedRoute
        items.indexOfFirst { it.route == target }.coerceAtLeast(0)
    }

    val navInset = if (applySystemNavInset) {
        WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
    } else {
        0.dp
    }

    val screenWidth = LocalConfiguration.current.screenWidthDp.dp
    val outerHorizontalMargin = (16.dp * navScale * navSpacing).coerceAtLeast(10.dp)
    val maxBarWidth = (screenWidth - outerHorizontalMargin * 2).coerceAtLeast(220.dp)
    val preferredBarWidth = (tabCount * 82f * navScale).dp.coerceAtMost(maxBarWidth)

    val showLabels = navLabels != NavLabelMode.Never
    val barHeight = (if (showLabels) 58.dp else 52.dp) * navScale
    val barInnerPad = 4.dp * navScale
    val barRadius = RoundedCornerShape(percent = (navShape * 100).toInt().coerceIn(18, 50))
    val pillRadius = RoundedCornerShape(percent = (navShape * 100).toInt().coerceIn(18, 50))

    val barTint = when {
        vibrantNav -> colorScheme.primaryContainer.copy(alpha = if (isDark) 0.26f else 0.30f)
        isDark -> colorScheme.surfaceContainer.copy(alpha = 0.24f)
        else -> colorScheme.surfaceContainerLowest.copy(alpha = 0.28f)
    }
    val barSheen = Color.White.copy(alpha = if (isDark) 0.055f else 0.14f)

    val restingPillColor = if (isDark) {
        colorScheme.onSurface.copy(alpha = 0.13f)
    } else {
        colorScheme.onSurface.copy(alpha = 0.09f)
    }

    val lensSurfaceTint = if (isDark) {
        Color.White.copy(alpha = 0.07f)
    } else {
        Color.White.copy(alpha = 0.16f)
    }

    // Secondary backdrop capturing the bar + icons so the lifted lens pill
    // refracts and magnifies the tab glyphs underneath it during drag.
    val tabsBackdrop = rememberLayerBackdrop()
    val combinedBackdrop = rememberCombinedBackdrop(backdrop, tabsBackdrop)

    // Continuous pill position in tab-index units [0 .. tabCount - 1]
    // (can slightly overshoot during rubber-band edge dragging).
    val pillPosition = remember { Animatable(selectedIndex.toFloat()) }
    // 0f = resting pill behind icons, 1f = lifted liquid glass lens on top.
    val pressProgress = remember { Animatable(0f) }
    // Elastic horizontal stretch / vertical squash driven by drag speed.
    val dragStretch = remember { Animatable(0f) }
    var isDragging by remember { mutableStateOf(false) }
    var hoveredIndex by remember { mutableIntStateOf(selectedIndex) }

    // Keep pill synced with pager swipes and external route changes when not dragging.
    LaunchedEffect(pagerState, selectionRouteOverride, selectedIndex, isDragging) {
        if (isDragging) return@LaunchedEffect
        if (pagerState != null && selectionRouteOverride == null) {
            snapshotFlow {
                (pagerState.currentPage + pagerState.currentPageOffsetFraction)
                    .coerceIn(0f, (tabCount - 1).toFloat())
            }.collect { pagePos ->
                if (pagerState.isScrollInProgress) {
                    pillPosition.snapTo(pagePos)
                } else {
                    pillPosition.animateTo(
                        targetValue = pagePos,
                        animationSpec = spring(
                            dampingRatio = 0.72f,
                            stiffness = Spring.StiffnessMediumLow
                        )
                    )
                }
            }
        } else {
            pillPosition.animateTo(
                targetValue = selectedIndex.toFloat(),
                animationSpec = spring(
                    dampingRatio = 0.70f,
                    stiffness = Spring.StiffnessMediumLow
                )
            )
        }
    }

    // Active index shown by icon/label tinting (follows finger while dragging).
    val activeVisualIndex by remember {
        derivedStateOf {
            pillPosition.value.roundToInt().coerceIn(0, tabCount - 1)
        }
    }

    Box(
        modifier = modifier
            .focusProperties { canFocus = false }
            .fillMaxWidth()
            .padding(bottom = navInset + 10.dp * navScale, top = 6.dp * navScale),
        contentAlignment = Alignment.Center
    ) {
        BoxWithConstraints(
            modifier = Modifier
                .width(preferredBarWidth)
                .widthIn(max = maxBarWidth)
                .height(barHeight)
        ) {
            val innerWidthDp = (maxWidth - barInnerPad * 2).coerceAtLeast(1.dp)
            val tabWidthDp = innerWidthDp / tabCount
            val innerWidthPx = with(density) { innerWidthDp.toPx() }
            val tabWidthPx = (innerWidthPx / tabCount).coerceAtLeast(1f)
            val innerPadPx = with(density) { barInnerPad.toPx() }

            // Interactive press + drag gesture across the entire bar.
            val dragModifier = if (interactive) {
                Modifier.pointerInput(tabCount, tabWidthPx, innerPadPx) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        down.consume()

                        isDragging = true
                        val downIndex = ((down.position.x - innerPadPx) / tabWidthPx)
                            .toInt()
                            .coerceIn(0, tabCount - 1)
                        hoveredIndex = downIndex
                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)

                        // Lift the lens immediately and glide to the touched tab.
                        coroutineScope.launch {
                            pressProgress.animateTo(
                                targetValue = 1f,
                                animationSpec = spring(
                                    dampingRatio = 0.62f,
                                    stiffness = 480f
                                )
                            )
                        }
                        coroutineScope.launch {
                            pillPosition.animateTo(
                                targetValue = downIndex.toFloat(),
                                animationSpec = spring(
                                    dampingRatio = 0.68f,
                                    stiffness = 460f
                                )
                            )
                        }

                        var lastX = down.position.x
                        var dragged = false
                        val touchSlop = viewConfiguration.touchSlop

                        while (true) {
                            val event = awaitPointerEvent(PointerEventPass.Main)
                            val change = event.changes.firstOrNull { it.id == down.id }
                                ?: event.changes.firstOrNull()
                                ?: break

                            if (!change.pressed) {
                                change.consume()
                                break
                            }

                            val currentX = change.position.x
                            val dx = currentX - lastX
                            if (!dragged && abs(currentX - down.position.x) > touchSlop) {
                                dragged = true
                            }

                            if (dragged) {
                                change.consume()
                                val rawIndex = ((currentX - innerPadPx) / tabWidthPx) - 0.5f
                                val maxIdx = (tabCount - 1).toFloat()
                                // Soft rubber-band resistance beyond the first/last tab.
                                val dampedIndex = when {
                                    rawIndex < 0f -> -0.18f * tanh((-rawIndex * 2.5f).toDouble()).toFloat()
                                    rawIndex > maxIdx -> maxIdx + 0.18f * tanh(((rawIndex - maxIdx) * 2.5f).toDouble()).toFloat()
                                    else -> rawIndex
                                }
                                coroutineScope.launch {
                                    pillPosition.snapTo(dampedIndex)
                                }

                                // Subtle horizontal stretch proportional to finger speed.
                                val stretchTarget = (abs(dx) / tabWidthPx).coerceIn(0f, 0.22f)
                                coroutineScope.launch {
                                    dragStretch.snapTo(
                                        dragStretch.value * 0.65f + stretchTarget * 0.35f
                                    )
                                }

                                val newHover = dampedIndex.roundToInt().coerceIn(0, tabCount - 1)
                                if (newHover != hoveredIndex) {
                                    hoveredIndex = newHover
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                            lastX = currentX
                        }

                        val targetIdx = hoveredIndex.coerceIn(0, tabCount - 1)
                        isDragging = false
                        latestOnItemSelected(latestItems[targetIdx].route)

                        coroutineScope.launch {
                            pillPosition.animateTo(
                                targetValue = targetIdx.toFloat(),
                                animationSpec = spring(
                                    dampingRatio = 0.65f,
                                    stiffness = 380f
                                )
                            )
                        }
                        coroutineScope.launch {
                            pressProgress.animateTo(
                                targetValue = 0f,
                                animationSpec = spring(
                                    dampingRatio = 0.72f,
                                    stiffness = 420f
                                )
                            )
                        }
                        coroutineScope.launch {
                            dragStretch.animateTo(
                                targetValue = 0f,
                                animationSpec = spring(
                                    dampingRatio = 0.60f,
                                    stiffness = 360f
                                )
                            )
                        }
                    }
                }
            } else {
                Modifier
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .then(dragModifier)
            ) {
                // Layer 1: Outer Liquid Glass bar + resting pill + tab icons/labels.
                // Recorded into [tabsBackdrop] so the lifted lens pill on top can
                // refract and magnify the glyphs underneath it.
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .layerBackdrop(tabsBackdrop)
                        .drawBackdrop(
                            backdrop = backdrop,
                            shape = { barRadius },
                            effects = {
                                vibrancy()
                                blur(6.dp.toPx())
                                lens(
                                    16.dp.toPx(),
                                    32.dp.toPx(),
                                    true,
                                    true
                                )
                            },
                            highlight = { Highlight.Default },
                            shadow = { Shadow.Default },
                            onDrawSurface = {
                                drawRect(barTint)
                                drawRect(barSheen)
                            }
                        )
                        .padding(barInnerPad)
                ) {
                    // Resting indicator pill (sits behind icons for crisp legibility;
                    // fades out as the lifted refractive lens takes over on press).
                    Box(
                        modifier = Modifier
                            .width(tabWidthDp)
                            .fillMaxHeight()
                            .graphicsLayer {
                                translationX = pillPosition.value * tabWidthPx
                                alpha = (1f - pressProgress.value).coerceIn(0f, 1f)
                            }
                            .clip(pillRadius)
                            .background(restingPillColor)
                    )

                    // Tab icons and labels.
                    Row(
                        modifier = Modifier.fillMaxSize(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        items.forEachIndexed { index, item ->
                            val isActive = activeVisualIndex == index
                            val tint by animateColorAsState(
                                targetValue = if (isActive) {
                                    colorScheme.primary
                                } else {
                                    colorScheme.onSurface.copy(alpha = if (isDark) 0.84f else 0.74f)
                                },
                                animationSpec = tween(durationMillis = 160),
                                label = "liquidTabTint"
                            )

                            Column(
                                modifier = Modifier
                                    .weight(1f)
                                    .fillMaxHeight(),
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.Center
                            ) {
                                Icon(
                                    imageVector = item.icon,
                                    contentDescription = stringResource(item.labelRes),
                                    tint = tint,
                                    modifier = Modifier.size((if (showLabels) 22.dp else 24.dp) * navScale)
                                )
                                if (showLabels && (navLabels == NavLabelMode.Always || isActive)) {
                                    Text(
                                        text = stringResource(item.labelRes),
                                        color = tint,
                                        fontSize = (10.5f * navScale).sp,
                                        lineHeight = (12f * navScale).sp,
                                        fontWeight = if (isActive) FontWeight.SemiBold else FontWeight.Medium,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.padding(top = 2.dp * navScale)
                                    )
                                }
                            }
                        }
                    }
                }

                // Layer 2: Lifted interactive Liquid Glass lens pill on top of the icons.
                // Magnifies & refracts the underlying icons/labels as the user presses
                // and drags across tabs, with chromatic dispersion and elastic stretch.
                Box(
                    modifier = Modifier
                        .padding(barInnerPad)
                        .width(tabWidthDp)
                        .fillMaxHeight()
                        .graphicsLayer {
                            val p = pressProgress.value.coerceIn(0f, 1.3f)
                            val s = dragStretch.value
                            translationX = pillPosition.value * tabWidthPx
                            scaleX = 1f + 0.14f * p + s
                            scaleY = 1f + 0.18f * p - s * 0.45f
                            alpha = p.coerceIn(0f, 1f)
                        }
                        .drawBackdrop(
                            backdrop = combinedBackdrop,
                            shape = { pillRadius },
                            effects = {
                                val p = pressProgress.value.coerceIn(0f, 1f)
                                if (p > 0.02f) {
                                    vibrancy()
                                    lens(
                                        (12.dp * p).toPx(),
                                        (28.dp * p).toPx(),
                                        true,
                                        true
                                    )
                                }
                            },
                            highlight = { Highlight.Default },
                            shadow = { Shadow.Default },
                            onDrawSurface = { drawRect(lensSurfaceTint) }
                        )
                )
            }
        }
    }
}

private fun Color.luminanceApprox(): Float =
    0.2126f * red + 0.7152f * green + 0.0722f * blue
