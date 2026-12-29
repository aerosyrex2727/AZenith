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

@file:OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3Api::class)

package zx.azenith.ui.component

import zx.azenith.ui.theme.azShape
import zx.azenith.ui.theme.currentPersonalization
import androidx.compose.ui.graphics.Shape

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.ContentTransform
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FiniteAnimationSpec
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.FlowRowScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MotionScheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import top.yukonga.miuix.kmp.theme.MiuixTheme
import zx.azenith.R
import zx.azenith.ui.viewmodel.ApplistViewmodel

// Expand/collapse is an emphasis moment: width overshoots ~20% then settles.
private val BounceSizeSpring: FiniteAnimationSpec<IntSize> = spring(
    dampingRatio = 0.45f,
    stiffness = 500f
)

// The trailing check pops past 1x on the way in and squashes on the way out.
private val BouncePopSpring: FiniteAnimationSpec<Float> = spring(
    dampingRatio = 0.4f,
    stiffness = 700f
)

/**
 * The app list's filter sheet: one toggle per filter, combinable across groups.
 * The system row is exclusive (show all / only system / hide); every other
 * toggle is independent, so e.g. Games + Disabled yields the disabled games.
 *
 * Each option carries the count it would show if selected, computed from the
 * same predicate as the list itself, so the sheet previews the combination
 * before the tap.
 */
@Composable
fun AppFilterSheet(
    show: Boolean,
    onDismiss: () -> Unit,
    viewModel: ApplistViewmodel,
    onSystemFilterChange: (ApplistViewmodel.SystemFilter) -> Unit,
    onReset: () -> Unit,
    externalHideRequest: Boolean = false,
    onExternalHideConsumed: () -> Unit = {},
) {
    if (!show) return

    val gamesCount by remember(viewModel) { derivedStateOf { viewModel.countIf(games = true) } }
    val enabledCount by remember(viewModel) { derivedStateOf { viewModel.countIf(enabled = true) } }
    val disabledCount by remember(viewModel) { derivedStateOf { viewModel.countIf(disabled = true) } }
    val shownCount = viewModel.filteredApps.size

    AZenithSheetContent(
        show = show,
        onDismiss = onDismiss,
        title = stringResource(R.string.filter_sheet_title),
        subtitle = stringResource(R.string.filter_sheet_subtitle),
        titleBlurBoxed = true,
        externalHideRequest = externalHideRequest,
        onExternalHideConsumed = onExternalHideConsumed,
        content = { dismissSheet ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 560.dp)
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp)
                    .padding(top = 2.dp, bottom = 16.dp)
            ) {
                ShownCountBadge(shownCount = shownCount)

                Spacer(modifier = Modifier.height(16.dp))
                FilterGroup(
                    title = stringResource(R.string.filter_group_type)
                ) {
                    FilterToggleButton(
                        label = stringResource(R.string.filter_games),
                        selected = viewModel.filterGames,
                        count = gamesCount,
                        onClick = { viewModel.filterGames = !viewModel.filterGames }
                    )
                }

                Spacer(modifier = Modifier.height(16.dp))
                FilterGroup(
                    title = stringResource(R.string.filter_group_service)
                ) {
                    FilterToggleButton(
                        label = stringResource(R.string.filter_enabled),
                        selected = viewModel.filterEnabled,
                        count = enabledCount,
                        onClick = { viewModel.filterEnabled = !viewModel.filterEnabled }
                    )
                    FilterToggleButton(
                        label = stringResource(R.string.filter_disabled),
                        selected = viewModel.filterDisabled,
                        count = disabledCount,
                        onClick = { viewModel.filterDisabled = !viewModel.filterDisabled }
                    )
                }

                Spacer(modifier = Modifier.height(16.dp))
                FilterGroup(
                    title = stringResource(R.string.filter_group_system)
                ) {
                    SystemSegmentRow(
                        current = viewModel.systemFilter,
                        onSelect = onSystemFilterChange,
                        modifier = Modifier.fillMaxWidth()
                    )
                }

                Spacer(modifier = Modifier.height(22.dp))
                FilterActions(onReset = onReset, onDismiss = dismissSheet)
            }
        }
    )
}

/**
 * Odometer swap for a number: digits roll upward on the expressive spatial
 * spring while the fade rides the effects spring, per the M3 motion scheme.
 */
private fun odometerSpecs(motion: MotionScheme): ContentTransform =
    (fadeIn(motion.defaultEffectsSpec()) + slideInVertically(motion.defaultSpatialSpec()) { it / 2 }) togetherWith
        (fadeOut(motion.defaultEffectsSpec()) + slideOutVertically(motion.defaultSpatialSpec()) { -it / 2 })

/**
 * A titled filter group. With the blur gate closed the label sits on the sheet
 * above its card, as everywhere else in the app; with it open label and options
 * share one solid split section, so nothing sits directly on the blurred body.
 */
@Composable
private fun FilterGroup(
    title: String,
    modifier: Modifier = Modifier,
    content: @Composable FlowRowScope.() -> Unit,
) {
    Column(modifier = modifier.fillMaxWidth()) {
        Text(
            text = title,
            style = MaterialTheme.typography.labelLarge,
            color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
            modifier = Modifier.padding(start = 2.dp, bottom = 8.dp)
        )
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
            content = content
        )
    }
}

/**
 * The live result badge: the one number that says whether the current
 * combination is what the user wants.
 */
@Composable
private fun ShownCountBadge(shownCount: Int) {
    val motion = MaterialTheme.motionScheme
    val miuix = MiuixTheme.colorScheme
    Box(modifier = Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
        Surface(
            color = miuix.secondaryVariant,
            shape = CircleShape
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 5.dp)
            ) {
                AnimatedContent(
                    targetState = shownCount,
                    transitionSpec = { odometerSpecs(motion) },
                    label = "shownCount"
                ) { n ->
                    Text(
                        text = stringResource(R.string.filter_sheet_count, n),
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.Medium,
                        color = miuix.onSecondaryVariant
                    )
                }
            }
        }
    }
}

/** Reset / Done — full-width 50/50 HyperOS pill action buttons. */
@Composable
private fun FilterActions(onReset: () -> Unit, onDismiss: () -> Unit) {
    val miuix = MiuixTheme.colorScheme
    val btnShape = azShape(14.dp)
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .weight(1f)
                .height(48.dp)
                .clip(btnShape)
                .background(miuix.secondaryVariant)
                .clickable(onClick = onReset),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = stringResource(R.string.reset),
                style = MiuixTheme.textStyles.button,
                fontWeight = FontWeight.Medium,
                color = miuix.onSecondaryVariant
            )
        }
        Box(
            modifier = Modifier
                .weight(1f)
                .height(48.dp)
                .clip(btnShape)
                .background(miuix.primary)
                .clickable(onClick = onDismiss),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = stringResource(R.string.done),
                style = MiuixTheme.textStyles.button,
                fontWeight = FontWeight.Medium,
                color = miuix.onPrimary
            )
        }
    }
}

@Composable
private fun SystemSegmentRow(
    current: ApplistViewmodel.SystemFilter,
    onSelect: (ApplistViewmodel.SystemFilter) -> Unit,
    modifier: Modifier = Modifier,
) {
    val miuix = MiuixTheme.colorScheme
    val options = listOf(
        R.string.filter_system_show to ApplistViewmodel.SystemFilter.SHOW_ALL,
        R.string.filter_system_only to ApplistViewmodel.SystemFilter.ONLY_SYSTEM,
        R.string.filter_system_hide to ApplistViewmodel.SystemFilter.HIDE_SYSTEM,
    )

    Row(
        modifier = modifier
            .clip(azShape(14.dp))
            .background(miuix.secondaryVariant)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        options.forEach { (labelRes, value) ->
            val selected = current == value
            val bg by animateColorAsState(
                targetValue = if (selected) miuix.primary.copy(alpha = 0.16f) else Color.Transparent,
                label = "sysSegBg"
            )
            val fg by animateColorAsState(
                targetValue = if (selected) miuix.primary else miuix.onSecondaryVariant,
                label = "sysSegFg"
            )
            Box(
                modifier = Modifier
                    .weight(1f)
                    .height(40.dp)
                    .clip(azShape(10.dp))
                    .background(bg)
                    .clickable { onSelect(value) },
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = stringResource(labelRes),
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                    color = fg,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
fun FilterToggleButton(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    count: Int? = null,
) {
    val miuix = MiuixTheme.colorScheme
    val motion = MaterialTheme.motionScheme
    val container by animateColorAsState(
        targetValue = if (selected) miuix.primary.copy(alpha = 0.16f) else miuix.secondaryVariant,
        animationSpec = motion.defaultEffectsSpec(),
        label = "chipContainer"
    )
    val content by animateColorAsState(
        targetValue = if (selected) miuix.primary else miuix.onSecondaryVariant,
        animationSpec = motion.defaultEffectsSpec(),
        label = "chipContent"
    )

    val toggleScale = remember { Animatable(1f) }
    var bounceArmed by remember { mutableStateOf(false) }
    LaunchedEffect(selected) {
        if (bounceArmed) {
            toggleScale.snapTo(0.94f)
            toggleScale.animateTo(1f, BouncePopSpring)
        } else {
            bounceArmed = true
        }
    }

    val pillShape = azShape(12.dp)
    Row(
        modifier = modifier
            .graphicsLayer {
                scaleX = toggleScale.value
                scaleY = toggleScale.value
            }
            .animateContentSize(BounceSizeSpring)
            .clip(pillShape)
            .background(container)
            .clickable(onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            color = content
        )
        if (count != null) {
            Spacer(modifier = Modifier.width(6.dp))
            AnimatedContent(
                targetState = count,
                transitionSpec = { odometerSpecs(motion) },
                label = "toggleCount"
            ) { n ->
                Text(
                    text = n.toString(),
                    style = MaterialTheme.typography.labelMedium,
                    color = content.copy(alpha = 0.72f)
                )
            }
        }
        AnimatedVisibility(
            visible = selected,
            enter = scaleIn(
                animationSpec = BouncePopSpring,
                initialScale = 0.4f
            ) + fadeIn(motion.defaultEffectsSpec()),
            exit = scaleOut(
                animationSpec = BouncePopSpring,
                targetScale = 0.4f
            ) + fadeOut(motion.defaultEffectsSpec())
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Spacer(modifier = Modifier.width(6.dp))
                Icon(
                    imageVector = Icons.Default.Check,
                    contentDescription = null,
                    tint = content,
                    modifier = Modifier.size(16.dp)
                )
            }
        }
    }
}
