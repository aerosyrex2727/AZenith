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

import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.kyant.backdrop.Backdrop
import com.kyant.backdrop.backdrops.LayerBackdrop
import com.kyant.backdrop.drawBackdrop
import com.kyant.backdrop.effects.blur
import com.kyant.backdrop.effects.lens
import com.kyant.backdrop.effects.vibrancy
import com.kyant.backdrop.highlight.Highlight
import com.kyant.backdrop.shadow.Shadow

val LocalAppBackdrop = compositionLocalOf<LayerBackdrop?> { null }

/**
 * Applies a Liquid Glass surface (vibrancy + frosted blur + SDF lens refraction +
 * specular highlight + soft drop shadow) sampled from [backdrop].
 */
fun Modifier.liquidGlassNavBar(
    backdrop: Backdrop,
    shape: Shape,
    tintColor: Color,
    blurRadius: Dp = 8.dp,
    refractionHeight: Dp = 14.dp,
    refractionAmount: Dp = 28.dp,
    depthEffect: Boolean = true,
    chromaticAberration: Boolean = true
): Modifier = drawBackdrop(
    backdrop = backdrop,
    shape = { shape },
    effects = {
        vibrancy()
        blur(blurRadius.toPx())
        lens(
            refractionHeight.toPx(),
            refractionAmount.toPx(),
            depthEffect,
            chromaticAberration
        )
    },
    highlight = { Highlight.Default },
    shadow = { Shadow.Default },
    onDrawSurface = { drawRect(tintColor) }
)
