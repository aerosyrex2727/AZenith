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

package zx.azenith.ui.util

import android.content.Context
import android.provider.Settings
import androidx.compose.ui.MotionDurationScale

/**
 * View animators multiply their duration by the system "Animator duration scale".
 * [fixedAnimDuration] pre-divides by that scale so the on-screen result stays at 1x.
 */
object FixedMotion {
    private fun systemScale(context: Context): Float = runCatching {
        Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
    }.getOrDefault(1f)

    fun fixedAnimDuration(context: Context, baseMs: Long): Long {
        val scale = systemScale(context)
        if (scale <= 0f) return baseMs
        return (baseMs / scale).toLong().coerceAtLeast(1L)
    }
}

/**
 * Compose counterpart of [FixedMotion.fixedAnimDuration]: installing this element
 * (scaleFactor 1f) in an animation coroutine's context replaces the system
 * MotionDurationScale the Recomposer propagates from "Animator duration scale", so
 * `tween`/`spring` durations (and spring frame stepping) always run at 1x, while plain
 * coroutine `delay()` — which was never scaled — stays in sync with them. At system
 * scale 0 the motion still plays instead of finishing on the next frame.
 */
val FixedMotionDurationScale: MotionDurationScale = object : MotionDurationScale {
    override val scaleFactor: Float = 1f
}
