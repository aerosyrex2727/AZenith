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
