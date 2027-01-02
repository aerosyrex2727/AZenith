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

package com.azenith.vcproto

data class VcEngineStats(
    val chunksProcessed: Long = 0L,
    val lastProcessUs: Long = 0L,
    val avgRtf: Float = 0f,
    val activeMode: Int = 1,
    val neuralLoaded: Boolean = false,
)

class NativeVcEngine(
    inSampleRate: Int = 16_000,
    outSampleRate: Int = 16_000,
) {
    private var handle: Long = 0L
    private val statsScratch = FloatArray(5)

    init {
        handle = nativeCreate(inSampleRate, outSampleRate)
    }

    fun setMode(mode: Int) {
        if (handle != 0L) nativeSetMode(handle, mode)
    }

    fun setDspPreset(presetId: Int) {
        if (handle != 0L) nativeSetDspPreset(handle, presetId)
    }

    fun setDspParams(pitchSemitones: Float, formantShift: Float, robotHz: Float, mix: Float) {
        if (handle != 0L) {
            nativeSetDspParams(handle, pitchSemitones, formantShift, robotHz, mix)
        }
    }

    fun setUseNnapi(enabled: Boolean) {
        if (handle != 0L) nativeSetUseNnapi(handle, enabled)
    }

    fun getLastProfile(): String {
        if (handle == 0L) return ""
        return nativeGetLastProfile(handle)
    }

    fun loadOnnxDir(dirPath: String, numThreads: Int = 2): String {
        if (handle == 0L) return "ERR: released"
        return nativeLoadOnnxDir(handle, dirPath, numThreads)
    }

    fun loadSpeaker(spkPath: String): String {
        if (handle == 0L) return "ERR: released"
        return nativeLoadSpeaker(handle, spkPath)
    }

    fun processPcm(input: ShortArray, output: ShortArray, length: Int): Int {
        if (handle == 0L) return -1
        return nativeProcessPcm(handle, input, output, length)
    }

    fun processClip(input: ShortArray): ShortArray? {
        if (handle == 0L || input.isEmpty()) return null
        return nativeProcessClip(handle, input)
    }

    fun getLastError(): String {
        if (handle == 0L) return "released"
        return nativeGetLastError(handle)
    }

    fun readStats(): VcEngineStats {
        if (handle == 0L) return VcEngineStats()
        if (!nativeGetStats(handle, statsScratch)) return VcEngineStats()
        return VcEngineStats(
            chunksProcessed = statsScratch[0].toLong(),
            lastProcessUs = statsScratch[1].toLong(),
            avgRtf = statsScratch[2],
            activeMode = statsScratch[3].toInt(),
            neuralLoaded = statsScratch[4] >= 0.5f,
        )
    }

    fun reset() {
        if (handle != 0L) nativeReset(handle)
    }

    fun release() {
        if (handle != 0L) {
            nativeRelease(handle)
            handle = 0L
        }
    }

    companion object {
        const val MODE_BYPASS = 0
        const val MODE_DSP = 1
        const val MODE_NEURAL_ONNX = 2

        @Volatile
        private var libLoaded = false

        fun ensureLoaded(): Boolean {
            if (!libLoaded) {
                synchronized(this) {
                    if (!libLoaded) {
                        System.loadLibrary("azenith_vc")
                        libLoaded = true
                    }
                }
            }
            return libLoaded
        }

        fun initOrt(nativeLibraryDir: String): String {
            ensureLoaded()
            return nativeInitOrt("$nativeLibraryDir/libonnxruntime.so")
        }

        @JvmStatic
        private external fun nativeInitOrt(libPath: String): String

        @JvmStatic
        private external fun nativeCreate(inSr: Int, outSr: Int): Long

        @JvmStatic
        private external fun nativeRelease(handle: Long)

        @JvmStatic
        private external fun nativeReset(handle: Long)

        @JvmStatic
        private external fun nativeSetMode(handle: Long, mode: Int)

        @JvmStatic
        private external fun nativeSetDspPreset(handle: Long, presetId: Int)

        @JvmStatic
        private external fun nativeSetDspParams(
            handle: Long,
            pitchSemitones: Float,
            formantShift: Float,
            robotHz: Float,
            mix: Float,
        )

        @JvmStatic
        private external fun nativeLoadOnnxDir(handle: Long, dirPath: String, numThreads: Int): String

        @JvmStatic
        private external fun nativeLoadSpeaker(handle: Long, spkPath: String): String

        @JvmStatic
        private external fun nativeProcessPcm(
            handle: Long,
            input: ShortArray,
            output: ShortArray,
            length: Int,
        ): Int

        @JvmStatic
        private external fun nativeProcessClip(
            handle: Long,
            input: ShortArray,
        ): ShortArray?

        @JvmStatic
        private external fun nativeSetUseNnapi(handle: Long, enabled: Boolean)

        @JvmStatic
        private external fun nativeGetLastProfile(handle: Long): String

        @JvmStatic
        private external fun nativeGetLastError(handle: Long): String

        @JvmStatic
        private external fun nativeGetStats(handle: Long, outStats: FloatArray): Boolean
    }
}
