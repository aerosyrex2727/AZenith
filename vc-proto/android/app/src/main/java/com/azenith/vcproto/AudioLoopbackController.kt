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

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Process
import java.util.concurrent.atomic.AtomicBoolean

class AudioLoopbackController(
    private val engine: NativeVcEngine,
    private val sampleRate: Int = 16_000,
) {
    private val running = AtomicBoolean(false)
    private var workerThread: Thread? = null

    val isRunning: Boolean
        get() = running.get()

    @SuppressLint("MissingPermission")
    fun start(
        onStats: (VcEngineStats) -> Unit,
        onError: (String) -> Unit,
    ) {
        if (!running.compareAndSet(false, true)) return

        val thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val chunkSamples = (sampleRate / 50).coerceAtLeast(320) // 20 ms
            val minRec = AudioRecord.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(chunkSamples * 4)
            val minPlay = AudioTrack.getMinBufferSize(
                sampleRate,
                AudioFormat.CHANNEL_OUT_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(chunkSamples * 4)

            var recorder: AudioRecord? = null
            var player: AudioTrack? = null
            try {
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minRec,
                )
                player = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build(),
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build(),
                    )
                    .setBufferSizeInBytes(minPlay)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                    .build()

                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    onError("AudioRecord gagal init")
                    running.set(false)
                    return@Thread
                }

                engine.reset()
                recorder.startRecording()
                player.play()

                val inBuf = ShortArray(chunkSamples)
                val outBuf = ShortArray(chunkSamples)
                var statTick = 0

                while (running.get()) {
                    val read = recorder.read(inBuf, 0, inBuf.size, AudioRecord.READ_BLOCKING)
                    if (read > 0) {
                        val processed = engine.processPcm(inBuf, outBuf, read)
                        if (processed > 0) {
                            player.write(outBuf, 0, processed, AudioTrack.WRITE_BLOCKING)
                        }
                        statTick++
                        if (statTick >= 10) { // update UI ~5 Hz
                            statTick = 0
                            onStats(engine.readStats())
                        }
                    }
                }
            } catch (t: Throwable) {
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                running.set(false)
                runCatching { recorder?.stop() }
                runCatching { recorder?.release() }
                runCatching { player?.stop() }
                runCatching { player?.release() }
            }
        }, "azenith-vc-audio")

        workerThread = thread
        thread.start()
    }

    fun stop() {
        running.set(false)
        workerThread?.join(500)
        workerThread = null
    }
}
