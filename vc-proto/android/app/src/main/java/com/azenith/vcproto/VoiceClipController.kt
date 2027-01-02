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
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

class VoiceClipController(
    private val engine: NativeVcEngine,
    private val outputDir: File,
    private val recordSampleRate: Int = 16_000,
    private val outputSampleRate: Int = 24_000,
) {
    private val recording = AtomicBoolean(false)
    private val playing = AtomicBoolean(false)
    private val processing = AtomicBoolean(false)

    private var recordThread: Thread? = null
    private var playThread: Thread? = null

    @Volatile
    private var rawClip: ShortArray? = null

    @Volatile
    private var processedClip: ShortArray? = null

    val hasRawClip: Boolean
        get() = rawClip?.isNotEmpty() == true

    val hasProcessedClip: Boolean
        get() = processedClip?.isNotEmpty() == true

    @SuppressLint("MissingPermission")
    fun startRecording(
        onDurationUpdate: (Float) -> Unit,
        onFinishedRaw: (Int) -> Unit,
        onError: (String) -> Unit,
    ) {
        stopPlayback()
        if (processing.get()) return
        if (!recording.compareAndSet(false, true)) return

        val thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            val chunkSamples = (recordSampleRate / 20).coerceAtLeast(800) // 50 ms
            val minBuf = AudioRecord.getMinBufferSize(
                recordSampleRate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(chunkSamples * 4)

            var recorder: AudioRecord? = null
            try {
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.MIC,
                    recordSampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf,
                )
                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    recording.set(false)
                    onError("AudioRecord gagal init")
                    return@Thread
                }

                val maxSamples = recordSampleRate * 30 // cap 30 seconds for safe prototype RAM
                val chunks = ArrayList<ShortArray>()
                var totalSamples = 0
                val buf = ShortArray(chunkSamples)

                recorder.startRecording()
                while (recording.get() && totalSamples < maxSamples) {
                    val read = recorder.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
                    if (read > 0) {
                        chunks.add(buf.copyOf(read))
                        totalSamples += read
                        onDurationUpdate(totalSamples.toFloat() / recordSampleRate.toFloat())
                    }
                }

                val merged = ShortArray(totalSamples)
                var offset = 0
                for (c in chunks) {
                    System.arraycopy(c, 0, merged, offset, c.size)
                    offset += c.size
                }
                chunks.clear()
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
                recorder = null
                recording.set(false)

                rawClip = merged
                processedClip = null
                runCatching { writeWav(File(outputDir, "clip_raw.wav"), merged, recordSampleRate) }
                onFinishedRaw(totalSamples)
            } catch (t: Throwable) {
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                recording.set(false)
                runCatching { recorder?.stop() }
                runCatching { recorder?.release() }
            }
        }, "azenith-vc-record")

        recordThread = thread
        thread.start()
    }

    fun stopRecording() {
        recording.set(false)
    }

    fun processRecordedClip(
        onStart: () -> Unit,
        onComplete: (VcEngineStats, Float, String, String) -> Unit,
        onError: (String) -> Unit,
    ) {
        val input = rawClip
        if (input == null || input.isEmpty()) {
            onError("Belum ada rekaman suara")
            return
        }
        stopPlayback()
        if (!processing.compareAndSet(false, true)) return

        onStart()
        Thread({
            try {
                Log.i("AZenithVC", "processRecordedClip start: samples=${input.size} (${input.size / recordSampleRate.toFloat()}s)")
                val out = engine.processClip(input)
                if (out == null || out.isEmpty()) {
                    val detail = engine.getLastError().ifBlank { "hasil kosong" }
                    Log.e("AZenithVC", "processRecordedClip failed: $detail")
                    onError("Rust error: $detail")
                } else {
                    processedClip = out
                    val outFile = File(outputDir, "clip_processed.wav")
                    runCatching { writeWav(outFile, out, outputSampleRate) }
                    val stats = engine.readStats()
                    val profile = engine.getLastProfile()
                    val durSec = out.size.toFloat() / outputSampleRate.toFloat()
                    Log.i("AZenithVC", "processRecordedClip done: out=${out.size} samples, ${stats.lastProcessUs / 1000f}ms, rtf=${stats.avgRtf}, $profile")
                    onComplete(stats, durSec, outFile.absolutePath, profile)
                }
            } catch (t: Throwable) {
                Log.e("AZenithVC", "processRecordedClip exception", t)
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                processing.set(false)
            }
        }, "azenith-vc-process").start()
    }

    fun playProcessed(onStarted: () -> Unit, onFinished: () -> Unit, onError: (String) -> Unit) {
        val clip = processedClip
        if (clip == null || clip.isEmpty()) {
            onError("Belum ada hasil suara untuk diputar")
            return
        }
        playClip(clip, outputSampleRate, onStarted, onFinished, onError)
    }

    fun playRaw(onStarted: () -> Unit, onFinished: () -> Unit, onError: (String) -> Unit) {
        val clip = rawClip
        if (clip == null || clip.isEmpty()) {
            onError("Belum ada suara asli untuk diputar")
            return
        }
        playClip(clip, recordSampleRate, onStarted, onFinished, onError)
    }

    private fun playClip(
        clip: ShortArray,
        playRate: Int,
        onStarted: () -> Unit,
        onFinished: () -> Unit,
        onError: (String) -> Unit,
    ) {
        stopPlayback()
        if (!playing.compareAndSet(false, true)) return

        val thread = Thread({
            var track: AudioTrack? = null
            try {
                val minBuf = AudioTrack.getMinBufferSize(
                    playRate,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(playRate / 10 * 2)

                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build(),
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(playRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build(),
                    )
                    .setBufferSizeInBytes(minBuf)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()

                onStarted()
                track.play()

                val step = 1024
                var idx = 0
                while (playing.get() && idx < clip.size) {
                    val count = (clip.size - idx).coerceAtMost(step)
                    val written = track.write(clip, idx, count, AudioTrack.WRITE_BLOCKING)
                    if (written <= 0) break
                    idx += written
                }
            } catch (t: Throwable) {
                onError(t.message ?: t.javaClass.simpleName)
            } finally {
                playing.set(false)
                runCatching { track?.stop() }
                runCatching { track?.release() }
                onFinished()
            }
        }, "azenith-vc-play")

        playThread = thread
        thread.start()
    }

    fun stopPlayback() {
        playing.set(false)
        playThread?.join(300)
        playThread = null
    }

    fun stopAll() {
        recording.set(false)
        stopPlayback()
        recordThread?.join(300)
        recordThread = null
    }

    private fun writeWav(file: File, pcm: ShortArray, sr: Int) {
        val dataBytes = pcm.size * 2
        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataBytes)
            put("WAVEfmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(1) // PCM
            putShort(1) // mono
            putInt(sr)
            putInt(sr * 2)
            putShort(2)
            putShort(16)
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataBytes)
        }
        val body = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
        for (s in pcm) body.putShort(s)
        FileOutputStream(file).use { fos ->
            fos.write(header.array())
            fos.write(body.array())
        }
    }
}
