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

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import java.io.File
import java.util.Locale

class MainActivity : ComponentActivity() {
    private var engine: NativeVcEngine? = null
    private var loopbackEngine: NativeVcEngine? = null
    private var loopback: AudioLoopbackController? = null
    private var clipController: VoiceClipController? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        val baseDir = getExternalFilesDir(null) ?: filesDir
        val modelDir = File(baseDir, "vc_models").apply { mkdirs() }
        val clipDir = File(baseDir, "vc_clips").apply { mkdirs() }

        val initStatus = runCatching {
            val ortMsg = NativeVcEngine.initOrt(applicationInfo.nativeLibraryDir)
            val clipEng = NativeVcEngine(16_000, 24_000)
            val loopEng = NativeVcEngine(16_000, 16_000)
            engine = clipEng
            loopbackEngine = loopEng
            loopback = AudioLoopbackController(loopEng, 16_000)
            clipController = VoiceClipController(clipEng, clipDir, 16_000, 24_000)
            ortMsg
        }.getOrElse { "ERR: ${it.message}" }

        setContent {
            VcProtoTheme {
                VcProtoScreen(
                    engine = engine,
                    loopbackEngine = loopbackEngine,
                    loopback = loopback,
                    clipController = clipController,
                    ortInitStatus = initStatus,
                    modelDirPath = modelDir.absolutePath,
                )
            }
        }
    }

    override fun onDestroy() {
        clipController?.stopAll()
        loopback?.stop()
        engine?.release()
        loopbackEngine?.release()
        super.onDestroy()
    }
}

@Composable
private fun VcProtoTheme(content: @Composable () -> Unit) {
    val context = LocalContext.current
    val dark = isSystemInDarkTheme()
    val scheme = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && dark -> dynamicDarkColorScheme(context)
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> dynamicLightColorScheme(context)
        dark -> darkColorScheme()
        else -> lightColorScheme()
    }
    MaterialTheme(colorScheme = scheme, content = content)
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun VcProtoScreen(
    engine: NativeVcEngine?,
    loopbackEngine: NativeVcEngine?,
    loopback: AudioLoopbackController?,
    clipController: VoiceClipController?,
    ortInitStatus: String,
    modelDirPath: String,
) {
    val context = LocalContext.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }
    fun onUi(block: () -> Unit) = mainHandler.post(block)

    var hasMicPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val permLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasMicPerm = granted
    }

    // 0 = Rekam -> Proses -> Playback (default), 1 = Live Loopback
    var activeTab by remember { mutableIntStateOf(0) }

    // Clip flow states
    var isRecording by remember { mutableStateOf(false) }
    var isProcessing by remember { mutableStateOf(false) }
    var isPlaying by remember { mutableStateOf(false) }
    var playingLabel by remember { mutableStateOf("") }
    var recordedSec by remember { mutableFloatStateOf(0f) }
    var hasRaw by remember { mutableStateOf(false) }
    var hasProcessed by remember { mutableStateOf(false) }
    var clipStatus by remember {
        mutableStateOf("Tekan Rekam Suara, bicara beberapa detik, lalu Stop untuk diproses.")
    }

    // Live loopback states
    var isLoopbackRunning by remember { mutableStateOf(false) }
    var loopbackStatus by remember { mutableStateOf("Siap. Gunakan headset saat loopback.") }

    // Shared voice parameters
    var selectedMode by remember { mutableIntStateOf(NativeVcEngine.MODE_DSP) }
    var selectedPreset by remember { mutableIntStateOf(1) }
    var pitchSt by remember { mutableFloatStateOf(5.5f) }
    var formant by remember { mutableFloatStateOf(0.55f) }
    var robotHz by remember { mutableFloatStateOf(0f) }
    var onnxStatus by remember { mutableStateOf("ORT: $ortInitStatus | Model belum dimuat") }
    var useNnapi by remember { mutableStateOf(false) }
    var lastProfile by remember { mutableStateOf("") }
    var stats by remember { mutableStateOf(VcEngineStats()) }

    fun syncParams() {
        engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
        loopbackEngine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
    }

    DisposableEffect(Unit) {
        engine?.setMode(selectedMode)
        loopbackEngine?.setMode(selectedMode)
        syncParams()
        onDispose {
            clipController?.stopAll()
            loopback?.stop()
        }
    }

    fun triggerProcessClip() {
        val ctrl = clipController ?: return
        ctrl.processRecordedClip(
            onStart = {
                onUi {
                    isProcessing = true
                    hasProcessed = false
                    clipStatus = "Memproses suara di Rust (Formant DSP / ONNX)..."
                }
            },
            onComplete = { st, durSec, _, profile ->
                onUi {
                    isProcessing = false
                    hasProcessed = true
                    stats = st
                    lastProfile = profile
                    val base = String.format(
                        Locale.US,
                        "Selesai! Klip %.1f dtk diproses dalam %.1f ms (RTF %.4f)",
                        durSec,
                        st.lastProcessUs / 1000f,
                        st.avgRtf,
                    )
                    clipStatus = if (profile.isNotBlank()) "$base\n$profile" else base
                }
            },
            onError = { err ->
                onUi {
                    isProcessing = false
                    clipStatus = "Gagal proses: $err"
                }
            },
        )
    }

    val modes = listOf(
        NativeVcEngine.MODE_BYPASS to "Bypass",
        NativeVcEngine.MODE_DSP to "DSP Rust",
        NativeVcEngine.MODE_NEURAL_ONNX to "Neural ONNX",
    )
    val presets = listOf(
        Triple(0, "Natural (0 st)", floatArrayOf(0f, 0f, 0f)),
        Triple(1, "Female DSP", floatArrayOf(5.5f, 0.55f, 0f)),
        Triple(2, "RVC Female (+12 st)", floatArrayOf(12.0f, 0.65f, 0f)),
        Triple(3, "Deep Bass", floatArrayOf(-5.5f, -0.65f, 0f)),
        Triple(4, "Robot", floatArrayOf(-2.0f, -0.25f, 62f)),
    )

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("AZenith VC Prototype") },
            )
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            PrimaryTabRow(selectedTabIndex = activeTab) {
                Tab(
                    selected = activeTab == 0,
                    onClick = {
                        if (isLoopbackRunning) {
                            loopback?.stop()
                            isLoopbackRunning = false
                            loopbackStatus = "Loopback dihentikan."
                        }
                        activeTab = 0
                    },
                    text = { Text("Rekam & Proses") },
                )
                Tab(
                    selected = activeTab == 1,
                    onClick = {
                        clipController?.stopAll()
                        isRecording = false
                        isPlaying = false
                        activeTab = 1
                    },
                    text = { Text("Live Loopback") },
                )
            }

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                if (activeTab == 0) {
                    // Record -> Process -> Playback workflow card
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            val headline = when {
                                isRecording -> String.format(
                                    Locale.US,
                                    "Merekam... %.1f detik",
                                    recordedSec,
                                )
                                isProcessing -> "Memproses Suara..."
                                isPlaying -> "Memutar: $playingLabel"
                                hasProcessed -> "Hasil Siap Diputar"
                                else -> "Rekam -> Proses -> Putar"
                            }
                            Text(text = headline, style = MaterialTheme.typography.titleMedium)
                            Text(
                                text = clipStatus,
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            if (isProcessing) {
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }

                            // Primary Record / Stop & Process button
                            Button(
                                enabled = !isProcessing,
                                onClick = {
                                    if (!hasMicPerm) {
                                        permLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                        return@Button
                                    }
                                    val ctrl = clipController ?: run {
                                        clipStatus = "Engine native gagal dimuat"
                                        return@Button
                                    }
                                    if (isRecording) {
                                        ctrl.stopRecording()
                                    } else {
                                        recordedSec = 0f
                                        hasRaw = false
                                        hasProcessed = false
                                        isRecording = true
                                        clipStatus = "Sedang merekam (16 kHz mono, maks 30 dtk)..."
                                        ctrl.startRecording(
                                            onDurationUpdate = { sec ->
                                                onUi { recordedSec = sec }
                                            },
                                            onFinishedRaw = { samples ->
                                                onUi {
                                                    isRecording = false
                                                    hasRaw = samples > 0
                                                    if (samples > 0) {
                                                        triggerProcessClip()
                                                    } else {
                                                        clipStatus = "Rekaman kosong, coba lagi."
                                                    }
                                                }
                                            },
                                            onError = { err ->
                                                onUi {
                                                    isRecording = false
                                                    clipStatus = "Error rekam: $err"
                                                }
                                            },
                                        )
                                    }
                                },
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text(
                                    when {
                                        !hasMicPerm -> "Izinkan Mikrofon"
                                        isRecording -> "Stop & Proses Suara"
                                        else -> "Rekam Suara"
                                    },
                                )
                            }

                            // Playback & Re-process controls
                            if (hasRaw && !isRecording && !isProcessing) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    FilledTonalButton(
                                        enabled = hasProcessed,
                                        onClick = {
                                            if (isPlaying) {
                                                clipController?.stopPlayback()
                                            } else {
                                                clipController?.playProcessed(
                                                    onStarted = {
                                                        onUi {
                                                            isPlaying = true
                                                            playingLabel = "Suara Hasil"
                                                        }
                                                    },
                                                    onFinished = {
                                                        onUi {
                                                            isPlaying = false
                                                            playingLabel = ""
                                                        }
                                                    },
                                                    onError = { err ->
                                                        onUi {
                                                            isPlaying = false
                                                            clipStatus = "Error play: $err"
                                                        }
                                                    },
                                                )
                                            }
                                        },
                                        modifier = Modifier.weight(1f),
                                    ) {
                                        Text(if (isPlaying && playingLabel == "Suara Hasil") "Stop" else "Putar Hasil")
                                    }

                                    OutlinedButton(
                                        onClick = {
                                            if (isPlaying) {
                                                clipController?.stopPlayback()
                                            } else {
                                                clipController?.playRaw(
                                                    onStarted = {
                                                        onUi {
                                                            isPlaying = true
                                                            playingLabel = "Suara Asli"
                                                        }
                                                    },
                                                    onFinished = {
                                                        onUi {
                                                            isPlaying = false
                                                            playingLabel = ""
                                                        }
                                                    },
                                                    onError = { err ->
                                                        onUi {
                                                            isPlaying = false
                                                            clipStatus = "Error play: $err"
                                                        }
                                                    },
                                                )
                                            }
                                        },
                                        modifier = Modifier.weight(1f),
                                    ) {
                                        Text(if (isPlaying && playingLabel == "Suara Asli") "Stop" else "Putar Asli")
                                    }
                                }

                                OutlinedButton(
                                    onClick = { triggerProcessClip() },
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Text("Proses Ulang dengan Setting Saat Ini")
                                }
                            }
                        }
                    }
                } else {
                    // Live loopback card
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            Text(
                                text = if (isLoopbackRunning) "Loopback Aktif (16 kHz)" else "Loopback Berhenti",
                                style = MaterialTheme.typography.titleMedium,
                            )
                            Text(
                                text = loopbackStatus,
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Button(
                                onClick = {
                                    if (!hasMicPerm) {
                                        permLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                        return@Button
                                    }
                                    val ctrl = loopback ?: run {
                                        loopbackStatus = "Engine native gagal dimuat"
                                        return@Button
                                    }
                                    if (isLoopbackRunning) {
                                        ctrl.stop()
                                        isLoopbackRunning = false
                                        loopbackStatus = "Loopback dihentikan."
                                    } else {
                                        isLoopbackRunning = true
                                        loopbackStatus = "Memproses audio real-time..."
                                        ctrl.start(
                                            onStats = { st -> onUi { stats = st } },
                                            onError = { err ->
                                                onUi {
                                                    isLoopbackRunning = false
                                                    loopbackStatus = "Error: $err"
                                                }
                                            },
                                        )
                                    }
                                },
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text(
                                    when {
                                        !hasMicPerm -> "Izinkan Mikrofon"
                                        isLoopbackRunning -> "Stop Loopback"
                                        else -> "Mulai Loopback"
                                    },
                                )
                            }
                        }
                    }
                }

                // Mode selector
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Mode Engine", style = MaterialTheme.typography.titleSmall)
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        modes.forEachIndexed { index, (modeId, label) ->
                            SegmentedButton(
                                selected = selectedMode == modeId,
                                onClick = {
                                    selectedMode = modeId
                                    engine?.setMode(modeId)
                                    loopbackEngine?.setMode(modeId)
                                },
                                shape = SegmentedButtonDefaults.itemShape(index, modes.size),
                            ) {
                                Text(label)
                            }
                        }
                    }
                }

                // Voice presets
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Preset Suara", style = MaterialTheme.typography.titleSmall)
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        presets.forEach { (id, name, vals) ->
                            FilterChip(
                                selected = selectedPreset == id,
                                onClick = {
                                    selectedPreset = id
                                    pitchSt = vals[0]
                                    formant = vals[1]
                                    robotHz = vals[2]
                                    syncParams()
                                },
                                label = { Text(name) },
                            )
                        }
                    }
                }

                // Sliders
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        text = String.format(Locale.US, "Pitch / RVC f0_up_key: %+.1f semitone", pitchSt),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    @Suppress("DEPRECATION")
                    Slider(
                        value = pitchSt,
                        onValueChange = {
                            pitchSt = it
                            syncParams()
                        },
                        valueRange = -12f..14f,
                    )

                    Text(
                        text = String.format(Locale.US, "Formant (DSP): %+.2f", formant),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    @Suppress("DEPRECATION")
                    Slider(
                        value = formant,
                        onValueChange = {
                            formant = it
                            syncParams()
                        },
                        valueRange = -1f..1f,
                    )

                    Text(
                        text = String.format(Locale.US, "Robot Mod (DSP): %.0f Hz", robotHz),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    @Suppress("DEPRECATION")
                    Slider(
                        value = robotHz,
                        onValueChange = {
                            robotHz = it
                            syncParams()
                        },
                        valueRange = 0f..150f,
                    )
                }

                // RVC v2 / Track 3 Neural ONNX status & loader
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text("Neural ONNX (RVC v2 / Track 3, CPU NEON / NNAPI)", style = MaterialTheme.typography.titleSmall)
                        Text(
                            text = onnxStatus,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("Akselerasi GPU/NPU (NNAPI FP16)", style = MaterialTheme.typography.bodyMedium)
                                Text(
                                    text = "Opsional; otomatis fallback ke CPU NEON jika driver menolak.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Switch(
                                checked = useNnapi,
                                onCheckedChange = { checked ->
                                    useNnapi = checked
                                    engine?.setUseNnapi(checked)
                                },
                            )
                        }
                        Text(
                            text = "Taruh 2 file RVC v2 ONNX di folder:\n$modelDirPath\n1) vec-768-layer-12.onnx (ContentVec)\n2) voice.onnx (model suara cewek RVC v2)\nTips cowok->cewek: pilih preset RVC Female (+12 st).",
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            FilledTonalButton(
                                onClick = {
                                    onnxStatus = "Memeriksa model ONNX (low-RAM sequential)..."
                                    Thread {
                                        val res = engine?.loadOnnxDir(modelDirPath, 4) ?: "ERR: no engine"
                                        onUi {
                                            onnxStatus = "Load ONNX -> $res"
                                            if (res.startsWith("OK:")) {
                                                selectedMode = NativeVcEngine.MODE_NEURAL_ONNX
                                                engine?.setMode(NativeVcEngine.MODE_NEURAL_ONNX)
                                                if (res.contains("RVCv2")) {
                                                    selectedPreset = 2
                                                    pitchSt = 12.0f
                                                    syncParams()
                                                }
                                            }
                                        }
                                    }.start()
                                },
                            ) {
                                Text("Muat Model ONNX")
                            }
                            OutlinedButton(
                                onClick = {
                                    val spkFile = File(modelDirPath, "target.azspk")
                                    val res = engine?.loadSpeaker(spkFile.absolutePath) ?: "ERR: no engine"
                                    onnxStatus = "Load Speaker -> $res"
                                },
                            ) {
                                Text("Muat .azspk")
                            }
                        }
                    }
                }

                // Live telemetry
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text("Telemetri Engine Rust", style = MaterialTheme.typography.titleSmall)
                        val modeName = when (stats.activeMode) {
                            NativeVcEngine.MODE_BYPASS -> "Bypass"
                            NativeVcEngine.MODE_DSP -> "DSP Rust"
                            NativeVcEngine.MODE_NEURAL_ONNX -> "Neural ONNX"
                            else -> "Unknown"
                        }
                        Text(
                            text = buildString {
                                append(
                                    String.format(
                                        Locale.US,
                                        "Active: %s | Neural: %s\nRuns: %d | Last: %.1f ms | RTF: %.4f",
                                        modeName,
                                        if (stats.neuralLoaded) "Loaded" else "Fallback",
                                        stats.chunksProcessed,
                                        stats.lastProcessUs / 1000f,
                                        stats.avgRtf,
                                    ),
                                )
                                if (lastProfile.isNotBlank()) {
                                    append("\n")
                                    append(lastProfile)
                                }
                            },
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }

                Spacer(modifier = Modifier.height(12.dp))
            }
        }
    }
}
