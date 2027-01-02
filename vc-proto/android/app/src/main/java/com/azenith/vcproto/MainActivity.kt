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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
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
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import java.io.File
import java.util.Locale

class MainActivity : ComponentActivity() {
    private var engine: NativeVcEngine? = null
    private var loopback: AudioLoopbackController? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        val initStatus = runCatching {
            val ortMsg = NativeVcEngine.initOrt(applicationInfo.nativeLibraryDir)
            val eng = NativeVcEngine(16_000, 16_000)
            engine = eng
            loopback = AudioLoopbackController(eng, 16_000)
            ortMsg
        }.getOrElse { "ERR: ${it.message}" }

        val modelDir = File(getExternalFilesDir(null) ?: filesDir, "vc_models").apply { mkdirs() }

        setContent {
            VcProtoTheme {
                VcProtoScreen(
                    engine = engine,
                    loopback = loopback,
                    ortInitStatus = initStatus,
                    modelDirPath = modelDir.absolutePath,
                )
            }
        }
    }

    override fun onDestroy() {
        loopback?.stop()
        engine?.release()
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
    loopback: AudioLoopbackController?,
    ortInitStatus: String,
    modelDirPath: String,
) {
    val context = LocalContext.current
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

    var isRunning by remember { mutableStateOf(false) }
    var selectedMode by remember { mutableIntStateOf(NativeVcEngine.MODE_DSP) }
    var selectedPreset by remember { mutableIntStateOf(1) }
    var pitchSt by remember { mutableFloatStateOf(5.5f) }
    var formant by remember { mutableFloatStateOf(0.65f) }
    var robotHz by remember { mutableFloatStateOf(0f) }
    var statusMessage by remember { mutableStateOf("Siap. Gunakan headset saat loopback.") }
    var onnxStatus by remember { mutableStateOf("ORT: $ortInitStatus | Model belum dimuat") }
    var stats by remember { mutableStateOf(VcEngineStats()) }

    DisposableEffect(Unit) {
        engine?.setMode(selectedMode)
        engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
        onDispose { loopback?.stop() }
    }

    val modes = listOf(
        NativeVcEngine.MODE_BYPASS to "Bypass",
        NativeVcEngine.MODE_DSP to "DSP Rust",
        NativeVcEngine.MODE_NEURAL_ONNX to "Neural ONNX",
    )
    val presets = listOf(
        Triple(0, "Natural", floatArrayOf(0f, 0f, 0f)),
        Triple(1, "Female", floatArrayOf(5.5f, 0.65f, 0f)),
        Triple(2, "Anime", floatArrayOf(8.5f, 0.85f, 0f)),
        Triple(3, "Deep Bass", floatArrayOf(-5.5f, -0.75f, 0f)),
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
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            // Primary action & status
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
                        text = if (isRunning) "Loopback Aktif (16 kHz)" else "Loopback Berhenti",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Text(
                        text = statusMessage,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Button(
                            onClick = {
                                if (!hasMicPerm) {
                                    permLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                    return@Button
                                }
                                val ctrl = loopback ?: run {
                                    statusMessage = "Engine native gagal dimuat"
                                    return@Button
                                }
                                if (isRunning) {
                                    ctrl.stop()
                                    isRunning = false
                                    statusMessage = "Loopback dihentikan."
                                } else {
                                    isRunning = true
                                    statusMessage = "Memproses audio real-time..."
                                    ctrl.start(
                                        onStats = { st -> stats = st },
                                        onError = { err ->
                                            isRunning = false
                                            statusMessage = "Error: $err"
                                        },
                                    )
                                }
                            },
                            modifier = Modifier.weight(1f),
                        ) {
                            Text(
                                when {
                                    !hasMicPerm -> "Izinkan Mikrofon"
                                    isRunning -> "Stop Loopback"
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
                Text("Preset Suara (DSP Fallback)", style = MaterialTheme.typography.titleSmall)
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
                                engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
                            },
                            label = { Text(name) },
                        )
                    }
                }
            }

            // Sliders
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = String.format(Locale.US, "Pitch: %+.1f semitone", pitchSt),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Slider(
                    value = pitchSt,
                    onValueChange = {
                        pitchSt = it
                        engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
                    },
                    valueRange = -12f..12f,
                )

                Text(
                    text = String.format(Locale.US, "Formant Tilt: %+.2f", formant),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Slider(
                    value = formant,
                    onValueChange = {
                        formant = it
                        engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
                    },
                    valueRange = -1f..1f,
                )

                Text(
                    text = String.format(Locale.US, "Robot Mod: %.0f Hz", robotHz),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Slider(
                    value = robotHz,
                    onValueChange = {
                        robotHz = it
                        engine?.setDspParams(pitchSt, formant, robotHz, 1.0f)
                    },
                    valueRange = 0f..150f,
                )
            }

            // Track 3 Neural ONNX status & loader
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
                    Text("Track 3 Neural ONNX (XNNPACK)", style = MaterialTheme.typography.titleSmall)
                    Text(
                        text = onnxStatus,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        text = "Folder model:\n$modelDirPath\n(content_encoder.onnx, acoustic_f0.onnx, vocoder_istft.onnx)",
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilledTonalButton(
                            onClick = {
                                val res = engine?.loadOnnxDir(modelDirPath, 2) ?: "ERR: no engine"
                                onnxStatus = "Load ONNX -> $res"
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
                            Text("Muat target.azspk")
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
                        text = String.format(
                            Locale.US,
                            "Active: %s | Neural: %s\nChunks: %d | Last: %d us | Avg RTF: %.4f",
                            modeName,
                            if (stats.neuralLoaded) "Loaded" else "Fallback",
                            stats.chunksProcessed,
                            stats.lastProcessUs,
                            stats.avgRtf,
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                    )
                }
            }

            Spacer(modifier = Modifier.height(12.dp))
        }
    }
}
