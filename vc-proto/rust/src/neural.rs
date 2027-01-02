// Copyright (C) 2026-2027 Zexshia
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Track 3 Streaming Neural Voice Conversion backend powered by ONNX Runtime (`ort` + XNNPACK).
//!
//! Expected ONNX model directory layout:
//! - `content_encoder.onnx` : Streaming PPG / Conformer / Zipformer encoder
//!     - Inputs : `mel` `[1, 19, 80]` (plus optional `energy` `[1, 19, 1]`, `kv_cache`, `conv_cache`)
//!     - Outputs: `ppg` `[1, 16, D]` (plus optional updated caches)
//! - `acoustic_f0.onnx`     : AdaLN multi-speaker acoustic + F0 predictor
//!     - Inputs : `ppg` `[1, 16, D]`, `speaker` `[1, 192]` (plus optional caches)
//!     - Outputs: `mel` `[1, 16, M]`, `f0` `[1, 16, 1]` (plus optional updated caches)
//! - `vocoder_istft.onnx`   : Streaming NSF-iSTFTNet 24 kHz vocoder
//!     - Inputs : `mel` `[1, 16, M]`, `f0` `[1, 16, 1]` (plus optional `phase_cache`)
//!     - Outputs: `audio` `[1, 3840]` @ 24 kHz (plus optional `phase_cache_out`)
//! - `speaker_encoder.onnx` (optional offline): WeSpeaker CAM++ / ECAPA-TDNN
//!     - Inputs : `mel` `[1, T, 80]`
//!     - Outputs: `embedding` `[1, 192]`

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::ep::{CPU, XNNPACK};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::mel::{CHUNK_FRAMES, CHUNK_STRIDE_FRAMES, MEL_BINS, MelChunk};
use crate::speaker::{SPEAKER_DIM, SpeakerProfile};

pub const VOCODER_SR: u32 = 24_000;
pub const VOCODER_HOP: usize = 240; // 10 ms @ 24 kHz
pub const VOCODER_CHUNK_SAMPLES: usize = CHUNK_STRIDE_FRAMES * VOCODER_HOP; // 3840 samples = 160 ms

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Dynamically load `libonnxruntime.so` once (supplied by `onnxruntime-android` AAR on Android).
pub fn init_ort_library(lib_path: &str) -> Result<(), String> {
    let res = ORT_ENV.get_or_init(|| {
        let builder = ort::init_from(lib_path)
            .map_err(|e| format!("failed to load ORT dylib '{lib_path}': {e}"))?;
        builder
            .with_name("azenith-vc")
            .build()
            .map_err(|e| format!("failed to build ORT environment: {e}"))
    });
    match res {
        Ok(_) => Ok(()),
        Err(e) => Err(e.clone()),
    }
}

fn ort_environment() -> Result<&'static Environment, String> {
    match ORT_ENV.get() {
        Some(Ok(env)) => Ok(env),
        Some(Err(e)) => Err(e.clone()),
        None => Err("ONNX Runtime not initialized; call init_ort_library first".to_string()),
    }
}

pub struct NeuralModelPaths<'a> {
    pub content_encoder: &'a Path,
    pub acoustic_f0: &'a Path,
    pub vocoder_istft: &'a Path,
    pub speaker_encoder: Option<&'a Path>,
}

pub struct NeuralPipeline {
    content_sess: Session,
    acoustic_sess: Session,
    vocoder_sess: Session,
    speaker_sess: Option<Session>,
    speaker: SpeakerProfile,
    /// Optional streaming state buffers persisted across chunks.
    content_state: Vec<f32>,
    acoustic_state: Vec<f32>,
    vocoder_phase: [f32; 9],
}

impl NeuralPipeline {
    pub fn load(paths: NeuralModelPaths<'_>, num_threads: usize) -> Result<Self, String> {
        let threads = num_threads.clamp(1, 4);
        let content_sess = build_session(paths.content_encoder, threads)?;
        let acoustic_sess = build_session(paths.acoustic_f0, threads)?;
        let vocoder_sess = build_session(paths.vocoder_istft, threads)?;
        let speaker_sess = match paths.speaker_encoder {
            Some(p) if p.exists() => Some(build_session(p, threads)?),
            _ => None,
        };

        Ok(Self {
            content_sess,
            acoustic_sess,
            vocoder_sess,
            speaker_sess,
            speaker: SpeakerProfile::neutral(),
            content_state: Vec::new(),
            acoustic_state: Vec::new(),
            vocoder_phase: [0.0; 9],
        })
    }

    pub fn load_from_dir(dir: &Path, num_threads: usize) -> Result<Self, String> {
        let content = dir.join("content_encoder.onnx");
        let acoustic = dir.join("acoustic_f0.onnx");
        let vocoder = dir.join("vocoder_istft.onnx");
        let spk = dir.join("speaker_encoder.onnx");
        for (label, p) in [
            ("content_encoder.onnx", &content),
            ("acoustic_f0.onnx", &acoustic),
            ("vocoder_istft.onnx", &vocoder),
        ] {
            if !p.exists() {
                return Err(format!("missing required ONNX model: {} ({})", label, p.display()));
            }
        }
        Self::load(
            NeuralModelPaths {
                content_encoder: &content,
                acoustic_f0: &acoustic,
                vocoder_istft: &vocoder,
                speaker_encoder: spk.exists().then_some(spk.as_path()),
            },
            num_threads,
        )
    }

    pub fn set_speaker(&mut self, profile: SpeakerProfile) {
        self.speaker = profile;
    }

    pub fn speaker(&self) -> &SpeakerProfile {
        &self.speaker
    }

    pub fn reset_caches(&mut self) {
        self.content_state.clear();
        self.acoustic_state.clear();
        self.vocoder_phase = [0.0; 9];
    }

    /// Run offline speaker embedding extraction (`CAM++` / `ECAPA-TDNN`) on `[T, 80]` log-Mel.
    pub fn extract_speaker_embedding(
        &mut self,
        name: &str,
        mel_frames: &[f32],
        num_frames: usize,
    ) -> Result<SpeakerProfile, String> {
        let sess = self
            .speaker_sess
            .as_mut()
            .ok_or_else(|| "speaker_encoder.onnx not loaded".to_string())?;
        if mel_frames.len() != num_frames * MEL_BINS {
            return Err("mel_frames length mismatch".to_string());
        }
        let mel_tensor = Tensor::from_array(([1usize, num_frames, MEL_BINS], mel_frames.to_vec()))
            .map_err(|e| format!("speaker mel tensor: {e}"))?;
        let outputs = sess
            .run(ort::inputs![mel_tensor])
            .map_err(|e| format!("speaker_encoder run: {e}"))?;
        let (_, emb_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("speaker emb extract: {e}"))?;
        SpeakerProfile::from_embedding(name, emb_slice)
    }

    /// Run full-utterance offline conversion on a recorded 16 kHz clip.
    /// Feeds the clip through `MelFrontend` and runs all chunks seamlessly without real-time jitter.
    pub fn forward_utterance_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>, String> {
        use crate::mel::{MelFrontend, WIN_LEN};

        if samples_16k.is_empty() {
            return Ok(Vec::new());
        }
        self.reset_caches();

        let mut fe = MelFrontend::new();
        fe.push_pcm(samples_16k);
        // Trailing silence padding so final partial chunk flushes cleanly
        let pad = vec![0.0f32; WIN_LEN + 2560];
        fe.push_pcm(&pad);

        let mut out_24k = Vec::with_capacity((samples_16k.len() * 3) / 2 + VOCODER_CHUNK_SAMPLES);
        while let Some(chunk) = fe.pop_chunk() {
            let pcm = self.forward_chunk(&chunk)?;
            out_24k.extend_from_slice(&pcm);
        }

        // Trim output to exact corresponding 24 kHz duration (1.5x of 16 kHz input)
        let target_len = (samples_16k.len() as u64 * VOCODER_SR as u64 / crate::mel::FRONTEND_SR as u64) as usize;
        if out_24k.len() > target_len {
            out_24k.truncate(target_len);
        }
        Ok(out_24k)
    }

    /// Run one 160 ms streaming chunk (`MelChunk [19, 80]`) -> `3840` PCM samples @ 24 kHz.
    pub fn forward_chunk(&mut self, chunk: &MelChunk) -> Result<Vec<f32>, String> {
        // Stage 1: Content / PPG Encoder
        let mel_in = Tensor::from_array(([1usize, CHUNK_FRAMES, MEL_BINS], chunk.mel.clone()))
            .map_err(|e| format!("content mel tensor: {e}"))?;
        let (ppg_shape, ppg_data) = {
            let outputs = if self.content_sess.inputs().len() >= 2 {
                let energy_in =
                    Tensor::from_array(([1usize, CHUNK_FRAMES, 1usize], chunk.energy.clone()))
                        .map_err(|e| format!("energy tensor: {e}"))?;
                self.content_sess
                    .run(ort::inputs![mel_in, energy_in])
                    .map_err(|e| format!("content_encoder run: {e}"))?
            } else {
                self.content_sess
                    .run(ort::inputs![mel_in])
                    .map_err(|e| format!("content_encoder run: {e}"))?
            };
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("content_encoder output: {e}"))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            (dims, data.to_vec())
        };

        // Stage 2: Style-Conditioned Acoustic + F0 Model
        let ppg_in =
            Tensor::from_array((ppg_shape, ppg_data)).map_err(|e| format!("ppg tensor: {e}"))?;
        let spk_in = Tensor::from_array(([1usize, SPEAKER_DIM], self.speaker.embedding.to_vec()))
            .map_err(|e| format!("speaker tensor: {e}"))?;

        let (am_mel_shape, am_mel_data, f0_shape, f0_data) = {
            let outputs = self
                .acoustic_sess
                .run(ort::inputs![ppg_in, spk_in])
                .map_err(|e| format!("acoustic_f0 run: {e}"))?;
            let (m_shape, m_data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("acoustic mel output: {e}"))?;
            let mel_dims: Vec<usize> = m_shape.iter().map(|&d| d as usize).collect();
            let (f0_dims, f0_vec) = if outputs.len() >= 2 {
                let (fs, fd) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("acoustic f0 output: {e}"))?;
                (fs.iter().map(|&d| d as usize).collect(), fd.to_vec())
            } else {
                let t = *mel_dims.get(1).unwrap_or(&CHUNK_STRIDE_FRAMES);
                (vec![1, t, 1], vec![0.0; t])
            };
            (mel_dims, m_data.to_vec(), f0_dims, f0_vec)
        };

        // Stage 3: Streaming NSF-iSTFTNet Vocoder (24 kHz)
        let voc_mel_in = Tensor::from_array((am_mel_shape, am_mel_data))
            .map_err(|e| format!("voc mel tensor: {e}"))?;
        let audio = {
            let outputs = if self.vocoder_sess.inputs().len() >= 2 {
                let voc_f0_in = Tensor::from_array((f0_shape, f0_data))
                    .map_err(|e| format!("voc f0 tensor: {e}"))?;
                self.vocoder_sess
                    .run(ort::inputs![voc_mel_in, voc_f0_in])
                    .map_err(|e| format!("vocoder_istft run: {e}"))?
            } else {
                self.vocoder_sess
                    .run(ort::inputs![voc_mel_in])
                    .map_err(|e| format!("vocoder_istft run: {e}"))?
            };
            let (_, pcm) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("vocoder audio output: {e}"))?;
            pcm.to_vec()
        };

        Ok(audio)
    }
}

fn build_session(model_path: &Path, num_threads: usize) -> Result<Session, String> {
    let env = ort_environment()?;
    Session::builder(env)
        .map_err(|e| format!("session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("opt level: {e}"))?
        .with_intra_threads(num_threads)
        .map_err(|e| format!("intra threads: {e}"))?
        .with_execution_providers([XNNPACK::default().build(), CPU::default().build()])
        .map_err(|e| format!("execution providers: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("load '{}': {e}", model_path.display()))
}
