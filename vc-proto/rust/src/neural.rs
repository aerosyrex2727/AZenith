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

//! Neural Voice Conversion ONNX Runtime (`ort` + XNNPACK) backend supporting:
//!
//! 1) **RVC v2 ONNX (Recommended for Record -> Process -> Playback)**:
//!    Place in `vc_models/`:
//!    - `vec-768-layer-12.onnx` (or `contentvec.onnx` / `hubert.onnx`)
//!    - `voice.onnx` (or `rvc.onnx` / `net_g.onnx` / any single custom `<name>.onnx`)
//!    Uses built-in pure-Rust YIN F0 tracker (10 ms hop, 50..1100 Hz) + RVC Mel-F0 quantization +
//!    `f0_up_key` semitone shift (`+12` for male -> female).
//!
//! 2) **Track 3 3-stage Streaming ONNX**:
//!    `content_encoder.onnx` + `acoustic_f0.onnx` + `vocoder_istft.onnx` (+ optional `speaker_encoder.onnx`).

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::ep::{CPU, XNNPACK};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::mel::{CHUNK_FRAMES, CHUNK_STRIDE_FRAMES, FRONTEND_SR, HOP_LEN, MEL_BINS, MelChunk, MelFrontend, WIN_LEN};
use crate::resampler::StreamingResampler;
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

pub enum NeuralBackend {
    RvcV2(RvcV2Pipeline),
    Track3(Track3Pipeline),
}

pub struct NeuralPipeline {
    backend: NeuralBackend,
    description: String,
    f0_up_key: f32,
    speaker_id: i64,
}

impl NeuralPipeline {
    /// Auto-detects RVC v2 ONNX models first, then falls back to Track 3 3-stage ONNX models.
    pub fn load_from_dir(dir: &Path, num_threads: usize) -> Result<Self, String> {
        let threads = num_threads.clamp(1, 4);

        if let Some((hubert_path, voice_path)) = find_rvc_models(dir) {
            let voice_name = voice_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("voice.onnx")
                .to_string();
            let rvc = RvcV2Pipeline::load(&hubert_path, &voice_path, threads)?;
            return Ok(Self {
                backend: NeuralBackend::RvcV2(rvc),
                description: format!("RVCv2 ({voice_name})"),
                f0_up_key: 12.0,
                speaker_id: 0,
            });
        }

        let content = dir.join("content_encoder.onnx");
        let acoustic = dir.join("acoustic_f0.onnx");
        let vocoder = dir.join("vocoder_istft.onnx");
        if content.exists() && acoustic.exists() && vocoder.exists() {
            let spk = dir.join("speaker_encoder.onnx");
            let t3 = Track3Pipeline::load(
                &content,
                &acoustic,
                &vocoder,
                spk.exists().then_some(spk.as_path()),
                threads,
            )?;
            return Ok(Self {
                backend: NeuralBackend::Track3(t3),
                description: "Track3 (3-stage)".to_string(),
                f0_up_key: 0.0,
                speaker_id: 0,
            });
        }

        Err(format!(
            "Model tidak ditemukan di {}. Taruh vec-768-layer-12.onnx + voice.onnx (RVC v2)",
            dir.display()
        ))
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    pub fn set_f0_up_key(&mut self, semitones: f32) {
        self.f0_up_key = semitones.clamp(-24.0, 24.0);
    }

    pub fn set_speaker_id(&mut self, sid: i64) {
        self.speaker_id = sid.max(0);
    }

    pub fn set_speaker(&mut self, profile: SpeakerProfile) {
        if let NeuralBackend::Track3(t3) = &mut self.backend {
            t3.speaker = profile;
        }
    }

    pub fn reset_caches(&mut self) {
        if let NeuralBackend::Track3(t3) = &mut self.backend {
            t3.reset_caches();
        }
    }

    pub fn is_streaming_capable(&self) -> bool {
        matches!(self.backend, NeuralBackend::Track3(_))
    }

    /// Run one 160 ms streaming chunk (Track 3 only).
    pub fn forward_chunk(&mut self, chunk: &MelChunk) -> Result<Vec<f32>, String> {
        match &mut self.backend {
            NeuralBackend::Track3(t3) => t3.forward_chunk(chunk),
            NeuralBackend::RvcV2(_) => {
                Err("RVC v2 ONNX hanya untuk mode Rekam -> Proses -> Playback".to_string())
            }
        }
    }

    /// Full-utterance offline conversion on 16 kHz mono input -> `out_sr` PCM output.
    pub fn forward_utterance_16k(
        &mut self,
        samples_16k: &[f32],
        out_sr: u32,
    ) -> Result<Vec<f32>, String> {
        match &mut self.backend {
            NeuralBackend::RvcV2(rvc) => {
                rvc.convert_16k(samples_16k, self.f0_up_key, self.speaker_id, out_sr)
            }
            NeuralBackend::Track3(t3) => {
                let pcm_24k = t3.forward_utterance_16k(samples_16k)?;
                if out_sr == VOCODER_SR {
                    Ok(pcm_24k)
                } else {
                    let mut res = StreamingResampler::new(VOCODER_SR, out_sr);
                    let mut out = Vec::new();
                    res.process(&pcm_24k, &mut out);
                    Ok(out)
                }
            }
        }
    }
}

fn find_rvc_models(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let hubert_candidates = [
        "vec-768-layer-12.onnx",
        "contentvec.onnx",
        "hubert.onnx",
        "hubert_base.onnx",
    ];
    let hubert = hubert_candidates
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.exists())?;

    let voice_candidates = ["voice.onnx", "rvc.onnx", "net_g.onnx", "model.onnx"];
    if let Some(v) = voice_candidates
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.exists())
    {
        return Some((hubert, v));
    }

    // Fallback: pick any other .onnx file in dir that is not a known helper model
    let ignored = [
        "vec-768-layer-12.onnx",
        "contentvec.onnx",
        "hubert.onnx",
        "hubert_base.onnx",
        "rmvpe.onnx",
        "fcpe.onnx",
        "content_encoder.onnx",
        "acoustic_f0.onnx",
        "vocoder_istft.onnx",
        "speaker_encoder.onnx",
    ];
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".onnx") && !ignored.contains(&lower.as_str()) {
                return Some((hubert, p));
            }
        }
    }
    None
}

pub struct RvcV2Pipeline {
    hubert_sess: Session,
    voice_sess: Session,
    hubert_rank: usize,
}

impl RvcV2Pipeline {
    pub fn load(hubert_path: &Path, voice_path: &Path, threads: usize) -> Result<Self, String> {
        let hubert_sess = build_session(hubert_path, threads)?;
        let voice_sess = build_session(voice_path, threads)?;
        let hubert_rank = hubert_sess
            .inputs()
            .first()
            .and_then(|o| o.dtype().tensor_shape())
            .map(|s| s.len())
            .unwrap_or(3);
        Ok(Self {
            hubert_sess,
            voice_sess,
            hubert_rank,
        })
    }

    pub fn convert_16k(
        &mut self,
        samples_16k: &[f32],
        f0_up_key: f32,
        speaker_id: i64,
        target_out_sr: u32,
    ) -> Result<Vec<f32>, String> {
        if samples_16k.len() < 1600 {
            return Err("rekaman terlalu pendek (< 0.1 dtk)".to_string());
        }

        // 1) Extract ContentVec / HuBERT features at 50 Hz (`[1, T50, D]`)
        let (t50, feat_dim, feats_50hz) = {
            let outputs = if self.hubert_rank == 2 {
                let src = Tensor::from_array(([1usize, samples_16k.len()], samples_16k.to_vec()))
                    .map_err(|e| format!("hubert input(2D): {e}"))?;
                self.hubert_sess
                    .run(ort::inputs![src])
                    .map_err(|e| format!("hubert run: {e}"))?
            } else {
                let src =
                    Tensor::from_array(([1usize, 1usize, samples_16k.len()], samples_16k.to_vec()))
                        .map_err(|e| format!("hubert input(3D): {e}"))?;
                self.hubert_sess
                    .run(ort::inputs![src])
                    .map_err(|e| format!("hubert run: {e}"))?
            };
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("hubert output: {e}"))?;
            if shape.len() != 3 {
                return Err(format!("unexpected hubert output shape: {:?}", shape));
            }
            (shape[1] as usize, shape[2] as usize, data.to_vec())
        };

        // 2) Repeat features 2x along time axis: 50 Hz -> 100 Hz (`[1, T, D]`, D=768 for v2 / 256 for v1)
        let t_frames = t50 * 2;
        let mut phone = Vec::with_capacity(t_frames * feat_dim);
        for frame in 0..t50 {
            let row = &feats_50hz[frame * feat_dim..(frame + 1) * feat_dim];
            phone.extend_from_slice(row);
            phone.extend_from_slice(row);
        }

        // 3) Extract F0 @ 100 Hz (10 ms hop) via pure-Rust YIN + apply semitone pitch shift
        let raw_f0 = estimate_f0_yin_16k(samples_16k, t_frames);
        let pitch_mult = 2.0f32.powf(f0_up_key / 12.0);
        let mut pitchf = Vec::with_capacity(t_frames);
        let mut pitch = Vec::with_capacity(t_frames);
        for &f in &raw_f0 {
            let shifted = if f > 0.0 {
                (f * pitch_mult).clamp(50.0, 1100.0)
            } else {
                0.0
            };
            pitchf.push(shifted);
            pitch.push(quantize_f0_rvc(shifted));
        }

        // 4) Build RVC v2 generator inputs: phone, phone_lengths, pitch, pitchf, ds, rnd
        let phone_tensor = Tensor::from_array(([1usize, t_frames, feat_dim], phone))
            .map_err(|e| format!("phone tensor: {e}"))?;
        let len_tensor = Tensor::from_array(([1usize], vec![t_frames as i64]))
            .map_err(|e| format!("phone_lengths tensor: {e}"))?;
        let pitch_tensor = Tensor::from_array(([1usize, t_frames], pitch))
            .map_err(|e| format!("pitch tensor: {e}"))?;
        let pitchf_tensor = Tensor::from_array(([1usize, t_frames], pitchf))
            .map_err(|e| format!("pitchf tensor: {e}"))?;
        let ds_tensor = Tensor::from_array(([1usize], vec![speaker_id]))
            .map_err(|e| format!("ds tensor: {e}"))?;
        let rnd_data = deterministic_gaussian(192 * t_frames, 0x5A45_5853_4849_4101);
        let rnd_tensor = Tensor::from_array(([1usize, 192usize, t_frames], rnd_data))
            .map_err(|e| format!("rnd tensor: {e}"))?;

        let raw_audio = {
            let outputs = self
                .voice_sess
                .run(ort::inputs![
                    "phone" => phone_tensor,
                    "phone_lengths" => len_tensor,
                    "pitch" => pitch_tensor,
                    "pitchf" => pitchf_tensor,
                    "ds" => ds_tensor,
                    "rnd" => rnd_tensor
                ])
                .map_err(|e| format!("rvc voice run: {e}"))?;
            let (_, pcm) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("rvc audio extract: {e}"))?;
            pcm.to_vec()
        };

        // 5) Auto-detect RVC generator sample rate (32k / 40k / 48k / 24k) from length ratio
        let ratio = raw_audio.len() as f32 / samples_16k.len() as f32;
        let model_sr = if ratio > 2.75 {
            48_000
        } else if ratio > 2.25 {
            40_000
        } else if ratio > 1.75 {
            32_000
        } else {
            24_000
        };

        if model_sr == target_out_sr {
            Ok(raw_audio)
        } else {
            let mut res = StreamingResampler::new(model_sr, target_out_sr);
            let mut out = Vec::new();
            res.process(&raw_audio, &mut out);
            Ok(out)
        }
    }
}

/// RVC v2 Mel-scale F0 quantization (`0` = unvoiced, `1..=255` = voiced pitch bin).
pub fn quantize_f0_rvc(f0_hz: f32) -> i64 {
    if f0_hz <= 0.0 {
        return 0;
    }
    let f0_mel_min = 1127.0 * (1.0 + 50.0 / 700.0f32).ln();
    let f0_mel_max = 1127.0 * (1.0 + 1100.0 / 700.0f32).ln();
    let f0_mel = 1127.0 * (1.0 + f0_hz / 700.0).ln();
    let q = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
    q.round().clamp(1.0, 255.0) as i64
}

/// Fast, self-contained YIN fundamental frequency (F0) tracker at 16 kHz / 10 ms hop (`160` samples).
/// Detects speech pitch in `[50 Hz, 1100 Hz]` with parabolic lag refinement and 3-frame median filter.
pub fn estimate_f0_yin_16k(samples: &[f32], num_frames: usize) -> Vec<f32> {
    const SR: f32 = FRONTEND_SR as f32;
    const WIN: usize = 640; // 40 ms window supports down to ~50 Hz
    const HALF_WIN: usize = WIN / 2; // 320 samples (50 Hz max lag)
    const TAU_MIN: usize = 14; // ~1142 Hz
    const TAU_MAX: usize = 320; // 50 Hz
    const YIN_THRESH: f32 = 0.18;

    let mut raw = vec![0.0f32; num_frames];
    let mut diff = [0.0f32; TAU_MAX + 1];
    let mut cmnd = [0.0f32; TAU_MAX + 1];

    for (frame_idx, slot) in raw.iter_mut().enumerate() {
        let center = frame_idx * HOP_LEN + HOP_LEN / 2;
        let start = center.saturating_sub(HALF_WIN);
        if start + WIN > samples.len() {
            *slot = 0.0;
            continue;
        }
        let seg = &samples[start..start + WIN];

        // Skip silence / breath floor
        let energy: f32 = seg.iter().map(|&x| x * x).sum::<f32>() / WIN as f32;
        if energy < 1e-5 {
            *slot = 0.0;
            continue;
        }

        // YIN difference function d(tau)
        diff[0] = 0.0;
        for tau in 1..=TAU_MAX {
            let mut sum = 0.0f32;
            for i in 0..HALF_WIN {
                let d = seg[i] - seg[i + tau];
                sum += d * d;
            }
            diff[tau] = sum;
        }

        // Cumulative mean normalized difference function
        cmnd[0] = 1.0;
        let mut running = 0.0f32;
        for tau in 1..=TAU_MAX {
            running += diff[tau];
            cmnd[tau] = if running > 1e-12 {
                diff[tau] * tau as f32 / running
            } else {
                1.0
            };
        }

        // Find first local minimum below YIN_THRESH
        let mut best_tau = 0usize;
        let mut tau = TAU_MIN;
        while tau < TAU_MAX {
            if cmnd[tau] < YIN_THRESH {
                while tau + 1 < TAU_MAX && cmnd[tau + 1] < cmnd[tau] {
                    tau += 1;
                }
                best_tau = tau;
                break;
            }
            tau += 1;
        }

        if best_tau == 0 {
            *slot = 0.0;
            continue;
        }

        // Parabolic interpolation around best_tau
        let refined = if best_tau > TAU_MIN && best_tau < TAU_MAX {
            let s0 = cmnd[best_tau - 1];
            let s1 = cmnd[best_tau];
            let s2 = cmnd[best_tau + 1];
            let denom = s0 - 2.0 * s1 + s2;
            if denom.abs() > 1e-8 {
                best_tau as f32 + 0.5 * (s0 - s2) / denom
            } else {
                best_tau as f32
            }
        } else {
            best_tau as f32
        };

        let f0 = SR / refined.max(1.0);
        *slot = if (50.0..=1100.0).contains(&f0) { f0 } else { 0.0 };
    }

    // 3-frame median filter removes single-frame octave glitches
    if num_frames < 3 {
        return raw;
    }
    let mut smooth = raw.clone();
    for i in 1..(num_frames - 1) {
        let mut tri = [raw[i - 1], raw[i], raw[i + 1]];
        tri.sort_by(|a, b| a.total_cmp(b));
        smooth[i] = tri[1];
    }
    smooth
}

/// Deterministic Box-Muller standard normal noise `N(0, 1)` for RVC `rnd` tensor.
fn deterministic_gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next_u = || -> f32 {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32 / ((1u32 << 24) as f32)).clamp(1e-7, 1.0 - 1e-7)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u();
        let u2 = next_u();
        let mag = (-2.0 * u1.ln()).sqrt();
        let z0 = mag * (2.0 * PI * u2).cos();
        let z1 = mag * (2.0 * PI * u2).sin();
        out.push(z0);
        if out.len() < len {
            out.push(z1);
        }
    }
    out
}

pub struct Track3Pipeline {
    content_sess: Session,
    acoustic_sess: Session,
    vocoder_sess: Session,
    speaker_sess: Option<Session>,
    pub speaker: SpeakerProfile,
    content_state: Vec<f32>,
    acoustic_state: Vec<f32>,
    vocoder_phase: [f32; 9],
}

impl Track3Pipeline {
    pub fn load(
        content_encoder: &Path,
        acoustic_f0: &Path,
        vocoder_istft: &Path,
        speaker_encoder: Option<&Path>,
        threads: usize,
    ) -> Result<Self, String> {
        let content_sess = build_session(content_encoder, threads)?;
        let acoustic_sess = build_session(acoustic_f0, threads)?;
        let vocoder_sess = build_session(vocoder_istft, threads)?;
        let speaker_sess = match speaker_encoder {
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

    pub fn reset_caches(&mut self) {
        self.content_state.clear();
        self.acoustic_state.clear();
        self.vocoder_phase = [0.0; 9];
    }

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

    pub fn forward_utterance_16k(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>, String> {
        if samples_16k.is_empty() {
            return Ok(Vec::new());
        }
        self.reset_caches();

        let mut fe = MelFrontend::new();
        fe.push_pcm(samples_16k);
        let pad = vec![0.0f32; WIN_LEN + 2560];
        fe.push_pcm(&pad);

        let mut out_24k = Vec::with_capacity((samples_16k.len() * 3) / 2 + VOCODER_CHUNK_SAMPLES);
        while let Some(chunk) = fe.pop_chunk() {
            let pcm = self.forward_chunk(&chunk)?;
            out_24k.extend_from_slice(&pcm);
        }

        let target_len =
            (samples_16k.len() as u64 * VOCODER_SR as u64 / FRONTEND_SR as u64) as usize;
        if out_24k.len() > target_len {
            out_24k.truncate(target_len);
        }
        Ok(out_24k)
    }

    pub fn forward_chunk(&mut self, chunk: &MelChunk) -> Result<Vec<f32>, String> {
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
            (shape.iter().map(|&d| d as usize).collect::<Vec<_>>(), data.to_vec())
        };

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yin_tracks_220hz_accurately() {
        let sr = 16_000.0f32;
        let tone: Vec<f32> = (0..8000)
            .map(|i| 0.5 * (2.0 * PI * 220.0 * i as f32 / sr).sin())
            .collect();
        let f0 = estimate_f0_yin_16k(&tone, 45);
        let mid = f0[22];
        assert!(
            (mid - 220.0).abs() < 4.0,
            "expected ~220 Hz, got {mid:.2} Hz"
        );
    }

    #[test]
    fn rvc_f0_quantization_bounds() {
        assert_eq!(quantize_f0_rvc(0.0), 0);
        let q440 = quantize_f0_rvc(440.0);
        assert!((1..=255).contains(&q440));
    }
}
