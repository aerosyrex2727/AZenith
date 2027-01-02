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

//! Low-RAM Neural Voice Conversion ONNX Runtime (`ort` + ARM64 NEON/MLAS CPU EP) backend supporting:
//!
//! 1) **RVC v2 ONNX (Recommended for Record -> Process -> Playback)**:
//!    - Sequential load -> run -> drop (`vec-768-layer-12.onnx` is freed completely before
//!      `voice.onnx` is opened, preventing Android `lmkd` OOM kills).
//!    - Windowed inference (2.0 s core + 0.25 s left/right acoustic context + smooth crossfade)
//!      keeps Transformer attention and HiFiGAN activation peaks small and fast on mobile CPU.
//!    - Built-in pure-Rust YIN F0 tracker (10 ms hop, 50..1100 Hz) + RVC Mel-F0 quantization +
//!      `f0_up_key` semitone shift (`+12` for male -> female).
//!
//! 2) **Track 3 3-stage Streaming ONNX**:
//!    `content_encoder.onnx` + `acoustic_f0.onnx` + `vocoder_istft.onnx` (+ optional `speaker_encoder.onnx`).

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use ort::environment::Environment;
use ort::ep::{CPU, NNAPI};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::mel::{
    CHUNK_FRAMES, CHUNK_STRIDE_FRAMES, FRONTEND_SR, HOP_LEN, MEL_BINS, MelChunk, MelFrontend,
    WIN_LEN,
};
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
    use_nnapi: bool,
    last_profile: String,
}

impl NeuralPipeline {
    /// Auto-detects RVC v2 ONNX models first, then falls back to Track 3 3-stage ONNX models.
    pub fn load_from_dir(dir: &Path, num_threads: usize, use_nnapi: bool) -> Result<Self, String> {
        let threads = num_threads.clamp(1, 4);

        if let Some((hubert_path, voice_path)) = find_rvc_models(dir) {
            // Ensure ORT dylib is ready early, but do NOT hold both giant ONNX sessions in RAM at once.
            let _ = ort_environment()?;
            let voice_name = voice_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("voice.onnx")
                .to_string();
            let hubert_mb = fs::metadata(&hubert_path).map(|m| m.len() / (1024 * 1024)).unwrap_or(0);
            let voice_mb = fs::metadata(&voice_path).map(|m| m.len() / (1024 * 1024)).unwrap_or(0);
            let rvc = RvcV2Pipeline::new(hubert_path, voice_path, threads, use_nnapi);
            return Ok(Self {
                backend: NeuralBackend::RvcV2(rvc),
                description: format!("RVCv2 ({voice_name}, {hubert_mb}+{voice_mb} MB, low-RAM seq)"),
                f0_up_key: 12.0,
                speaker_id: 0,
                use_nnapi,
                last_profile: String::new(),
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
                use_nnapi,
            )?;
            return Ok(Self {
                backend: NeuralBackend::Track3(t3),
                description: "Track3 (3-stage)".to_string(),
                f0_up_key: 0.0,
                speaker_id: 0,
                use_nnapi,
                last_profile: String::new(),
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

    pub fn last_profile(&self) -> &str {
        &self.last_profile
    }

    pub fn set_use_nnapi(&mut self, enabled: bool) {
        self.use_nnapi = enabled;
        if let NeuralBackend::RvcV2(rvc) = &mut self.backend {
            rvc.set_use_nnapi(enabled);
        }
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
        match &mut self.backend {
            NeuralBackend::Track3(t3) => t3.reset_caches(),
            NeuralBackend::RvcV2(rvc) => rvc.clear_cache(),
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
                let res = rvc.convert_16k(samples_16k, self.f0_up_key, self.speaker_id, out_sr);
                self.last_profile = rvc.last_profile().to_string();
                res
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
    // Prefer INT8 quantized ContentVec when present (~3x faster & ~3.5x less RAM on ARM64)
    let hubert_candidates = [
        "vec-768-layer-12-int8.onnx",
        "vec-768-layer-12.onnx",
        "contentvec-int8.onnx",
        "contentvec.onnx",
        "contentvec_base.onnx",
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

    let ignored = [
        "vec-768-layer-12-int8.onnx",
        "vec-768-layer-12.onnx",
        "contentvec-int8.onnx",
        "contentvec.onnx",
        "contentvec_base.onnx",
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

struct CachedFeatures {
    clip_hash: u64,
    clip_len: usize,
    total_frames: usize,
    feat_dim: usize,
    all_phone: Vec<f32>,
    raw_f0: Vec<f32>,
}

fn hash_samples_fnv1a(samples: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &s in samples {
        h ^= s.to_bits() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (samples.len() as u64)
}

/// Low-RAM sequential RVC v2 pipeline: opens and drops `hubert` BEFORE opening `voice`,
/// purges Android Bionic/Scudo heap pages between phases so repeated recordings stay low-RSS,
/// and caches ContentVec + F0 features for fast pitch re-processing.
pub struct RvcV2Pipeline {
    hubert_path: PathBuf,
    voice_path: PathBuf,
    threads: usize,
    use_nnapi: bool,
    cache: Option<CachedFeatures>,
    last_profile: String,
}

impl RvcV2Pipeline {
    pub fn new(hubert_path: PathBuf, voice_path: PathBuf, threads: usize, use_nnapi: bool) -> Self {
        Self {
            hubert_path,
            voice_path,
            threads,
            use_nnapi,
            cache: None,
            last_profile: String::new(),
        }
    }

    pub fn set_use_nnapi(&mut self, enabled: bool) {
        self.use_nnapi = enabled;
    }

    pub fn clear_cache(&mut self) {
        self.cache = None;
    }

    pub fn last_profile(&self) -> &str {
        &self.last_profile
    }

    fn run_hubert_pass(
        &self,
        samples_16k: &[f32],
        use_nnapi: bool,
    ) -> Result<(usize, usize, Vec<f32>, &'static str), String> {
        // 1.5 s core + 0.20 s left/right context keeps Transformer O(T^2) attention & RAM small
        const CORE_SAMPLES: usize = 24_000; // 1.5 s @ 16 kHz = 150 frames (100 Hz)
        const PAD_SAMPLES: usize = 3_200; // 0.20 s @ 16 kHz = 20 frames (100 Hz)
        const PAD_FRAMES_100: usize = PAD_SAMPLES / HOP_LEN; // 20

        let (mut hubert_sess, ep_used) =
            build_low_ram_session(&self.hubert_path, self.threads, use_nnapi)?;
        let hubert_rank = hubert_sess
            .inputs()
            .first()
            .and_then(|o| o.dtype().tensor_shape())
            .map(|s| s.len())
            .unwrap_or(3);

        let mut phone_acc: Vec<f32> = Vec::new();
        let mut detected_dim = 0usize;
        let mut pos = 0usize;

        while pos < samples_16k.len() {
            let end = (pos + CORE_SAMPLES).min(samples_16k.len());
            let core_len = end - pos;
            let expected_core_frames = (core_len + HOP_LEN / 2) / HOP_LEN;

            let win_len = PAD_SAMPLES + core_len + PAD_SAMPLES;
            let mut win_buf = vec![0.0f32; win_len];

            let left_avail = pos.min(PAD_SAMPLES);
            if left_avail > 0 {
                win_buf[PAD_SAMPLES - left_avail..PAD_SAMPLES]
                    .copy_from_slice(&samples_16k[pos - left_avail..pos]);
            }
            win_buf[PAD_SAMPLES..PAD_SAMPLES + core_len]
                .copy_from_slice(&samples_16k[pos..end]);
            let right_avail = (samples_16k.len() - end).min(PAD_SAMPLES);
            if right_avail > 0 {
                win_buf[PAD_SAMPLES + core_len..PAD_SAMPLES + core_len + right_avail]
                    .copy_from_slice(&samples_16k[end..end + right_avail]);
            }

            let (t50, dim, feats_50hz) = {
                let outputs = if hubert_rank == 2 {
                    let src = Tensor::from_array(([1usize, win_buf.len()], win_buf))
                        .map_err(|e| format!("hubert input(2D): {e}"))?;
                    hubert_sess
                        .run(ort::inputs![src])
                        .map_err(|e| format!("hubert run: {e}"))?
                } else {
                    let src = Tensor::from_array(([1usize, 1usize, win_buf.len()], win_buf))
                        .map_err(|e| format!("hubert input(3D): {e}"))?;
                    hubert_sess
                        .run(ort::inputs![src])
                        .map_err(|e| format!("hubert run: {e}"))?
                };
                let (shape, data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("hubert output: {e}"))?;
                if shape.len() != 3 {
                    return Err(format!("unexpected hubert output shape: {:?}", shape));
                }
                let t50 = if shape[0] == 1 {
                    shape[1] as usize
                } else if shape[1] == 1 {
                    shape[0] as usize
                } else {
                    shape[1] as usize
                };
                (t50, shape[2] as usize, data.to_vec())
            };

            detected_dim = dim;
            let t100 = t50 * 2;
            let f_start = PAD_FRAMES_100.min(t100);
            let f_take = expected_core_frames.min(t100.saturating_sub(f_start));
            phone_acc.reserve(f_take * dim);
            for f in f_start..(f_start + f_take) {
                let src_idx = f / 2;
                let row = &feats_50hz[src_idx * dim..(src_idx + 1) * dim];
                phone_acc.extend_from_slice(row);
            }

            pos = end;
        }

        drop(hubert_sess);
        let frames = if detected_dim > 0 {
            phone_acc.len() / detected_dim
        } else {
            0
        };
        Ok((frames, detected_dim, phone_acc, ep_used))
    }

    fn run_voice_pass(
        &self,
        total_frames: usize,
        feat_dim: usize,
        all_phone: &[f32],
        all_pitch: &[i64],
        all_pitchf: &[f32],
        speaker_id: i64,
        use_nnapi: bool,
    ) -> Result<(u32, Vec<f32>, &'static str), String> {
        // 1.0 s core + 0.12 s context + 40 ms crossfade -> max 128 frames (~50% lower HiFiGAN peak RAM)
        const GEN_CORE_FRAMES: usize = 100; // 1.0 s
        const GEN_PAD_FRAMES: usize = 12; // 0.12 s (> 3x HiFiGAN receptive field)
        const XFADE_FRAMES: usize = 4; // 40 ms smooth overlap

        let (mut voice_sess, ep_used) =
            build_low_ram_session(&self.voice_path, self.threads, use_nnapi)?;
        let mut has_pitch = false;
        let mut has_pitchf = false;
        for inp in voice_sess.inputs() {
            let name = inp.name();
            if name == "pitch" {
                has_pitch = true;
            } else if name == "pitchf" {
                has_pitchf = true;
            } else if name == "phone" {
                if let Some(shape) = inp.dtype().tensor_shape() {
                    if shape.len() == 3 && shape[2] > 0 && shape[2] as usize != feat_dim {
                        return Err(format!(
                            "dimensi fitur tidak cocok: ContentVec={} vs model={} (cek RVC v1 256 vs v2 768)",
                            feat_dim, shape[2]
                        ));
                    }
                }
            }
        }
        let use_f0 = has_pitch && has_pitchf;

        let mut stitched: Vec<f32> = Vec::new();
        let mut detected_sr: u32 = 40_000;
        let mut spf: usize = 400;
        let mut f_pos = 0usize;

        while f_pos < total_frames {
            let f_end = (f_pos + GEN_CORE_FRAMES).min(total_frames);
            let xfade_left = if f_pos > 0 { XFADE_FRAMES.min(f_pos) } else { 0 };
            let core_with_xfade_start = f_pos - xfade_left;

            let ctx_start = core_with_xfade_start.saturating_sub(GEN_PAD_FRAMES);
            let ctx_end = (f_end + GEN_PAD_FRAMES).min(total_frames);
            let ctx_len = ctx_end - ctx_start;

            let phone_slice = all_phone[ctx_start * feat_dim..ctx_end * feat_dim].to_vec();
            let rnd_data = deterministic_gaussian(
                192 * ctx_len,
                0x5A45_5853_4849_4101u64.wrapping_add(ctx_start as u64 * 9973),
            );

            let phone_tensor = Tensor::from_array(([1usize, ctx_len, feat_dim], phone_slice))
                .map_err(|e| format!("phone tensor: {e}"))?;
            let len_tensor = Tensor::from_array(([1usize], vec![ctx_len as i64]))
                .map_err(|e| format!("phone_lengths tensor: {e}"))?;
            let ds_tensor = Tensor::from_array(([1usize], vec![speaker_id]))
                .map_err(|e| format!("ds tensor: {e}"))?;
            let rnd_tensor = Tensor::from_array(([1usize, 192usize, ctx_len], rnd_data))
                .map_err(|e| format!("rnd tensor: {e}"))?;

            let chunk_audio = {
                let outputs = if use_f0 {
                    let pitch_slice = all_pitch[ctx_start..ctx_end].to_vec();
                    let pitchf_slice = all_pitchf[ctx_start..ctx_end].to_vec();
                    let pitch_tensor = Tensor::from_array(([1usize, ctx_len], pitch_slice))
                        .map_err(|e| format!("pitch tensor: {e}"))?;
                    let pitchf_tensor = Tensor::from_array(([1usize, ctx_len], pitchf_slice))
                        .map_err(|e| format!("pitchf tensor: {e}"))?;
                    voice_sess
                        .run(ort::inputs![
                            "phone" => phone_tensor,
                            "phone_lengths" => len_tensor,
                            "pitch" => pitch_tensor,
                            "pitchf" => pitchf_tensor,
                            "ds" => ds_tensor,
                            "rnd" => rnd_tensor
                        ])
                        .map_err(|e| format!("rvc voice run: {e}"))?
                } else {
                    voice_sess
                        .run(ort::inputs![
                            "phone" => phone_tensor,
                            "phone_lengths" => len_tensor,
                            "ds" => ds_tensor,
                            "rnd" => rnd_tensor
                        ])
                        .map_err(|e| format!("rvc voice run(no-f0): {e}"))?
                };
                let (_, pcm) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("rvc audio extract: {e}"))?;
                pcm.to_vec()
            };

            if f_pos == 0 {
                let est_spf = chunk_audio.len() as f32 / ctx_len as f32;
                if est_spf > 440.0 {
                    spf = 480;
                    detected_sr = 48_000;
                } else if est_spf > 360.0 {
                    spf = 400;
                    detected_sr = 40_000;
                } else if est_spf > 280.0 {
                    spf = 320;
                    detected_sr = 32_000;
                } else {
                    spf = 240;
                    detected_sr = 24_000;
                }
                stitched.reserve(total_frames * spf + spf * 4);
            }

            let trim_left = (core_with_xfade_start - ctx_start) * spf;
            let keep_frames = f_end - core_with_xfade_start;
            let keep_samples = keep_frames * spf;
            let slice_start = trim_left.min(chunk_audio.len());
            let slice_end = (slice_start + keep_samples).min(chunk_audio.len());
            let valid = &chunk_audio[slice_start..slice_end];

            let xfade_samples = (xfade_left * spf).min(stitched.len()).min(valid.len());
            if xfade_samples > 0 {
                let base = stitched.len() - xfade_samples;
                for i in 0..xfade_samples {
                    let t = i as f32 / xfade_samples as f32;
                    let w_new = 0.5 - 0.5 * (PI * t).cos();
                    stitched[base + i] = stitched[base + i] * (1.0 - w_new) + valid[i] * w_new;
                }
                stitched.extend_from_slice(&valid[xfade_samples..]);
            } else {
                stitched.extend_from_slice(valid);
            }

            purge_native_heap();
            f_pos = f_end;
        }

        drop(voice_sess);
        Ok((detected_sr, stitched, ep_used))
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

        let rss_start = current_rss_mb();
        let clip_hash = hash_samples_fnv1a(samples_16k);
        let cache_hit = self
            .cache
            .as_ref()
            .is_some_and(|c| c.clip_hash == clip_hash && c.clip_len == samples_16k.len());

        let mut hubert_ms = 0u128;
        let mut f0_ms = 0u128;
        let mut hubert_ep = "cached";

        if !cache_hit {
            // Release any prior clip cache + purge Scudo pages before loading HuBERT
            self.cache = None;
            purge_native_heap();

            let t_h = Instant::now();
            let (total_frames, feat_dim, all_phone, ep_used) =
                match self.run_hubert_pass(samples_16k, self.use_nnapi) {
                    Ok(res) => res,
                    Err(_) if self.use_nnapi => {
                        // Safe automatic fallback to CPU NEON if NNAPI HAL rejects HuBERT graph
                        purge_native_heap();
                        self.run_hubert_pass(samples_16k, false)?
                    }
                    Err(e) => {
                        purge_native_heap();
                        return Err(e);
                    }
                };
            hubert_ms = t_h.elapsed().as_millis();
            hubert_ep = ep_used;

            // Immediately return freed HuBERT pages to Linux kernel before opening Voice model!
            purge_native_heap();

            if total_frames < 4 || feat_dim == 0 {
                return Err("ekstraksi fitur ContentVec kosong".to_string());
            }

            let t_f0 = Instant::now();
            let raw_f0 = estimate_f0_yin_16k(samples_16k, total_frames);
            f0_ms = t_f0.elapsed().as_millis();

            self.cache = Some(CachedFeatures {
                clip_hash,
                clip_len: samples_16k.len(),
                total_frames,
                feat_dim,
                all_phone,
                raw_f0,
            });
        }

        let rss_mid = current_rss_mb();
        let cached = self
            .cache
            .as_ref()
            .ok_or_else(|| "internal cache missing".to_string())?;
        let total_frames = cached.total_frames;
        let feat_dim = cached.feat_dim;

        let pitch_mult = 2.0f32.powf(f0_up_key / 12.0);
        let mut all_pitchf = Vec::with_capacity(total_frames);
        let mut all_pitch = Vec::with_capacity(total_frames);
        for &f in &cached.raw_f0 {
            let shifted = if f > 0.0 {
                (f * pitch_mult).clamp(50.0, 1100.0)
            } else {
                0.0
            };
            all_pitchf.push(shifted);
            all_pitch.push(quantize_f0_rvc(shifted));
        }

        let t_v = Instant::now();
        let (model_sr, full_raw_audio, voice_ep) = match self.run_voice_pass(
            total_frames,
            feat_dim,
            &cached.all_phone,
            &all_pitch,
            &all_pitchf,
            speaker_id,
            self.use_nnapi,
        ) {
            Ok(res) => res,
            Err(_) if self.use_nnapi => {
                // Safe automatic fallback to CPU NEON if NNAPI HAL rejects HiFiGAN/ConvTranspose1d
                purge_native_heap();
                self.run_voice_pass(
                    total_frames,
                    feat_dim,
                    &cached.all_phone,
                    &all_pitch,
                    &all_pitchf,
                    speaker_id,
                    false,
                )?
            }
            Err(e) => {
                purge_native_heap();
                return Err(e);
            }
        };
        let voice_ms = t_v.elapsed().as_millis();

        // Purge freed Voice session pages right away so the NEXT recording starts with low RSS!
        purge_native_heap();
        let rss_end = current_rss_mb();

        self.last_profile = format!(
            "HuBERT[{hubert_ep}]:{:.2}s | F0:{}ms | Voice[{voice_ep}]:{:.2}s | RSS:{}->{}->{}MB",
            hubert_ms as f32 / 1000.0,
            f0_ms,
            voice_ms as f32 / 1000.0,
            rss_start,
            rss_mid,
            rss_end
        );

        if model_sr == target_out_sr {
            Ok(full_raw_audio)
        } else {
            let mut res = StreamingResampler::new(model_sr, target_out_sr);
            let mut out = Vec::new();
            res.process(&full_raw_audio, &mut out);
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

/// Fast 2x-decimated (8 kHz internal) YIN F0 tracker at 16 kHz / 10 ms hop (~4x faster than 16 kHz YIN).
pub fn estimate_f0_yin_16k(samples: &[f32], num_frames: usize) -> Vec<f32> {
    const SR_8K: f32 = (FRONTEND_SR / 2) as f32; // 8000 Hz
    const HOP_8K: usize = HOP_LEN / 2; // 80 samples = 10 ms
    const WIN: usize = 320; // 40 ms window supports down to ~50 Hz
    const HALF_WIN: usize = WIN / 2;
    const TAU_MIN: usize = 7; // ~1142 Hz
    const TAU_MAX: usize = 160; // 50 Hz
    const YIN_THRESH: f32 = 0.18;

    let mut s8 = Vec::with_capacity(samples.len() / 2);
    for pair in samples.chunks_exact(2) {
        s8.push(0.5 * (pair[0] + pair[1]));
    }

    let mut raw = vec![0.0f32; num_frames];
    let mut diff = [0.0f32; TAU_MAX + 1];
    let mut cmnd = [0.0f32; TAU_MAX + 1];

    for (frame_idx, slot) in raw.iter_mut().enumerate() {
        let center = frame_idx * HOP_8K + HOP_8K / 2;
        let start = center.saturating_sub(HALF_WIN);
        if start + WIN > s8.len() {
            *slot = 0.0;
            continue;
        }
        let seg = &s8[start..start + WIN];

        let energy: f32 = seg.iter().map(|&x| x * x).sum::<f32>() / WIN as f32;
        if energy < 1e-5 {
            *slot = 0.0;
            continue;
        }

        diff[0] = 0.0;
        for tau in 1..=TAU_MAX {
            let mut sum = 0.0f32;
            for i in 0..HALF_WIN {
                let d = seg[i] - seg[i + tau];
                sum += d * d;
            }
            diff[tau] = sum;
        }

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

        let f0 = SR_8K / refined.max(1.0);
        *slot = if (50.0..=1100.0).contains(&f0) { f0 } else { 0.0 };
    }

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

fn deterministic_gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next_u = || -> f32 {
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
        use_nnapi: bool,
    ) -> Result<Self, String> {
        let (content_sess, _) = build_low_ram_session(content_encoder, threads, use_nnapi)?;
        let (acoustic_sess, _) = build_low_ram_session(acoustic_f0, threads, use_nnapi)?;
        let (vocoder_sess, _) = build_low_ram_session(vocoder_istft, threads, use_nnapi)?;
        let speaker_sess = match speaker_encoder {
            Some(p) if p.exists() => Some(build_low_ram_session(p, threads, use_nnapi)?.0),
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
            (
                shape.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                data.to_vec(),
            )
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

/// Immediately return freed native heap pages back to the Linux kernel on Android Bionic/Scudo
/// so sequential ONNX session drops do not accumulate stale RSS across recordings.
#[cfg(target_os = "android")]
fn purge_native_heap() {
    unsafe extern "C" {
        fn mallopt(option: i32, value: i32) -> i32;
    }
    const M_PURGE: i32 = -101;
    const M_PURGE_ALL: i32 = -104;
    unsafe {
        if mallopt(M_PURGE_ALL, 0) == 0 {
            let _ = mallopt(M_PURGE, 0);
        }
    }
}

#[cfg(not(target_os = "android"))]
fn purge_native_heap() {}

fn current_rss_mb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb / 1024;
                }
            }
        }
    }
    0
}

fn build_session_with_ep(
    model_path: &Path,
    num_threads: usize,
    enable_nnapi: bool,
) -> Result<Session, String> {
    let env = ort_environment()?;
    let mut builder = Session::builder(env)
        .map_err(|e| format!("session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(|e| format!("opt level: {e}"))?
        .with_memory_pattern(false)
        .map_err(|e| format!("memory pattern: {e}"))?
        .with_parallel_execution(false)
        .map_err(|e| format!("parallel exec: {e}"))?
        .with_device_allocated_initializers()
        .map_err(|e| format!("device initializers: {e}"))?
        .with_approximate_gelu()
        .map_err(|e| format!("approx gelu: {e}"))?
        .with_flush_to_zero()
        .map_err(|e| format!("flush to zero: {e}"))?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(|e| format!("allow_spinning: {e}"))?
        .with_intra_threads(num_threads)
        .map_err(|e| format!("intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("inter threads: {e}"))?;

    builder = if enable_nnapi {
        // Offload supported ops to Android GPU/NPU in FP16; unsupported ops fall back to ORT MLAS CPU.
        builder
            .with_execution_providers([
                NNAPI::default().with_fp16(true).with_disable_cpu(true).build(),
                CPU::default().build(),
            ])
            .map_err(|e| format!("nnapi+cpu ep: {e}"))?
    } else {
        // ARM64 NEON/MLAS CPU EP (avoids ORT 1.20.0 XNNPACK dynamic Gemm M_=1 bug).
        builder
            .with_execution_providers([CPU::default().build()])
            .map_err(|e| format!("cpu ep: {e}"))?
    };

    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("load '{}': {e}", model_path.display()))
}

/// Builds a mobile-friendly ONNX Runtime session minimizing peak RAM on Android,
/// optionally accelerating via Android NNAPI (GPU/NPU FP16) with safe fallback to CPU NEON.
fn build_low_ram_session(
    model_path: &Path,
    num_threads: usize,
    use_nnapi: bool,
) -> Result<(Session, &'static str), String> {
    if use_nnapi {
        if let Ok(sess) = build_session_with_ep(model_path, num_threads, true) {
            return Ok((sess, "NNAPI"));
        }
        purge_native_heap();
    }
    let sess = build_session_with_ep(model_path, num_threads, false)?;
    Ok((sess, "CPU"))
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
