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

//! AZenith streaming Voice Conversion engine (Track 3 ONNX + pure-Rust DSP fallback).

pub mod dsp;
pub mod jni_bridge;
pub mod mel;
pub mod neural;
pub mod resampler;
pub mod ringbuf;
pub mod speaker;

use std::path::Path;
use std::time::Instant;

use dsp::{DspParams, DspVoiceChanger};
use mel::{FRONTEND_SR, MelFrontend};
use neural::{NeuralPipeline, VOCODER_SR};
use resampler::StreamingResampler;
use ringbuf::PcmRingBuffer;
use speaker::SpeakerProfile;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcMode {
    Bypass = 0,
    Dsp = 1,
    NeuralOnnx = 2,
}

impl VcMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Dsp,
            2 => Self::NeuralOnnx,
            _ => Self::Bypass,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EngineStats {
    pub chunks_processed: u64,
    pub last_process_us: u64,
    pub avg_rtf: f32,
    pub neural_loaded: bool,
    pub active_mode: u32,
}

pub struct VcEngine {
    in_sr: u32,
    out_sr: u32,
    mode: VcMode,
    dsp: DspVoiceChanger,
    in_resampler: StreamingResampler,
    out_resampler: StreamingResampler,
    mel_fe: MelFrontend,
    neural: Option<NeuralPipeline>,
    out_rb: PcmRingBuffer,
    scratch_in_16k: Vec<f32>,
    scratch_out_sr: Vec<f32>,
    scratch_f32: Vec<f32>,
    stats: EngineStats,
    rtf_ema: f32,
    use_nnapi: bool,
    last_error: String,
    last_profile: String,
}

impl VcEngine {
    pub fn new(in_sr: u32, out_sr: u32) -> Self {
        let in_rate = in_sr.max(8_000);
        let out_rate = out_sr.max(8_000);
        Self {
            in_sr: in_rate,
            out_sr: out_rate,
            mode: VcMode::Dsp,
            dsp: DspVoiceChanger::new(in_rate),
            in_resampler: StreamingResampler::new(in_rate, FRONTEND_SR),
            out_resampler: StreamingResampler::new(VOCODER_SR, out_rate),
            mel_fe: MelFrontend::new(),
            neural: None,
            out_rb: PcmRingBuffer::new((out_rate as usize) * 2),
            scratch_in_16k: Vec::with_capacity(4096),
            scratch_out_sr: Vec::with_capacity(8192),
            scratch_f32: Vec::with_capacity(4096),
            stats: EngineStats {
                active_mode: VcMode::Dsp as u32,
                ..Default::default()
            },
            rtf_ema: 0.0,
            use_nnapi: false,
            last_error: String::new(),
            last_profile: String::new(),
        }
    }

    pub fn last_error(&self) -> &str {
        &self.last_error
    }

    pub fn last_profile(&self) -> &str {
        &self.last_profile
    }

    pub fn set_use_nnapi(&mut self, enabled: bool) {
        self.use_nnapi = enabled;
        if let Some(pipe) = self.neural.as_mut() {
            pipe.set_use_nnapi(enabled);
        }
    }

    pub fn set_last_error(&mut self, msg: String) {
        self.last_error = msg;
    }

    pub fn clear_last_error(&mut self) {
        self.last_error.clear();
    }

    pub fn set_mode(&mut self, mode: VcMode) {
        self.mode = mode;
        self.stats.active_mode = mode as u32;
    }

    pub fn mode(&self) -> VcMode {
        self.mode
    }

    pub fn set_dsp_params(&mut self, params: DspParams) {
        self.dsp.set_params(params);
        if let Some(pipe) = self.neural.as_mut() {
            pipe.set_f0_up_key(params.pitch_semitones);
        }
    }

    pub fn set_dsp_preset(&mut self, preset_id: u32) {
        let p = DspParams::preset(preset_id);
        self.set_dsp_params(p);
    }

    pub fn load_onnx_dir(&mut self, dir: &Path, num_threads: usize) -> Result<String, String> {
        let mut pipe = NeuralPipeline::load_from_dir(dir, num_threads, self.use_nnapi)?;
        pipe.set_f0_up_key(self.dsp.params().pitch_semitones);
        let desc = pipe.description().to_string();
        self.neural = Some(pipe);
        self.stats.neural_loaded = true;
        Ok(desc)
    }

    pub fn load_speaker_file(&mut self, path: &Path) -> Result<String, String> {
        let spk = SpeakerProfile::load_file(path)?;
        let name = spk.name.clone();
        self.dsp.set_params(DspParams {
            pitch_semitones: spk.pitch_offset_st,
            formant_shift: spk.formant_shift,
            robot_hz: 0.0,
            mix: 1.0,
        });
        if let Some(pipe) = self.neural.as_mut() {
            pipe.set_speaker(spk);
        }
        Ok(name)
    }

    pub fn reset(&mut self) {
        self.dsp.reset();
        self.in_resampler.reset();
        self.out_resampler.reset();
        self.mel_fe.reset();
        self.out_rb.clear();
        if let Some(pipe) = self.neural.as_mut() {
            pipe.reset_caches();
        }
    }

    pub fn stats(&self) -> EngineStats {
        self.stats
    }

    /// Process an entire recorded voice clip offline (`in_sr` -> `out_sr`) for
    /// Record -> Process -> Playback mode (higher quality formant-preserving DSP / full-utterance ONNX).
    pub fn process_clip_i16(&mut self, input: &[i16]) -> Result<Vec<i16>, String> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let in_f32: Vec<f32> = input.iter().map(|&s| s as f32 / 32768.0).collect();

        let effective_mode = match self.mode {
            VcMode::NeuralOnnx if self.neural.is_some() => VcMode::NeuralOnnx,
            VcMode::NeuralOnnx => VcMode::Dsp,
            other => other,
        };
        self.stats.active_mode = effective_mode as u32;

        let out_f32 = match effective_mode {
            VcMode::Bypass => {
                if self.in_sr == self.out_sr {
                    in_f32
                } else {
                    let mut res = StreamingResampler::new(self.in_sr, self.out_sr);
                    let mut out = Vec::new();
                    res.process(&in_f32, &mut out);
                    out
                }
            }
            VcMode::Dsp => {
                let processed = self.dsp.process_clip_offline(&in_f32);
                if self.in_sr == self.out_sr {
                    processed
                } else {
                    let mut res = StreamingResampler::new(self.in_sr, self.out_sr);
                    let mut out = Vec::new();
                    res.process(&processed, &mut out);
                    out
                }
            }
            VcMode::NeuralOnnx => {
                let mut res_in = StreamingResampler::new(self.in_sr, FRONTEND_SR);
                let mut in_16k = Vec::new();
                res_in.process(&in_f32, &mut in_16k);
                let pipe = self
                    .neural
                    .as_mut()
                    .ok_or_else(|| "neural pipeline not loaded".to_string())?;
                let res = pipe.forward_utterance_16k(&in_16k, self.out_sr)?;
                self.last_profile = pipe.last_profile().to_string();
                res
            }
        };

        let mut out_i16 = vec![0i16; out_f32.len()];
        f32_to_i16(&out_f32, &mut out_i16);

        let elapsed_us = t0.elapsed().as_micros() as u64;
        let audio_us = (input.len() as f64 / self.in_sr as f64) * 1_000_000.0;
        let rtf = if audio_us > 0.0 {
            (elapsed_us as f64 / audio_us) as f32
        } else {
            0.0
        };
        self.stats.chunks_processed += 1;
        self.stats.last_process_us = elapsed_us;
        self.stats.avg_rtf = rtf;
        Ok(out_i16)
    }

    /// Process one streaming buffer of `int16` mono PCM samples at `in_sr` -> `out_sr`.
    /// Output length matches `input.len()` for glitch-free AudioRecord/AudioTrack loopback.
    pub fn process_i16(&mut self, input: &[i16], output: &mut [i16]) -> Result<usize, String> {
        let n = input.len().min(output.len());
        if n == 0 {
            return Ok(0);
        }
        let t0 = Instant::now();

        self.scratch_f32.clear();
        self.scratch_f32.reserve(n);
        for &s in &input[..n] {
            self.scratch_f32.push(s as f32 / 32768.0);
        }

        let effective_mode = match self.mode {
            VcMode::NeuralOnnx
                if self
                    .neural
                    .as_ref()
                    .is_some_and(|p| p.is_streaming_capable()) =>
            {
                VcMode::NeuralOnnx
            }
            VcMode::NeuralOnnx => VcMode::Dsp, // graceful fallback when streaming ONNX not loaded
            other => other,
        };
        self.stats.active_mode = effective_mode as u32;

        match effective_mode {
            VcMode::Bypass => {
                output[..n].copy_from_slice(&input[..n]);
            }
            VcMode::Dsp => {
                self.dsp.process_in_place(&mut self.scratch_f32[..n]);
                f32_to_i16(&self.scratch_f32[..n], &mut output[..n]);
            }
            VcMode::NeuralOnnx => {
                self.in_resampler
                    .process(&self.scratch_f32[..n], &mut self.scratch_in_16k);
                self.mel_fe.push_pcm(&self.scratch_in_16k);
                while let Some(chunk) = self.mel_fe.pop_chunk() {
                    if let Some(pipe) = self.neural.as_mut() {
                        let audio_24k = pipe.forward_chunk(&chunk)?;
                        self.out_resampler
                            .process(&audio_24k, &mut self.scratch_out_sr);
                        self.out_rb.push_overwrite(&self.scratch_out_sr);
                    }
                }
                let mut out_f32 = vec![0.0f32; n];
                let popped = self.out_rb.pop_into(&mut out_f32);
                if popped < n {
                    out_f32[popped..].fill(0.0);
                }
                f32_to_i16(&out_f32, &mut output[..n]);
            }
        }

        let elapsed_us = t0.elapsed().as_micros() as u64;
        let audio_us = (n as f64 / self.in_sr as f64) * 1_000_000.0;
        let rtf = if audio_us > 0.0 {
            (elapsed_us as f64 / audio_us) as f32
        } else {
            0.0
        };
        self.rtf_ema = if self.stats.chunks_processed == 0 {
            rtf
        } else {
            self.rtf_ema * 0.85 + rtf * 0.15
        };
        self.stats.chunks_processed += 1;
        self.stats.last_process_us = elapsed_us;
        self.stats.avg_rtf = self.rtf_ema;
        Ok(n)
    }

    pub fn sample_rates(&self) -> (u32, u32) {
        (self.in_sr, self.out_sr)
    }
}

#[inline]
fn f32_to_i16(src: &[f32], dst: &mut [i16]) {
    for (&x, y) in src.iter().zip(dst.iter_mut()) {
        *y = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    }
}
