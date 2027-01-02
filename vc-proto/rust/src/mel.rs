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

//! Streaming 16 kHz log-Mel frontend matching Track 3 specifications:
//! - Sample rate: 16,000 Hz
//! - Window: 400 samples (25 ms), Hop: 160 samples (10 ms)
//! - DC removal + pre-emphasis (0.97) + Povey window + 512-pt radix-2 FFT
//! - 80-bin Slaney/HTK Mel filterbank + log(max(x, 1e-7))
//! - Chunk queue: 19 frames with 3-frame overlap (16 new frames = 160 ms stride)

use std::collections::VecDeque;
use std::f32::consts::PI;

use crate::ringbuf::PcmRingBuffer;

pub const FRONTEND_SR: u32 = 16_000;
pub const WIN_LEN: usize = 400; // 25 ms
pub const HOP_LEN: usize = 160; // 10 ms
pub const FFT_SIZE: usize = 512;
pub const FFT_BINS: usize = FFT_SIZE / 2 + 1; // 257
pub const MEL_BINS: usize = 80;
pub const CHUNK_FRAMES: usize = 19;
pub const OVERLAP_FRAMES: usize = 3;
pub const CHUNK_STRIDE_FRAMES: usize = CHUNK_FRAMES - OVERLAP_FRAMES; // 16 frames = 160 ms

#[derive(Clone, Debug)]
pub struct MelChunk {
    /// Row-major `[CHUNK_FRAMES, MEL_BINS]` (19 x 80 = 1520 floats).
    pub mel: Vec<f32>,
    /// Per-frame normalized loudness `(mean(mel[t]) - 12.5) * 0.2`, length `CHUNK_FRAMES`.
    pub energy: Vec<f32>,
}

pub struct MelFrontend {
    pcm_rb: PcmRingBuffer,
    window: [f32; WIN_LEN],
    mel_fb: Vec<Vec<(usize, f32)>>,
    frame_buf: [f32; WIN_LEN],
    fft_re: [f32; FFT_SIZE],
    fft_im: [f32; FFT_SIZE],
    cur_mel: Vec<f32>,
    cur_energy: Vec<f32>,
    cur_frames: usize,
    ready: VecDeque<MelChunk>,
}

impl MelFrontend {
    pub fn new() -> Self {
        let mut window = [0.0f32; WIN_LEN];
        // Povey window: hann(n)^0.85 (standard Kaldi / WeNet frontend)
        for (i, w) in window.iter_mut().enumerate() {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / (WIN_LEN - 1) as f32).cos();
            *w = hann.powf(0.85);
        }

        let mel_fb = build_mel_filterbank(FRONTEND_SR as f32, FFT_SIZE, MEL_BINS, 20.0, 7600.0);

        Self {
            pcm_rb: PcmRingBuffer::new(FRONTEND_SR as usize), // 1 sec capacity
            window,
            mel_fb,
            frame_buf: [0.0; WIN_LEN],
            fft_re: [0.0; FFT_SIZE],
            fft_im: [0.0; FFT_SIZE],
            cur_mel: vec![0.0; CHUNK_FRAMES * MEL_BINS],
            cur_energy: vec![0.0; CHUNK_FRAMES],
            cur_frames: 0,
            ready: VecDeque::with_capacity(8),
        }
    }

    pub fn reset(&mut self) {
        self.pcm_rb.clear();
        self.cur_mel.fill(0.0);
        self.cur_energy.fill(0.0);
        self.cur_frames = 0;
        self.ready.clear();
    }

    /// Push 16 kHz PCM samples in `[-1.0, 1.0]` (or int16-scaled internally for Kaldi log-Mel parity).
    pub fn push_pcm(&mut self, samples_16k: &[f32]) {
        self.pcm_rb.push_overwrite(samples_16k);
        while self.pcm_rb.read_and_shift(&mut self.frame_buf, HOP_LEN) {
            self.compute_one_frame();
        }
    }

    pub fn pop_chunk(&mut self) -> Option<MelChunk> {
        self.ready.pop_front()
    }

    #[inline]
    pub fn queued_chunks(&self) -> usize {
        self.ready.len()
    }

    fn compute_one_frame(&mut self) {
        // Scale to int16 amplitude range for Kaldi/WeNet log-Mel compatibility
        let mut mean = 0.0f32;
        for &s in &self.frame_buf {
            mean += s * 32768.0;
        }
        mean /= WIN_LEN as f32;

        self.fft_re.fill(0.0);
        self.fft_im.fill(0.0);

        let mut prev = self.frame_buf[0] * 32768.0 - mean;
        self.fft_re[0] = (prev - 0.97 * prev) * self.window[0];
        for i in 1..WIN_LEN {
            let cur = self.frame_buf[i] * 32768.0 - mean;
            self.fft_re[i] = (cur - 0.97 * prev) * self.window[i];
            prev = cur;
        }

        fft_radix2_inplace(&mut self.fft_re, &mut self.fft_im);

        let mut power = [0.0f32; FFT_BINS];
        for k in 0..FFT_BINS {
            let re = self.fft_re[k];
            let im = self.fft_im[k];
            power[k] = re * re + im * im;
        }

        let row_off = self.cur_frames * MEL_BINS;
        let mut mel_sum = 0.0f32;
        for (m, weights) in self.mel_fb.iter().enumerate() {
            let mut acc = 0.0f32;
            for &(bin, w) in weights {
                acc += power[bin] * w;
            }
            let log_mel = acc.max(1e-7).ln();
            self.cur_mel[row_off + m] = log_mel;
            mel_sum += log_mel;
        }
        self.cur_energy[self.cur_frames] = (mel_sum / MEL_BINS as f32 - 12.5) * 0.2;
        self.cur_frames += 1;

        if self.cur_frames == CHUNK_FRAMES {
            self.ready.push_back(MelChunk {
                mel: self.cur_mel.clone(),
                energy: self.cur_energy.clone(),
            });
            // Keep last OVERLAP_FRAMES (3 frames) for next chunk
            let src_start = CHUNK_STRIDE_FRAMES * MEL_BINS;
            let keep_len = OVERLAP_FRAMES * MEL_BINS;
            self.cur_mel.copy_within(src_start..src_start + keep_len, 0);
            self.cur_energy
                .copy_within(CHUNK_STRIDE_FRAMES..CHUNK_FRAMES, 0);
            self.cur_frames = OVERLAP_FRAMES;
        }
    }
}

impl Default for MelFrontend {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_mel_filterbank(
    sr: f32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Vec<Vec<(usize, f32)>> {
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let mut hz_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        let m = mel_min + (mel_max - mel_min) * (i as f32 / (n_mels + 1) as f32);
        hz_pts.push(mel_to_hz(m));
    }
    let bin_hz = sr / n_fft as f32;
    let mut fb = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = hz_pts[m];
        let f_center = hz_pts[m + 1];
        let f_right = hz_pts[m + 2];
        let mut weights = Vec::new();
        for k in 0..=(n_fft / 2) {
            let f = k as f32 * bin_hz;
            let w = if f > f_left && f <= f_center {
                (f - f_left) / (f_center - f_left).max(1e-6)
            } else if f > f_center && f < f_right {
                (f_right - f) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            if w > 0.0 {
                weights.push((k, w));
            }
        }
        fb.push(weights);
    }
    fb
}

/// Iterative Cooley-Tukey radix-2 FFT (N must be power of 2).
fn fft_radix2_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / len as f32;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for i in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_19x80_chunk_with_3_frame_overlap() {
        let mut fe = MelFrontend::new();
        // 19 frames need WIN_LEN + 18*HOP_LEN = 400 + 2880 = 3280 samples
        let tone: Vec<f32> = (0..6400)
            .map(|i| 0.3 * (2.0 * PI * 440.0 * i as f32 / FRONTEND_SR as f32).sin())
            .collect();
        fe.push_pcm(&tone);
        let c1 = fe.pop_chunk().expect("first chunk");
        assert_eq!(c1.mel.len(), CHUNK_FRAMES * MEL_BINS);
        assert_eq!(c1.energy.len(), CHUNK_FRAMES);
        assert!(fe.pop_chunk().is_some(), "second chunk after 16 more frames");
    }
}
