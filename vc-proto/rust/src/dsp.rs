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

//! Pure-Rust DSP voice changer:
//! 1) Real-time granular OLA pitch shift + formant EQ (`process_in_place`) for live loopback.
//! 2) Offline STFT phase-vocoder with cepstral spectral-envelope formant separation
//!    (`process_clip_offline`) for significantly more natural Record -> Process -> Playback speech.

use std::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct DspParams {
    /// Pitch shift in semitones (`-12.0` .. `+12.0`).
    pub pitch_semitones: f32,
    /// Formant / vocal-tract shift (`-1.0` deeper/larger tract .. `+1.0` brighter/shorter female tract).
    pub formant_shift: f32,
    /// Optional ring-modulation frequency in Hz (`0.0` = disabled; e.g. `62.0` for robot).
    pub robot_hz: f32,
    /// Wet/dry mix (`0.0`..`1.0`).
    pub mix: f32,
}

impl Default for DspParams {
    fn default() -> Self {
        Self {
            pitch_semitones: 0.0,
            formant_shift: 0.0,
            robot_hz: 0.0,
            mix: 1.0,
        }
    }
}

impl DspParams {
    pub fn preset(id: u32) -> Self {
        match id {
            // 0: Natural / neutral
            0 => Self::default(),
            // 1: Female / Natural Lighter (independent pitch + ~18% shorter vocal tract formant)
            1 => Self {
                pitch_semitones: 5.5,
                formant_shift: 0.55,
                robot_hz: 0.0,
                mix: 1.0,
            },
            // 2: Anime / High
            2 => Self {
                pitch_semitones: 8.0,
                formant_shift: 0.80,
                robot_hz: 0.0,
                mix: 1.0,
            },
            // 3: Deep Male / Bass
            3 => Self {
                pitch_semitones: -5.5,
                formant_shift: -0.65,
                robot_hz: 0.0,
                mix: 1.0,
            },
            // 4: Robot / Mecha
            4 => Self {
                pitch_semitones: -2.0,
                formant_shift: -0.25,
                robot_hz: 62.0,
                mix: 0.9,
            },
            _ => Self::default(),
        }
    }
}

/// Dual-tap delay-line granular pitch shifter + resonant formant tilt filter (real-time)
/// plus offline cepstral-envelope formant-preserving STFT processor.
pub struct DspVoiceChanger {
    sample_rate: f32,
    params: DspParams,
    delay_buf: Vec<f32>,
    write_pos: usize,
    phasor: f32,
    window_samples: f32,
    robot_phase: f32,
    biquad_low: Biquad,
    biquad_high: Biquad,
}

impl DspVoiceChanger {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000) as f32;
        let win = (sr * 0.032).round().max(256.0);
        let buf_len = ((win as usize) * 2).next_power_of_two();
        let mut s = Self {
            sample_rate: sr,
            params: DspParams::default(),
            delay_buf: vec![0.0; buf_len],
            write_pos: 0,
            phasor: 0.0,
            window_samples: win,
            robot_phase: 0.0,
            biquad_low: Biquad::identity(),
            biquad_high: Biquad::identity(),
        };
        s.update_filters();
        s
    }

    pub fn set_params(&mut self, params: DspParams) {
        self.params = DspParams {
            pitch_semitones: params.pitch_semitones.clamp(-12.0, 12.0),
            formant_shift: params.formant_shift.clamp(-1.0, 1.0),
            robot_hz: params.robot_hz.clamp(0.0, 300.0),
            mix: params.mix.clamp(0.0, 1.0),
        };
        self.update_filters();
    }

    pub fn params(&self) -> DspParams {
        self.params
    }

    pub fn reset(&mut self) {
        self.delay_buf.fill(0.0);
        self.write_pos = 0;
        self.phasor = 0.0;
        self.robot_phase = 0.0;
        self.biquad_low.reset();
        self.biquad_high.reset();
    }

    fn update_filters(&mut self) {
        let tilt = self.params.formant_shift;
        self.biquad_low = Biquad::low_shelf(self.sample_rate, 320.0, -tilt * 7.5);
        self.biquad_high = Biquad::peaking(self.sample_rate, 2600.0, 1.1, tilt * 8.0);
    }

    /// Real-time streaming path (< 16 ms delay) for live headset loopback.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let ratio = 2.0f32.powf(self.params.pitch_semitones / 12.0);
        let rate = (1.0 - ratio) / self.window_samples;
        let mask = self.delay_buf.len() - 1;
        let robot_inc = if self.params.robot_hz > 1.0 {
            2.0 * PI * self.params.robot_hz / self.sample_rate
        } else {
            0.0
        };
        let wet_mix = self.params.mix;
        let dry_mix = 1.0 - wet_mix;

        for s in samples.iter_mut() {
            let dry = *s;
            self.delay_buf[self.write_pos] = dry;

            let p1 = self.phasor;
            let p2 = (p1 + 0.5).fract();
            let d1 = p1 * self.window_samples;
            let d2 = p2 * self.window_samples;
            let w1 = 0.5 - 0.5 * (2.0 * PI * p1).cos();
            let w2 = 0.5 - 0.5 * (2.0 * PI * p2).cos();

            let mut wet = if self.params.pitch_semitones.abs() < 0.05 {
                dry
            } else {
                let y1 = read_frac(&self.delay_buf, self.write_pos, d1, mask);
                let y2 = read_frac(&self.delay_buf, self.write_pos, d2, mask);
                y1 * w1 + y2 * w2
            };

            wet = self.biquad_low.tick(wet);
            wet = self.biquad_high.tick(wet);

            if robot_inc > 0.0 {
                wet *= 0.55 + 0.45 * self.robot_phase.sin();
                self.robot_phase += robot_inc;
                if self.robot_phase >= 2.0 * PI {
                    self.robot_phase -= 2.0 * PI;
                }
            }

            let out = (dry * dry_mix + wet * wet_mix).tanh();
            *s = out;

            self.write_pos = (self.write_pos + 1) & mask;
            self.phasor = (self.phasor + rate).rem_euclid(1.0);
        }
    }

    /// Offline full-clip processor using STFT phase vocoder + cepstral spectral-envelope
    /// separation so pitch (`pitch_semitones`) and vocal-tract formants (`formant_shift`)
    /// are warped independently without chipmunk artifacts.
    pub fn process_clip_offline(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        let pitch_ratio = 2.0f32.powf(self.params.pitch_semitones / 12.0);
        // Map formant_shift [-1.0..1.0] to vocal tract scale [0.76..1.32]
        let formant_ratio = 2.0f32.powf(self.params.formant_shift * 0.40);
        let no_pitch = (self.params.pitch_semitones).abs() < 0.05;
        let no_formant = (self.params.formant_shift).abs() < 0.02;

        const N_FFT: usize = 1024;
        const HOP: usize = 256; // 75% overlap for smooth Hann OLA
        const HALF: usize = N_FFT / 2 + 1;
        // Cepstral lifter cutoff (~1.9 ms @ 16 kHz) separates formant envelope from pitch harmonics
        let lifter_bins = ((self.sample_rate * 0.0019).round() as usize).clamp(16, 48);

        let mut wet = if no_pitch && no_formant {
            input.to_vec()
        } else {
            let mut win = [0.0f32; N_FFT];
            for (i, w) in win.iter_mut().enumerate() {
                *w = 0.5 - 0.5 * (2.0 * PI * i as f32 / N_FFT as f32).cos();
            }

            // Pad start & end by N_FFT/2 so boundary frames reconstruct cleanly
            let pad = N_FFT / 2;
            let padded_len = input.len() + N_FFT;
            let mut padded = vec![0.0f32; padded_len];
            padded[pad..pad + input.len()].copy_from_slice(input);

            let mut out_acc = vec![0.0f32; padded_len + N_FFT];
            let mut win_acc = vec![0.0f32; padded_len + N_FFT];

            let mut last_phase = vec![0.0f32; HALF];
            let mut sum_phase = vec![0.0f32; HALF];
            let mut re = [0.0f32; N_FFT];
            let mut im = [0.0f32; N_FFT];
            let mut mag = [0.0f32; HALF];
            let mut true_freq = [0.0f32; HALF];
            let mut env = [0.0f32; HALF];
            let mut syn_mag = [0.0f32; HALF];
            let mut syn_freq = [0.0f32; HALF];
            let mut cep_re = [0.0f32; N_FFT];
            let mut cep_im = [0.0f32; N_FFT];

            let expected_dphi = 2.0 * PI * HOP as f32 / N_FFT as f32;
            let bin_hz_factor = N_FFT as f32 / (2.0 * PI * HOP as f32);

            let mut pos = 0usize;
            while pos + N_FFT <= padded_len {
                for i in 0..N_FFT {
                    re[i] = padded[pos + i] * win[i];
                    im[i] = 0.0;
                }
                fft_inplace(&mut re, &mut im, false);

                // 1) Magnitude, instantaneous frequency, and dynamic-floor log-spectrum
                let mut peak_mag = 1e-6f32;
                for k in 0..HALF {
                    let r = re[k];
                    let j = im[k];
                    let m = (r * r + j * j).sqrt();
                    if m > peak_mag {
                        peak_mag = m;
                    }
                    let ph = j.atan2(r);
                    mag[k] = m;

                    let mut dp = ph - last_phase[k] - k as f32 * expected_dphi;
                    last_phase[k] = ph;
                    dp -= (dp / (2.0 * PI)).round() * (2.0 * PI);
                    true_freq[k] = k as f32 + dp * bin_hz_factor;
                }

                let floor_mag = (peak_mag * 1e-3).max(1e-6);
                for k in 0..HALF {
                    let lm = mag[k].max(floor_mag).ln();
                    cep_re[k] = lm;
                    cep_im[k] = 0.0;
                    if k > 0 && k < N_FFT / 2 {
                        cep_re[N_FFT - k] = lm;
                        cep_im[N_FFT - k] = 0.0;
                    }
                }

                // 2) Cepstral spectral envelope via low-quefrency liftering
                fft_inplace(&mut cep_re, &mut cep_im, true);
                for n in 0..N_FFT {
                    let dist = n.min(N_FFT - n);
                    let w = if dist < lifter_bins {
                        1.0
                    } else if dist == lifter_bins {
                        0.5
                    } else {
                        0.0
                    };
                    cep_re[n] *= w;
                    cep_im[n] = 0.0;
                }
                fft_inplace(&mut cep_re, &mut cep_im, false);
                for k in 0..HALF {
                    env[k] = cep_re[k].clamp(-16.0, 16.0).exp();
                }

                // 3) Shift spectrum by pitch_ratio (phase-coherent bin reassignment)
                syn_mag.fill(0.0);
                syn_freq.fill(0.0);
                for k in 0..HALF {
                    let dst = (k as f32 * pitch_ratio).round() as usize;
                    if dst < HALF {
                        let m_k = mag[k];
                        if m_k > syn_mag[dst] {
                            syn_freq[dst] = true_freq[k] * pitch_ratio;
                        }
                        syn_mag[dst] += m_k;
                    }
                }

                // 4) Independent formant envelope correction: E(k/formant_ratio) / E(k/pitch_ratio)
                re.fill(0.0);
                im.fill(0.0);
                for k in 0..HALF {
                    let env_target = sample_linear(&env, (k as f32) / formant_ratio);
                    let env_shifted = sample_linear(&env, (k as f32) / pitch_ratio);
                    let formant_gain = (env_target / env_shifted.max(1e-6)).clamp(0.15, 6.0);
                    let m_out = syn_mag[k] * formant_gain;

                    let f_inst = if syn_freq[k] > 0.0 {
                        syn_freq[k]
                    } else {
                        k as f32
                    };
                    let dphi = f_inst * expected_dphi;
                    sum_phase[k] = (sum_phase[k] + dphi).rem_euclid(2.0 * PI);

                    let r = m_out * sum_phase[k].cos();
                    let j = m_out * sum_phase[k].sin();
                    re[k] = r;
                    im[k] = j;
                    if k > 0 && k < N_FFT / 2 {
                        re[N_FFT - k] = r;
                        im[N_FFT - k] = -j;
                    }
                }

                // 5) Inverse FFT + Hann OLA
                fft_inplace(&mut re, &mut im, true);
                for i in 0..N_FFT {
                    let w = win[i];
                    out_acc[pos + i] += re[i] * w;
                    win_acc[pos + i] += w * w;
                }

                pos += HOP;
            }

            let mut res = Vec::with_capacity(input.len());
            for i in 0..input.len() {
                let norm = win_acc[pad + i].max(1e-4);
                res.push(out_acc[pad + i] / norm);
            }
            res
        };

        // Optional robot ring modulation + gentle vocal presence polish + wet/dry mix
        let robot_inc = if self.params.robot_hz > 1.0 {
            2.0 * PI * self.params.robot_hz / self.sample_rate
        } else {
            0.0
        };
        let mut rphase = 0.0f32;
        let wet_mix = self.params.mix;
        let dry_mix = 1.0 - wet_mix;

        // RMS match wet loudness gently to input so output volume feels consistent
        let in_rms = rms(input);
        let wet_rms = rms(&wet);
        let gain = if in_rms > 1e-4 && wet_rms > 1e-4 {
            (in_rms / wet_rms).clamp(0.5, 2.2)
        } else {
            1.0
        };

        for (i, w) in wet.iter_mut().enumerate() {
            let mut val = *w * gain;
            if robot_inc > 0.0 {
                val *= 0.55 + 0.45 * rphase.sin();
                rphase += robot_inc;
                if rphase >= 2.0 * PI {
                    rphase -= 2.0 * PI;
                }
            }
            let mixed = input[i] * dry_mix + val * wet_mix;
            *w = (mixed * 0.95).tanh();
        }

        wet
    }
}

#[inline]
fn sample_linear(arr: &[f32], idx: f32) -> f32 {
    if idx <= 0.0 {
        return arr[0];
    }
    let last = arr.len() - 1;
    if idx >= last as f32 {
        return arr[last] * 0.5;
    }
    let i0 = idx.floor() as usize;
    let frac = idx - i0 as f32;
    arr[i0] + (arr[i0 + 1] - arr[i0]) * frac
}

#[inline]
fn rms(buf: &[f32]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = buf.iter().map(|&x| x * x).sum();
    (sum_sq / buf.len() as f32).sqrt()
}

fn fft_inplace(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());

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

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / len as f32;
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

    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

#[inline]
fn read_frac(buf: &[f32], write_pos: usize, delay: f32, mask: usize) -> f32 {
    let d_floor = delay.floor() as usize;
    let frac = delay - d_floor as f32;
    let idx0 = write_pos.wrapping_sub(d_floor) & mask;
    let idx1 = idx0.wrapping_sub(1) & mask;
    buf[idx0] + (buf[idx1] - buf[idx0]) * frac
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn low_shelf(sr: f32, freq: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::identity();
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.70710677;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(sr: f32, freq: f32, q: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::identity();
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_preserves_length_and_finite() {
        let mut dsp = DspVoiceChanger::new(16_000);
        dsp.set_params(DspParams::preset(1));
        let mut buf: Vec<f32> = (0..1600)
            .map(|i| 0.4 * (2.0 * PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        dsp.process_in_place(&mut buf);
        assert!(buf.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    #[test]
    fn offline_formant_dsp_preserves_length_and_energy() {
        let mut dsp = DspVoiceChanger::new(16_000);
        dsp.set_params(DspParams::preset(1));
        let clip: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.35 * (2.0 * PI * 140.0 * t).sin() + 0.15 * (2.0 * PI * 420.0 * t).sin()
            })
            .collect();
        let out = dsp.process_clip_offline(&clip);
        assert_eq!(out.len(), clip.len());
        assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(rms(&out) > 0.05);
    }
}
