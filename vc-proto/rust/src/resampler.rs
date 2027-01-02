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

//! Low-overhead streaming Catmull-Rom cubic resampler for 48kHz <-> 16kHz / 24kHz <-> 48kHz.

pub struct StreamingResampler {
    in_rate: u32,
    out_rate: u32,
    step: f64,
    phase: f64,
    /// Last 3 history samples from previous chunk for continuous cubic interpolation.
    hist: [f32; 3],
    has_hist: bool,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let in_r = in_rate.max(8_000);
        let out_r = out_rate.max(8_000);
        Self {
            in_rate: in_r,
            out_rate: out_r,
            step: in_r as f64 / out_r as f64,
            phase: 0.0,
            hist: [0.0; 3],
            has_hist: false,
        }
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.in_rate == self.out_rate
    }

    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.hist = [0.0; 3];
        self.has_hist = false;
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        if input.is_empty() {
            return;
        }
        if self.is_identity() {
            out.extend_from_slice(input);
            return;
        }

        // Build contiguous slice: [hist[0], hist[1], hist[2], input...]
        // Virtual sample index 0 corresponds to input[0] -> buf[3].
        let mut buf = Vec::with_capacity(input.len() + 4);
        if self.has_hist {
            buf.extend_from_slice(&self.hist);
        } else {
            let first = input[0];
            buf.extend_from_slice(&[first, first, first]);
        }
        buf.extend_from_slice(input);
        buf.push(*input.last().unwrap_or(&0.0));

        let n = input.len() as f64;
        let est = ((n / self.step).ceil() as usize) + 2;
        out.reserve(est);

        while self.phase < n {
            let idx = self.phase.floor() as isize;
            let t = (self.phase - idx as f64) as f32;
            let base = (idx + 3) as usize;
            let xm1 = buf[base - 1];
            let x0 = buf[base];
            let x1 = buf[base + 1];
            let x2 = buf[base + 2];
            out.push(catmull_rom(xm1, x0, x1, x2, t));
            self.phase += self.step;
        }
        self.phase -= n;

        // Save tail history for next chunk
        let total = input.len();
        if total >= 3 {
            self.hist.copy_from_slice(&input[total - 3..]);
        } else {
            let mut merged = [0.0f32; 6];
            merged[..3].copy_from_slice(&self.hist);
            merged[3..3 + total].copy_from_slice(input);
            self.hist.copy_from_slice(&merged[total..total + 3]);
        }
        self.has_hist = true;
    }
}

#[inline]
fn catmull_rom(xm1: f32, x0: f32, x1: f32, x2: f32, t: f32) -> f32 {
    let a = -0.5 * xm1 + 1.5 * x0 - 1.5 * x1 + 0.5 * x2;
    let b = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    let c = -0.5 * xm1 + 0.5 * x1;
    let d = x0;
    ((a * t + b) * t + c) * t + d
}

#[cfg(test)]
mod tests {
    use super::StreamingResampler;

    #[test]
    fn ratio_48k_to_16k() {
        let mut r = StreamingResampler::new(48_000, 16_000);
        let input: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin()).collect();
        let mut out = Vec::new();
        r.process(&input, &mut out);
        assert_eq!(out.len(), 160);
    }
}
