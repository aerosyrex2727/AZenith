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

//! Bounded PCM ring buffer with peek/shift semantics for streaming framing.

pub struct PcmRingBuffer {
    buf: Vec<f32>,
    head: usize,
    tail: usize,
    len: usize,
}

impl PcmRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(64);
        Self {
            buf: vec![0.0; cap],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn available_write(&self) -> usize {
        self.buf.len() - self.len
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
    }

    /// Push samples, dropping oldest samples if full so real-time latency stays bounded.
    pub fn push_overwrite(&mut self, samples: &[f32]) {
        let cap = self.buf.len();
        if samples.len() >= cap {
            let start = samples.len() - cap;
            self.buf.copy_from_slice(&samples[start..]);
            self.head = 0;
            self.tail = 0;
            self.len = cap;
            return;
        }
        let overflow = (self.len + samples.len()).saturating_sub(cap);
        if overflow > 0 {
            self.head = (self.head + overflow) % cap;
            self.len -= overflow;
        }
        for &s in samples {
            self.buf[self.tail] = s;
            self.tail = (self.tail + 1) % cap;
        }
        self.len += samples.len();
    }

    /// Copy `out.len()` samples starting from `head` without consuming, then advance by `shift`.
    /// Returns `false` if fewer than `out.len()` samples are buffered.
    pub fn read_and_shift(&mut self, out: &mut [f32], shift: usize) -> bool {
        if self.len < out.len() || shift > self.len {
            return false;
        }
        let cap = self.buf.len();
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = self.buf[(self.head + i) % cap];
        }
        self.head = (self.head + shift) % cap;
        self.len -= shift;
        true
    }

    /// Pop up to `out.len()` samples, returning the number actually popped.
    pub fn pop_into(&mut self, out: &mut [f32]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.buf.len();
        for dst in out.iter_mut().take(n) {
            *dst = self.buf[self.head];
            self.head = (self.head + 1) % cap;
        }
        self.len -= n;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::PcmRingBuffer;

    #[test]
    fn framing_read_and_shift() {
        let mut rb = PcmRingBuffer::new(16);
        let data: Vec<f32> = (0..10).map(|i| i as f32).collect();
        rb.push_overwrite(&data);
        let mut frame = [0.0f32; 4];
        assert!(rb.read_and_shift(&mut frame, 2));
        assert_eq!(frame, [0.0, 1.0, 2.0, 3.0]);
        assert!(rb.read_and_shift(&mut frame, 2));
        assert_eq!(frame, [2.0, 3.0, 4.0, 5.0]);
        assert_eq!(rb.len(), 6);
    }
}
