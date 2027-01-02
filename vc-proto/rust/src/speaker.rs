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

//! Open `.azspk` speaker profile format (`float32[192]` L2-normalized embedding + metadata).
//!
//! Binary layout (little-endian):
//! - `[0..4]`   magic: `b"AZSP"`
//! - `[4..8]`   version: `u32` (`1`)
//! - `[8..12]`  dim: `u32` (`192`)
//! - `[12..16]` pitch_offset_st: `f32`
//! - `[16..20]` formant_shift: `f32`
//! - `[20..24]` name_len: `u32` (UTF-8, max 128)
//! - `[24..24+name_len]` name bytes
//! - `[..]`     `dim * 4` bytes of `f32` speaker style vector

use std::fs;
use std::path::Path;

pub const SPEAKER_DIM: usize = 192;
const MAGIC: &[u8; 4] = b"AZSP";
const VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct SpeakerProfile {
    pub name: String,
    pub pitch_offset_st: f32,
    pub formant_shift: f32,
    pub embedding: [f32; SPEAKER_DIM],
}

impl SpeakerProfile {
    pub fn neutral() -> Self {
        Self {
            name: "Neutral".to_string(),
            pitch_offset_st: 0.0,
            formant_shift: 0.0,
            embedding: [0.0; SPEAKER_DIM],
        }
    }

    pub fn from_embedding(name: impl Into<String>, raw: &[f32]) -> Result<Self, String> {
        if raw.len() != SPEAKER_DIM {
            return Err(format!(
                "expected {SPEAKER_DIM}-dim speaker embedding, got {}",
                raw.len()
            ));
        }
        let mut emb = [0.0f32; SPEAKER_DIM];
        emb.copy_from_slice(raw);
        l2_normalize(&mut emb);
        Ok(Self {
            name: name.into(),
            pitch_offset_st: 0.0,
            formant_shift: 0.0,
            embedding: emb,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let name_bytes = self.name.as_bytes();
        let name_len = name_bytes.len().min(128);
        let mut out = Vec::with_capacity(24 + name_len + SPEAKER_DIM * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(SPEAKER_DIM as u32).to_le_bytes());
        out.extend_from_slice(&self.pitch_offset_st.to_le_bytes());
        out.extend_from_slice(&self.formant_shift.to_le_bytes());
        out.extend_from_slice(&(name_len as u32).to_le_bytes());
        out.extend_from_slice(&name_bytes[..name_len]);
        for &v in &self.embedding {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 {
            return Err("azspk file too short".to_string());
        }
        if &bytes[0..4] != MAGIC {
            return Err("invalid azspk magic".to_string());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(format!("unsupported azspk version {version}"));
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if dim != SPEAKER_DIM {
            return Err(format!("unsupported speaker dim {dim} (expected {SPEAKER_DIM})"));
        }
        let pitch_offset_st = f32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let formant_shift = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let name_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if name_len > 128 || bytes.len() < 24 + name_len + dim * 4 {
            return Err("truncated azspk payload".to_string());
        }
        let name = String::from_utf8_lossy(&bytes[24..24 + name_len]).to_string();
        let mut emb = [0.0f32; SPEAKER_DIM];
        let base = 24 + name_len;
        for (i, slot) in emb.iter_mut().enumerate() {
            let off = base + i * 4;
            *slot = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        }
        l2_normalize(&mut emb);
        Ok(Self {
            name,
            pitch_offset_st,
            formant_shift,
            embedding: emb,
        })
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let data = fs::read(path.as_ref()).map_err(|e| format!("read speaker failed: {e}"))?;
        Self::from_bytes(&data)
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        fs::write(path.as_ref(), self.to_bytes())
            .map_err(|e| format!("write speaker failed: {e}"))
    }
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for v in vec.iter_mut() {
            *v /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_azspk() {
        let raw: Vec<f32> = (0..SPEAKER_DIM).map(|i| (i as f32 + 1.0) * 0.01).collect();
        let mut spk = SpeakerProfile::from_embedding("TestVoice", &raw).unwrap();
        spk.pitch_offset_st = 4.0;
        spk.formant_shift = 0.5;
        let bytes = spk.to_bytes();
        let decoded = SpeakerProfile::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.name, "TestVoice");
        assert!((decoded.pitch_offset_st - 4.0).abs() < 1e-6);
        let norm: f32 = decoded.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
