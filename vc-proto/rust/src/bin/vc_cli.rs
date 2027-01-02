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

//! Termux CLI tester & RTF benchmark for AZenith Voice Changer prototype.

use std::env;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;

use azenith_vc::dsp::DspParams;
use azenith_vc::mel::{FRONTEND_SR, MelFrontend};
use azenith_vc::speaker::{SPEAKER_DIM, SpeakerProfile};
use azenith_vc::{VcEngine, VcMode};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "bench" => cmd_bench(),
        "make-spk" => {
            let out = args.get(2).map(|s| s.as_str()).unwrap_or("sample.azspk");
            let name = args.get(3).map(|s| s.as_str()).unwrap_or("DemoVoice");
            let pitch: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5.0);
            let formant: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.6);
            let raw: Vec<f32> = (0..SPEAKER_DIM)
                .map(|i| ((i as f32 * 0.17).sin() + (i as f32 * 0.03).cos()) * 0.5)
                .collect();
            let mut spk = SpeakerProfile::from_embedding(name, &raw).expect("valid speaker");
            spk.pitch_offset_st = pitch;
            spk.formant_shift = formant;
            spk.save_file(out).expect("save azspk");
            println!("Wrote speaker profile '{name}' -> {out} ({} bytes)", spk.to_bytes().len());
        }
        "process" => {
            if args.len() < 4 {
                eprintln!("Usage: vc-cli process <in.wav> <out.wav> [preset_id=1]");
                std::process::exit(1);
            }
            let in_path = &args[2];
            let out_path = &args[3];
            let preset: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            cmd_process_wav(in_path, out_path, preset);
        }
        _ => print_usage(),
    }
}

fn print_usage() {
    println!(
        "AZenith VC Prototype CLI (Rust)\n\
         Commands:\n\
           vc-cli bench                                  Benchmark Mel frontend + DSP RTF on CPU\n\
           vc-cli make-spk <out.azspk> [name] [st] [fmt] Create a sample 192-dim .azspk profile\n\
           vc-cli process <in.wav> <out.wav> [preset_id] Process mono 16-bit WAV via DSP backend"
    );
}

fn cmd_bench() {
    let sr = 16_000u32;
    let total_sec = 5usize;
    let total_samples = sr as usize * total_sec;
    let chunk = 320usize; // 20 ms AudioRecord chunk

    let pcm_i16: Vec<i16> = (0..total_samples)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let s = 0.4 * (2.0 * PI * 180.0 * t).sin() + 0.2 * (2.0 * PI * 540.0 * t).sin();
            (s * 32767.0) as i16
        })
        .collect();
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32768.0).collect();

    // 1) Benchmark Track 3 Mel frontend (16 kHz -> 19x80 chunks)
    let mut fe = MelFrontend::new();
    let t0 = Instant::now();
    let mut mel_chunks = 0usize;
    for block in pcm_f32.chunks(chunk) {
        fe.push_pcm(block);
        while fe.pop_chunk().is_some() {
            mel_chunks += 1;
        }
    }
    let fe_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[MelFrontend 16kHz] {total_sec}s audio -> {mel_chunks} chunks (19x80) in {fe_ms:.2} ms (RTF={:.4})",
        fe_ms / (total_sec as f64 * 1000.0)
    );

    // 2) Benchmark DSP pitch+formant engine
    let mut eng = VcEngine::new(sr, sr);
    eng.set_mode(VcMode::Dsp);
    eng.set_dsp_params(DspParams::preset(1));
    let mut out = vec![0i16; chunk];
    let t1 = Instant::now();
    for block in pcm_i16.chunks(chunk) {
        eng.process_i16(block, &mut out[..block.len()]).unwrap();
    }
    let dsp_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let st = eng.stats();
    println!(
        "[DSP Pitch+Formant] {total_sec}s audio ({} chunks) in {dsp_ms:.2} ms (RTF={:.4}, avg_ema_rtf={:.4})",
        st.chunks_processed,
        dsp_ms / (total_sec as f64 * 1000.0),
        st.avg_rtf
    );
    let _ = FRONTEND_SR;
}

fn cmd_process_wav(in_path: &str, out_path: &str, preset: u32) {
    let bytes = fs::read(Path::new(in_path)).expect("read input wav");
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        eprintln!("Only uncompressed 16-bit PCM WAV is supported");
        std::process::exit(1);
    }
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    if channels != 1 || bits != 16 {
        eprintln!("Expected mono 16-bit PCM WAV (got {channels}ch {bits}-bit)");
        std::process::exit(1);
    }

    // Locate "data" chunk
    let mut pos = 12usize;
    let mut data_off = 44usize;
    let mut data_len = bytes.len() - 44;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
            as usize;
        if id == b"data" {
            data_off = pos + 8;
            data_len = sz.min(bytes.len() - data_off);
            break;
        }
        pos += 8 + sz;
    }

    let pcm_in: Vec<i16> = bytes[data_off..data_off + data_len]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();

    let mut eng = VcEngine::new(sr, sr);
    eng.set_mode(VcMode::Dsp);
    eng.set_dsp_preset(preset);

    let mut pcm_out = vec![0i16; pcm_in.len()];
    let chunk = 320;
    for (i_chunk, o_chunk) in pcm_in.chunks(chunk).zip(pcm_out.chunks_mut(chunk)) {
        eng.process_i16(i_chunk, o_chunk).unwrap();
    }

    let mut out_bytes = Vec::with_capacity(44 + pcm_out.len() * 2);
    let data_bytes = (pcm_out.len() * 2) as u32;
    out_bytes.extend_from_slice(b"RIFF");
    out_bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out_bytes.extend_from_slice(b"WAVEfmt ");
    out_bytes.extend_from_slice(&16u32.to_le_bytes());
    out_bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out_bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    out_bytes.extend_from_slice(&sr.to_le_bytes());
    out_bytes.extend_from_slice(&(sr * 2).to_le_bytes());
    out_bytes.extend_from_slice(&2u16.to_le_bytes());
    out_bytes.extend_from_slice(&16u16.to_le_bytes());
    out_bytes.extend_from_slice(b"data");
    out_bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for s in pcm_out {
        out_bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(out_path, out_bytes).expect("write output wav");
    println!(
        "Processed {} samples ({sr} Hz, preset={preset}) -> {out_path} (avg_rtf={:.4})",
        pcm_in.len(),
        eng.stats().avg_rtf
    );
}
