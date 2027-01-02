# AZenith Voice Changer Prototype (`vc-proto`)

Standalone Rust + Android prototype combining:
- **Neural RVC v2 ONNX (`ort` + XNNPACK)** for realistic male -> female voice conversion (`Record -> Process -> Playback` at `24 kHz` output) with a built-in pure-Rust YIN F0 pitch tracker.
- **Track 3 3-stage ONNX** (`content_encoder.onnx` + `acoustic_f0.onnx` + `vocoder_istft.onnx` + `.azspk` 192-dim speaker vectors).
- **Pure-Rust DSP fallback** (offline cepstral formant-preserving pitch shift + real-time granular pitch shift for live loopback).

## Cara Memakai Model Suara Cewek RVC v2 di HP

1. Install APK `AZenith VC Proto` dan buka sekali agar folder model dibuat:
   ```
   /sdcard/Android/data/com.azenith.vcproto/files/vc_models/
   ```
2. Salin **2 file `.onnx`** ke folder tersebut:
   - `vec-768-layer-12.onnx` — ContentVec / HuBERT feature extractor (`[1, 1, N]` -> `[1, T, 768]`, tersedia publik di HuggingFace RVC resources).
   - `voice.onnx` (atau nama bebas `<karakter>.onnx`) — model RVC v2 suara cewek yang sudah diekspor ke ONNX dengan input standar:
     - `phone` (`f32 [1, T, 768]`), `phone_lengths` (`i64 [1]`), `pitch` (`i64 [1, T]`), `pitchf` (`f32 [1, T]`), `ds` (`i64 [1]`), `rnd` (`f32 [1, 192, T]`).
3. Di aplikasi, ketuk **Muat Model ONNX**:
   - Aplikasi otomatis mendeteksi `RVCv2`, berpindah ke mode **Neural ONNX**, dan mengatur `f0_up_key = +12.0` semitone (preset ideal cowok -> cewek).
4. Ketuk **Rekam Suara** → bicara 2–5 detik → ketuk **Stop & Proses Suara** → ketuk **Putar Hasil**.

## Export `.pth` RVC v2 ke `voice.onnx` (PC / Google Colab)

Di repo resmi `RVC-Project/Retrieval-based-Voice-Conversion-WebUI`, jalankan menu **Onnx Export** (tab *Export Onnx*) atau script:
```python
from infer.modules.onnx.export import export_onnx
export_onnx("path/to/female_rvc_v2.pth", "voice.onnx")
```
*(Opsional: quantize `vec-768-layer-12.onnx` dan `voice.onnx` ke FP16/INT8 dengan `onnxruntime.quantization` agar ukuran lebih kecil & inferensi CPU ARM64 lebih cepat.)*
