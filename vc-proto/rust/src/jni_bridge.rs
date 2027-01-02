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

//! Android JNI entrypoints for `com.azenith.vcproto.NativeVcEngine`.

use std::path::Path;

use jni::JNIEnv;
use jni::objects::{JClass, JFloatArray, JShortArray, JString};
use jni::sys::{jboolean, jfloat, jint, jlong, jshortArray, jstring, JNI_FALSE, JNI_TRUE};

use crate::dsp::DspParams;
use crate::{VcEngine, VcMode, neural};

fn jstr_to_string(env: &mut JNIEnv, s: JString) -> Result<String, String> {
    env.get_string(&s)
        .map(|js| js.into())
        .map_err(|e| format!("invalid jstring: {e}"))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeInitOrt(
    mut env: JNIEnv,
    _class: JClass,
    lib_path: JString,
) -> jstring {
    let msg = match jstr_to_string(&mut env, lib_path)
        .and_then(|p| neural::init_ort_library(&p))
    {
        Ok(()) => "OK".to_string(),
        Err(e) => format!("ERR: {e}"),
    };
    env.new_string(msg)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeCreate(
    _env: JNIEnv,
    _class: JClass,
    in_sr: jint,
    out_sr: jint,
) -> jlong {
    let engine = Box::new(VcEngine::new(in_sr.max(8_000) as u32, out_sr.max(8_000) as u32));
    Box::into_raw(engine) as jlong
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeRelease(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if handle != 0 {
        unsafe {
            drop(Box::from_raw(handle as *mut VcEngine));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeReset(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    if let Some(eng) = unsafe { (handle as *mut VcEngine).as_mut() } {
        eng.reset();
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeSetMode(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    mode: jint,
) {
    if let Some(eng) = unsafe { (handle as *mut VcEngine).as_mut() } {
        eng.set_mode(VcMode::from_u32(mode.max(0) as u32));
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeSetDspPreset(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    preset_id: jint,
) {
    if let Some(eng) = unsafe { (handle as *mut VcEngine).as_mut() } {
        eng.set_dsp_preset(preset_id.max(0) as u32);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeSetDspParams(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    pitch_semitones: jfloat,
    formant_shift: jfloat,
    robot_hz: jfloat,
    mix: jfloat,
) {
    if let Some(eng) = unsafe { (handle as *mut VcEngine).as_mut() } {
        eng.set_dsp_params(DspParams {
            pitch_semitones,
            formant_shift,
            robot_hz,
            mix,
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeLoadOnnxDir(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    dir_path: JString,
    num_threads: jint,
) -> jstring {
    let msg = match (
        unsafe { (handle as *mut VcEngine).as_mut() },
        jstr_to_string(&mut env, dir_path),
    ) {
        (Some(eng), Ok(dir)) => match eng.load_onnx_dir(Path::new(&dir), num_threads.max(1) as usize) {
            Ok(desc) => format!("OK:{desc}"),
            Err(e) => format!("ERR: {e}"),
        },
        (None, _) => "ERR: null handle".to_string(),
        (_, Err(e)) => format!("ERR: {e}"),
    };
    env.new_string(msg)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeLoadSpeaker(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    spk_path: JString,
) -> jstring {
    let msg = match (
        unsafe { (handle as *mut VcEngine).as_mut() },
        jstr_to_string(&mut env, spk_path),
    ) {
        (Some(eng), Ok(path)) => match eng.load_speaker_file(Path::new(&path)) {
            Ok(name) => format!("OK:{name}"),
            Err(e) => format!("ERR: {e}"),
        },
        (None, _) => "ERR: null handle".to_string(),
        (_, Err(e)) => format!("ERR: {e}"),
    };
    env.new_string(msg)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeProcessPcm(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    input: JShortArray,
    output: JShortArray,
    length: jint,
) -> jint {
    let Some(eng) = (unsafe { (handle as *mut VcEngine).as_mut() }) else {
        return -1;
    };
    let len = length.max(0) as usize;
    if len == 0 {
        return 0;
    }
    let mut in_buf = vec![0i16; len];
    let mut out_buf = vec![0i16; len];
    if env.get_short_array_region(&input, 0, &mut in_buf).is_err() {
        return -2;
    }
    match eng.process_i16(&in_buf, &mut out_buf) {
        Ok(written) => {
            if env.set_short_array_region(&output, 0, &out_buf[..written]).is_err() {
                return -3;
            }
            written as jint
        }
        Err(_) => -4,
    }
}

/// Process a complete recorded PCM clip offline (`Record -> Process -> Playback`).
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeProcessClip(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    input: JShortArray,
) -> jshortArray {
    let Some(eng) = (unsafe { (handle as *mut VcEngine).as_mut() }) else {
        return std::ptr::null_mut();
    };
    let Ok(len) = env.get_array_length(&input) else {
        return std::ptr::null_mut();
    };
    if len <= 0 {
        return std::ptr::null_mut();
    }
    let mut in_buf = vec![0i16; len as usize];
    if env.get_short_array_region(&input, 0, &mut in_buf).is_err() {
        eng.set_last_error("JNI get_short_array_region gagal".to_string());
        return std::ptr::null_mut();
    }
    eng.clear_last_error();
    let out_buf = match eng.process_clip_i16(&in_buf) {
        Ok(buf) => buf,
        Err(e) => {
            eng.set_last_error(e);
            return std::ptr::null_mut();
        }
    };
    let Ok(arr) = env.new_short_array(out_buf.len() as jint) else {
        eng.set_last_error("JNI new_short_array gagal".to_string());
        return std::ptr::null_mut();
    };
    if env.set_short_array_region(&arr, 0, &out_buf).is_err() {
        eng.set_last_error("JNI set_short_array_region gagal".to_string());
        return std::ptr::null_mut();
    }
    arr.into_raw()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeSetUseNnapi(
    _env: JNIEnv,
    _class: JClass,
    handle: jlong,
    enabled: jboolean,
) {
    if let Some(eng) = unsafe { (handle as *mut VcEngine).as_mut() } {
        eng.set_use_nnapi(enabled != JNI_FALSE);
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeGetLastProfile(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let msg = match unsafe { (handle as *mut VcEngine).as_ref() } {
        Some(eng) => eng.last_profile(),
        None => "",
    };
    env.new_string(msg)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeGetLastError(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    let msg = match unsafe { (handle as *mut VcEngine).as_ref() } {
        Some(eng) => eng.last_error(),
        None => "null handle",
    };
    env.new_string(msg)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// Writes `[chunks_processed, last_process_us, avg_rtf, active_mode, neural_loaded]` into `out_stats`.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_azenith_vcproto_NativeVcEngine_nativeGetStats(
    env: JNIEnv,
    _class: JClass,
    handle: jlong,
    out_stats: JFloatArray,
) -> jboolean {
    let Some(eng) = (unsafe { (handle as *mut VcEngine).as_ref() }) else {
        return JNI_FALSE;
    };
    let st = eng.stats();
    let vals = [
        st.chunks_processed as f32,
        st.last_process_us as f32,
        st.avg_rtf,
        st.active_mode as f32,
        if st.neural_loaded { 1.0 } else { 0.0 },
    ];
    if env.set_float_array_region(&out_stats, 0, &vals).is_ok() {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}
