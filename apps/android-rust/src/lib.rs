use cad_pose::TrackingState;
use cad_pose_native_demo_core::DemoTracker;
use jni::EnvUnowned;
use jni::objects::{JByteArray, JClass, JFloatArray};
use jni::sys::{jfloat, jfloatArray, jlong};

const RESULT_LENGTH: usize = 25;

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_cadpose_demo_NativeTracker_nativeCreate(
    _env: EnvUnowned,
    _class: JClass,
    marker_size_m: jfloat,
) -> jlong {
    Box::into_raw(Box::new(DemoTracker::new(marker_size_m))) as jlong
}

#[unsafe(no_mangle)]
/// # Safety
///
/// `handle` must come from `nativeCreate`, must not have been destroyed, and must
/// not be used concurrently by another owner.
pub unsafe extern "system" fn Java_com_cadpose_demo_NativeTracker_nativeDestroy(
    _env: EnvUnowned,
    _class: JClass,
    handle: jlong,
) {
    if handle != 0 {
        // SAFETY: Handles come from nativeCreate and nativeDestroy invalidates them once.
        unsafe { drop(Box::from_raw(handle as *mut DemoTracker)) };
    }
}

#[unsafe(no_mangle)]
/// # Safety
///
/// A non-zero `handle` must point to the live tracker returned by
/// `nativeCreate`, and the Kotlin owner must serialize calls for that handle.
pub unsafe extern "system" fn Java_com_cadpose_demo_NativeTracker_nativeReset(
    _env: EnvUnowned,
    _class: JClass,
    handle: jlong,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: The Kotlin owner keeps the non-null handle alive through this call.
    let tracker = unsafe { &mut *(handle as *mut DemoTracker) };
    tracker.reset();
}

#[unsafe(no_mangle)]
/// # Safety
///
/// A non-zero `handle` must point to the live tracker returned by
/// `nativeCreate`, the `JNIEnv` and byte-array arguments must be valid for the
/// current JNI call, and calls for this handle must be serialized.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn Java_com_cadpose_demo_NativeTracker_nativeProcessFrame(
    mut env: EnvUnowned,
    _class: JClass,
    handle: jlong,
    y: JByteArray,
    width: i32,
    height: i32,
    timestamp_ns: jlong,
    fx: jfloat,
    fy: jfloat,
    cx: jfloat,
    cy: jfloat,
) -> jfloatArray {
    let mut result = [0.0_f32; RESULT_LENGTH];
    result[0] = -1.0;

    env.with_env(|env| -> jni::errors::Result<jfloatArray> {
        if handle != 0 && width > 0 && height > 0 {
            let gray = env.convert_byte_array(&y)?;
            // SAFETY: The Kotlin owner keeps the non-null handle alive through this call.
            let tracker = unsafe { &mut *(handle as *mut DemoTracker) };
            let frame = tracker.process_frame(
                &gray,
                width as u32,
                height as u32,
                timestamp_ns as u64,
                fx,
                fy,
                cx,
                cy,
            );
            result[0] = if frame.state == TrackingState::Tracking {
                1.0
            } else {
                -1.0
            };
            result[1] = frame.frame_width as f32;
            result[2] = frame.frame_height as f32;
            result[3] = if frame.marker_detected { 1.0 } else { 0.0 };
            result[4] = frame.point_count as f32;
            result[5] = frame.plane_count as f32;
            result[6] = frame.light;
            if let Some(cube) = frame.cube_px {
                for (index, point) in cube.into_iter().enumerate() {
                    result[7 + index * 2] = point[0];
                    result[8 + index * 2] = point[1];
                }
            }
            result[23] = frame.pose_rmse_px.unwrap_or(f32::NAN);
            result[24] = frame.marker_area_px.unwrap_or(f32::NAN);
        }

        let array = JFloatArray::new(env, result.len())?;
        array.set_region(env, 0, &result)?;
        Ok(array.into_raw())
    })
    .resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}
