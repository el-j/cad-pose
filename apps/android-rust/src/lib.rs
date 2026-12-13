use cad_pose::TrackingState;
use cad_pose_native_demo_core::DemoTracker;
use jni::EnvUnowned;
use jni::objects::{JByteArray, JClass, JFloatArray};
use jni::sys::{jfloat, jfloatArray, jlong};

const MAX_CANDIDATE_CUBES: usize = 8;
const CANDIDATE_OFFSET: usize = 31;
const RESULT_LENGTH: usize = CANDIDATE_OFFSET + MAX_CANDIDATE_CUBES * 16;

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
/// A non-zero `handle` must point to the live tracker returned by `nativeCreate`.
pub unsafe extern "system" fn Java_com_cadpose_demo_NativeTracker_nativePushImu(
    _env: EnvUnowned,
    _class: JClass,
    handle: jlong,
    timestamp_ns: jlong,
    gx: jfloat,
    gy: jfloat,
    gz: jfloat,
    ax: jfloat,
    ay: jfloat,
    az: jfloat,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: The Kotlin owner keeps the non-null handle alive through this call.
    let tracker = unsafe { &mut *(handle as *mut DemoTracker) };
    tracker.push_imu(timestamp_ns as u64, [gx, gy, gz], [ax, ay, az]);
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
    k1: jfloat,
    k2: jfloat,
) -> jfloatArray {
    let mut result = [0.0_f32; RESULT_LENGTH];
    result[0] = -1.0;

    env.with_env(|env| -> jni::errors::Result<jfloatArray> {
        if handle != 0 && width > 0 && height > 0 {
            let gray = env.convert_byte_array(&y)?;
            // SAFETY: The Kotlin owner keeps the non-null handle alive through this call.
            let tracker = unsafe { &mut *(handle as *mut DemoTracker) };
            let frame = tracker.process_frame_distorted(
                &gray,
                width as u32,
                height as u32,
                timestamp_ns as u64,
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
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
            result[25] = frame.quad_candidate_count as f32;
            result[26] = if frame.marker_ambiguous { 1.0 } else { 0.0 };
            result[27] = frame
                .marker_age_ns
                .map(|age| age as f32 / 1_000_000_000.0)
                .unwrap_or(f32::NAN);
            result[29] = match frame.failure_reason {
                cad_pose::TrackingFailureReason::None => 0.0,
                cad_pose::TrackingFailureReason::BadState => 1.0,
                cad_pose::TrackingFailureReason::InsufficientLight => 2.0,
                cad_pose::TrackingFailureReason::InsufficientFeatures => 3.0,
                cad_pose::TrackingFailureReason::AmbiguousMarkers => 4.0,
                cad_pose::TrackingFailureReason::MarkerTimeout => 5.0,
            };
            let candidate_count = frame.candidate_cubes_px.len().min(MAX_CANDIDATE_CUBES);
            result[30] = candidate_count as f32;
            for (cube_index, cube) in frame
                .candidate_cubes_px
                .iter()
                .take(MAX_CANDIDATE_CUBES)
                .enumerate()
            {
                for (point_index, point) in cube.iter().enumerate() {
                    let offset = CANDIDATE_OFFSET + cube_index * 16 + point_index * 2;
                    result[offset] = point[0];
                    result[offset + 1] = point[1];
                }
            }
        }

        let array = JFloatArray::new(env, result.len())?;
        array.set_region(env, 0, &result)?;
        Ok(array.into_raw())
    })
    .resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}
