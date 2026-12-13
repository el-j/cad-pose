use cad_pose::{
    ArSession, ImuSample, PinholeIntrinsics, SessionConfig, TrackingFailureReason, TrackingState,
};

#[derive(Debug, Clone, PartialEq)]
pub struct DemoFrame {
    pub state: TrackingState,
    pub frame_width: u32,
    pub frame_height: u32,
    pub cube_px: Option<[[f32; 2]; 8]>,
    pub marker_detected: bool,
    pub pose_rmse_px: Option<f32>,
    pub marker_area_px: Option<f32>,
    pub light: f32,
    pub point_count: usize,
    pub plane_count: usize,
    pub quad_candidate_count: usize,
    pub marker_ambiguous: bool,
    pub marker_age_ns: Option<u64>,
    pub failure_reason: TrackingFailureReason,
    pub candidate_cubes_px: Vec<[[f32; 2]; 8]>,
}

pub struct DemoTracker {
    marker_size_m: f32,
    session: ArSession,
}

impl DemoTracker {
    #[must_use]
    pub fn new(marker_size_m: f32) -> Self {
        let mut session = ArSession::new(SessionConfig {
            enable_vio: true,
            enable_edge_icp: false,
            enable_quad_detection: true,
            quad_size_xy: [marker_size_m; 2],
            smooth_pose: true,
            enable_plane_detection: true,
            ..SessionConfig::default()
        });
        session.resume();
        Self {
            marker_size_m,
            session,
        }
    }

    pub fn reset(&mut self) {
        self.session = ArSession::new(SessionConfig {
            enable_vio: true,
            enable_edge_icp: false,
            enable_quad_detection: true,
            quad_size_xy: [self.marker_size_m; 2],
            smooth_pose: true,
            enable_plane_detection: true,
            ..SessionConfig::default()
        });
        self.session.resume();
    }

    pub fn push_imu(
        &mut self,
        timestamp_ns: u64,
        gyro_rad_s: [f32; 3],
        accel_m_s2: [f32; 3],
    ) {
        self.session.push_imu(ImuSample {
            timestamp_ns,
            gyro_rad_s,
            accel_m_s2,
        });
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn process_frame(
        &mut self,
        gray: &[u8],
        width: u32,
        height: u32,
        timestamp_ns: u64,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
    ) -> DemoFrame {
        self.process_frame_distorted(gray, width, height, timestamp_ns, fx, fy, cx, cy, 0.0, 0.0)
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn process_frame_distorted(
        &mut self,
        gray: &[u8],
        width: u32,
        height: u32,
        timestamp_ns: u64,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        k1: f32,
        k2: f32,
    ) -> DemoFrame {
        let mut intrinsics = PinholeIntrinsics::new(fx, fy, cx, cy, width, height);
        intrinsics.k1 = k1;
        intrinsics.k2 = k2;
        let frame = self.session.update(
            gray,
            width as usize,
            height as usize,
            timestamp_ns,
            &intrinsics,
        );
        let camera = frame.camera();
        let state = camera.tracking_state();
        let detected_marker = frame.selected_quad();
        let rendered_pose = detected_marker
            .map(|marker| marker.pose)
            .unwrap_or_else(|| camera.object_to_camera());
        let cube_px = if state == TrackingState::Tracking {
            project_cube(rendered_pose, &intrinsics, self.marker_size_m)
        } else {
            None
        };
        let mut candidate_quads = Vec::new();
        if let Some(selected) = detected_marker {
            candidate_quads.push(selected);
        }
        candidate_quads.extend(
            frame
                .detected_quads()
                .iter()
                .copied()
                .filter(|candidate| Some(*candidate) != detected_marker),
        );
        let candidate_cubes_px = candidate_quads
            .iter()
            .take(8)
            .filter_map(|quad| {
                project_cube(quad.pose, &intrinsics, self.marker_size_m)
            })
            .collect();

        DemoFrame {
            state,
            frame_width: width,
            frame_height: height,
            cube_px,
            marker_detected: detected_marker.is_some(),
            pose_rmse_px: detected_marker.map(|marker| marker.rmse_px),
            marker_area_px: detected_marker.map(|marker| marker.area_px),
            light: frame.light_estimate().pixel_intensity,
            point_count: frame.point_cloud().points.len(),
            plane_count: frame.detected_planes().len(),
            quad_candidate_count: frame.quad_candidate_count(),
            marker_ambiguous: frame.marker_ambiguous(),
            marker_age_ns: frame.marker_age_ns(),
            failure_reason: camera.tracking_failure_reason(),
            candidate_cubes_px,
        }
    }
}

fn project_cube(
    pose: cad_pose::Pose6D,
    intrinsics: &PinholeIntrinsics,
    marker_size_m: f32,
) -> Option<[[f32; 2]; 8]> {
    let h = marker_size_m * 0.5;
    let object_points = [
        [-h, -h, 0.0],
        [h, -h, 0.0],
        [h, h, 0.0],
        [-h, h, 0.0],
        [-h, -h, -marker_size_m],
        [h, -h, -marker_size_m],
        [h, h, -marker_size_m],
        [-h, h, -marker_size_m],
    ];
    let mut projected = [[0.0; 2]; 8];
    for (index, point) in object_points.into_iter().enumerate() {
        projected[index] = intrinsics.project(pose.transform_point(point))?;
    }
    Some(projected)
}

#[cfg(test)]
mod tests {
    use super::DemoTracker;
    use cad_pose::{TrackingFailureReason, TrackingState};

    #[test]
    fn detects_printed_marker_and_projects_cube() {
        let width = 320_u32;
        let height = 240_u32;
        let fx = 360.0_f32;
        let fy = 360.0_f32;
        let cx = 160.0_f32;
        let cy = 120.0_f32;
        let marker_size = 0.08_f32;
        let h = marker_size * 0.5;
        let z = 0.48_f32;
        let left = cx - fx * h / z;
        let right = cx + fx * h / z;
        let top = cy - fy * h / z;
        let bottom = cy + fy * h / z;
        let mut gray = vec![210_u8; width as usize * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let inside =
                    x as f32 >= left && x as f32 <= right && y as f32 >= top && y as f32 <= bottom;
                if inside {
                    gray[y * width as usize + x] = 20;
                }
            }
        }

        let mut tracker = DemoTracker::new(marker_size);
        let frame = tracker.process_frame(&gray, width, height, 1, fx, fy, cx, cy);

        assert_eq!(frame.state, TrackingState::Tracking);
        assert!(frame.marker_detected);
        assert!(frame.cube_px.is_some());
        assert!(frame.pose_rmse_px.is_some());
        assert!(frame.marker_area_px.is_some());
        assert_eq!(frame.candidate_cubes_px.len(), 1);
    }

    #[test]
    fn marker_state_survives_update_then_times_out_and_reacquires() {
        let width = 320_u32;
        let height = 240_u32;
        let camera = (360.0_f32, 360.0_f32, 160.0_f32, 120.0_f32);
        let mut tracker = DemoTracker::new(0.08);

        let mut marker = vec![210_u8; width as usize * height as usize];
        for y in 90..150 {
            for x in 130..190 {
                marker[y * width as usize + x] = 20;
            }
        }
        let first = tracker.process_frame(
            &marker,
            width,
            height,
            1,
            camera.0,
            camera.1,
            camera.2,
            camera.3,
        );
        assert!(first.marker_detected);

        let blank = vec![180_u8; width as usize * height as usize];
        let timed_out = tracker.process_frame(
            &blank,
            width,
            height,
            2_500_000_001,
            camera.0,
            camera.1,
            camera.2,
            camera.3,
        );
        assert_eq!(
            timed_out.failure_reason,
            TrackingFailureReason::MarkerTimeout
        );

        let mut returned = vec![210_u8; width as usize * height as usize];
        for y in 90..150 {
            for x in 25..85 {
                returned[y * width as usize + x] = 20;
            }
        }
        let reacquired = tracker.process_frame(
            &returned,
            width,
            height,
            2_500_000_002,
            camera.0,
            camera.1,
            camera.2,
            camera.3,
        );
        assert!(reacquired.marker_detected);
        assert_eq!(reacquired.failure_reason, TrackingFailureReason::None);
    }
}
