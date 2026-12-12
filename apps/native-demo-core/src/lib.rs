use cad_pose::{ArSession, PinholeIntrinsics, SessionConfig, TrackingState};

#[derive(Debug, Clone, Copy, PartialEq)]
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
        let intrinsics = PinholeIntrinsics::new(fx, fy, cx, cy, width, height);
        let frame = self.session.update(
            gray,
            width as usize,
            height as usize,
            timestamp_ns,
            &intrinsics,
        );
        let camera = frame.camera();
        let state = camera.tracking_state();
        let detected_marker = frame.detected_quads().first().copied();
        let rendered_pose = detected_marker
            .map(|marker| marker.pose)
            .unwrap_or_else(|| camera.object_to_camera());
        let cube_px = if state == TrackingState::Tracking {
            project_cube(rendered_pose, &intrinsics, self.marker_size_m)
        } else {
            None
        };

        let demo_frame = DemoFrame {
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
        };
        if let Some(marker) = detected_marker {
            self.session.lock_pose(marker.pose);
        }
        demo_frame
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
    use cad_pose::TrackingState;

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
    }
}
