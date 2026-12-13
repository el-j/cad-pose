use cad_pose_native_demo_core::{DemoFrame, DemoTracker};
use minifb::{Key, KeyRepeat, Window, WindowOptions};
use nokhwa::{
    Camera,
    pixel_format::RgbFormat,
    utils::{
        CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
    },
};
use std::{error::Error, time::Instant};

const OVERLAY_COLOR: u32 = 0x00_00_ff_66;
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

#[derive(Debug)]
struct Args {
    camera: u32,
    width: u32,
    height: u32,
    fps: u32,
    marker_mm: f32,
    horizontal_fov_deg: f32,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            camera: 0,
            width: 640,
            height: 480,
            fps: 30,
            marker_mm: 80.0,
            horizontal_fov_deg: 65.0,
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args(std::env::args().skip(1))?;
    if args.marker_mm <= 0.0 || args.horizontal_fov_deg <= 0.0 {
        return Err("marker size and field of view must be positive".into());
    }

    println!(
        "cad-pose native Linux demo: print marker-80mm.svg at exactly 80 mm, \
         keep it flat in a well-lit room, then point the camera at it."
    );
    println!("Controls: R = reset tracker, Esc = quit");

    let mut camera = open_camera(&args)?;
    camera.open_stream()?;
    let resolution = camera.resolution();
    let width = resolution.width();
    let height = resolution.height();
    let mut window = Window::new(
        "cad-pose Linux demo - searching",
        width as usize,
        height as usize,
        WindowOptions {
            resize: true,
            ..WindowOptions::default()
        },
    )?;
    window.set_target_fps(args.fps as usize);

    let pixels = width as usize * height as usize;
    let mut gray = vec![0_u8; pixels];
    let mut framebuffer = vec![0_u32; pixels];
    let mut tracker = DemoTracker::new(args.marker_mm / 1000.0);
    let fx = width as f32 / (2.0 * (args.horizontal_fov_deg.to_radians() * 0.5).tan());
    let fy = fx;
    let cx = width as f32 * 0.5;
    let cy = height as f32 * 0.5;
    let started = Instant::now();
    let mut title_status = String::new();

    while window.is_open() && !window.is_key_down(Key::Escape) {
        let raw_frame = camera.frame()?;
        let image = raw_frame.decode_image::<RgbFormat>()?;
        if image.width() != width || image.height() != height {
            return Err(format!(
                "camera resolution changed from {width}x{height} to {}x{}",
                image.width(),
                image.height()
            )
            .into());
        }
        let rgb = image.into_raw();
        for (index, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
            let r = pixel[0];
            let g = pixel[1];
            let b = pixel[2];
            gray[index] = ((77_u16 * u16::from(r) + 150_u16 * u16::from(g) + 29_u16 * u16::from(b))
                >> 8) as u8;
            framebuffer[index] = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        }

        if window.is_key_pressed(Key::R, KeyRepeat::No) {
            tracker.reset();
        }
        let frame = tracker.process_frame(
            &gray,
            width,
            height,
            started.elapsed().as_nanos() as u64,
            fx,
            fy,
            cx,
            cy,
        );
        if let Some(cube) = frame.cube_px {
            draw_cube(&mut framebuffer, width as usize, height as usize, &cube);
        }

        let next_status = status_text(&frame);
        if next_status != title_status {
            window.set_title(&format!("cad-pose Linux demo - {next_status}"));
            title_status = next_status;
        }
        window.update_with_buffer(&framebuffer, width as usize, height as usize)?;
    }

    camera.stop_stream()?;
    Ok(())
}

fn open_camera(args: &Args) -> Result<Camera, Box<dyn Error>> {
    let mut errors = Vec::new();
    for format in [FrameFormat::YUYV, FrameFormat::NV12, FrameFormat::RAWRGB] {
        let request = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(
            CameraFormat::new(Resolution::new(args.width, args.height), format, args.fps),
        ));
        match Camera::new(CameraIndex::Index(args.camera), request) {
            Ok(camera) => return Ok(camera),
            Err(error) => errors.push(error.to_string()),
        }
    }
    Err(format!(
        "could not open camera {} at {}x{}: {}",
        args.camera,
        args.width,
        args.height,
        errors.join("; ")
    )
    .into())
}

fn parse_args<I>(args: I) -> Result<Args, Box<dyn Error>>
where
    I: IntoIterator<Item = String>,
{
    let mut result = Args::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--camera" => result.camera = next_value(&mut args, "--camera")?.parse()?,
            "--width" => result.width = next_value(&mut args, "--width")?.parse()?,
            "--height" => result.height = next_value(&mut args, "--height")?.parse()?,
            "--fps" => result.fps = next_value(&mut args, "--fps")?.parse()?,
            "--marker-mm" => result.marker_mm = next_value(&mut args, "--marker-mm")?.parse()?,
            "--fov" => result.horizontal_fov_deg = next_value(&mut args, "--fov")?.parse()?,
            "--help" | "-h" => {
                println!(
                    "Usage: cad-pose-linux-demo [--camera 0] [--width 640] [--height 480] \
                     [--fps 30] [--marker-mm 80] [--fov 65]\n\
                     R resets tracking; Esc quits."
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    if result.width == 0 || result.height == 0 || result.fps == 0 {
        return Err("camera width, height, and fps must be greater than zero".into());
    }
    Ok(result)
}

fn next_value<I>(args: &mut I, option: &str) -> Result<String, Box<dyn Error>>
where
    I: Iterator<Item = String>,
{
    args.next()
        .ok_or_else(|| format!("missing value after {option}").into())
}

fn status_text(frame: &DemoFrame) -> String {
    let fit = frame
        .pose_rmse_px
        .map(|rmse| format!(" | fit {rmse:.2} px"))
        .unwrap_or_default();
    let area = frame
        .marker_area_px
        .map(|value| format!(" | area {value:.0} px2"))
        .unwrap_or_default();
    format!(
        "{:?} ({:?}) | marker {}{}{} | candidates {} | ambiguous {} | age {:?} | light {:.2} | points {} | planes {}",
        frame.state,
        frame.failure_reason,
        if frame.marker_detected {
            "found"
        } else {
            "searching"
        },
        fit,
        area,
        frame.quad_candidate_count,
        frame.marker_ambiguous,
        frame.marker_age_ns,
        frame.light,
        frame.point_count,
        frame.plane_count,
    )
}

fn draw_cube(buffer: &mut [u32], width: usize, height: usize, cube: &[[f32; 2]; 8]) {
    for (start, end) in CUBE_EDGES {
        draw_line(buffer, width, height, cube[start], cube[end]);
    }
}

fn draw_line(buffer: &mut [u32], width: usize, height: usize, start: [f32; 2], end: [f32; 2]) {
    draw_line_color(buffer, width, height, start, end, OVERLAY_COLOR);
}

fn draw_line_color(
    buffer: &mut [u32],
    width: usize,
    height: usize,
    start: [f32; 2],
    end: [f32; 2],
    color: u32,
) {
    let steps = (end[0] - start[0])
        .abs()
        .max((end[1] - start[1]).abs())
        .ceil() as usize;
    if steps == 0 {
        return;
    }
    for step in 0..=steps {
        let amount = step as f32 / steps as f32;
        let x = (start[0] + (end[0] - start[0]) * amount).round() as isize;
        let y = (start[1] + (end[1] - start[1]) * amount).round() as isize;
        if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
            buffer[y as usize * width + x as usize] = color;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Args, parse_args};

    #[test]
    fn accepts_demo_options() {
        let args = parse_args(
            ["--camera", "2", "--width", "800", "--marker-mm", "100"]
                .into_iter()
                .map(String::from),
        )
        .expect("arguments should parse");
        assert_eq!(args.camera, 2);
        assert_eq!(args.width, 800);
        assert_eq!(args.marker_mm, 100.0);
    }

    #[test]
    fn defaults_to_simple_camera_setup() {
        let args: Args = Args::default();
        assert_eq!(args.camera, 0);
        assert_eq!((args.width, args.height), (640, 480));
    }
}
