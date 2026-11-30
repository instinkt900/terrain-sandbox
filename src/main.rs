use std::path::PathBuf;

use glam::Vec3;
use terrain_sandbox::app::App;
use terrain_sandbox::camera::Camera;
use terrain_sandbox::world::World;
use winit::event_loop::EventLoop;

/// Command line:
///   terrain-sandbox                                  open the window
///   terrain-sandbox --screenshot out.png             render one frame to a PNG, no window
///       [--camera x,y,z,yaw_deg,pitch_deg] [--size 1280x720] [--hour 10.0]
///   --world DIR                                      world folder (default: worlds/default)
fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn"),
    )
    .init();

    let args: Vec<String> = std::env::args().collect();
    let value_of = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
    };

    let world_dir = value_of("--world")
        .map(PathBuf::from)
        .unwrap_or_else(World::default_dir);
    let world = World::open_or_create(&world_dir)?;

    if let Some(path) = value_of("--screenshot") {
        let camera = match value_of("--camera") {
            Some(text) => parse_camera(text)?,
            None => Camera::default(),
        };
        let (width, height) = match value_of("--size") {
            Some(text) => parse_size(text)?,
            None => (1280, 720),
        };
        let hour = match value_of("--hour") {
            Some(text) => text.parse()?,
            None => 10.0,
        };
        return terrain_sandbox::screenshot::save(
            &world,
            &PathBuf::from(path),
            &camera,
            width,
            height,
            hour,
        );
    }

    let event_loop = EventLoop::new()?;
    let mut app = App::new(world);
    event_loop.run_app(&mut app)?;
    Ok(())
}

fn parse_camera(text: &str) -> anyhow::Result<Camera> {
    let n: Vec<f32> = text.split(',').map(str::parse).collect::<Result<_, _>>()?;
    let [x, y, z, yaw, pitch] = n[..] else {
        anyhow::bail!("--camera wants x,y,z,yaw_deg,pitch_deg");
    };
    Ok(Camera {
        position: Vec3::new(x, y, z),
        yaw: yaw.to_radians(),
        pitch: pitch.to_radians(),
        ..Default::default()
    })
}

fn parse_size(text: &str) -> anyhow::Result<(u32, u32)> {
    let (w, h) = text
        .split_once('x')
        .ok_or_else(|| anyhow::anyhow!("--size wants WIDTHxHEIGHT"))?;
    Ok((w.parse()?, h.parse()?))
}
