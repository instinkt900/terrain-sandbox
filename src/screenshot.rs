//! Render one frame with no window and save it as a PNG.

use std::path::Path;

use anyhow::Context;

use crate::camera::Camera;
use crate::gpu::Gpu;
use crate::objects::library::{ModelLibrary, models_dir};
use crate::renderer::Renderer;
use crate::world::World;
use crate::world::streaming::wanted_tiles;
use crate::world::tiles::TileMap;
use crate::zones::ZoneSet;

/// sRGB, like the window surface, so the PNG looks the same as the screen.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub fn render_to_pixels(
    gpu: &Gpu,
    renderer: &mut Renderer,
    camera: &Camera,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let target = gpu.create_target(width, height, FORMAT);
    let view = target.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.render(gpu, &mut encoder, &view, camera);
    gpu.queue.submit([encoder.finish()]);
    gpu.read_texture_rgba8(&target)
}

pub fn save(
    world: &World,
    path: &Path,
    camera: &Camera,
    width: u32,
    height: u32,
    hour: f32,
) -> anyhow::Result<()> {
    let gpu = pollster::block_on(Gpu::headless())?;
    let library = ModelLibrary::load_dir(&models_dir())?;
    let mut renderer = Renderer::new(
        &gpu,
        FORMAT,
        width,
        height,
        world.horizon_heights()?,
        &library,
    )?;
    // Load the tiles around the camera right away: no streaming for a single frame.
    let mut tiles = TileMap::default();
    for coord in wanted_tiles(camera.position, 2) {
        tiles.insert(coord, world.load_tile(coord)?);
    }
    for coord in wanted_tiles(camera.position, 2) {
        renderer.add_tile(&gpu, &tiles, coord);
    }
    // All the ground cover in reach at once (the app spreads this over frames).
    renderer.update_cover(&tiles, camera.position, usize::MAX);
    renderer.hour = hour;
    let (light, weather) = ZoneSet::load_default().blend_at(&tiles, camera.position, hour);
    renderer.light = light;
    renderer.weather = weather;
    renderer.settle_weather();
    let pixels = render_to_pixels(&gpu, &mut renderer, camera, width, height);
    image::save_buffer(path, &pixels, width, height, image::ColorType::Rgba8)
        .with_context(|| format!("writing {}", path.display()))?;
    log::info!("saved {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::flat_horizon;

    /// The whole renderer, end to end: sky at the top of the image, the scene at the bottom.
    #[test]
    fn default_view_has_sky_above_and_scene_below() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let (w, h) = (64, 64);
        let coord = crate::world::TileCoord { x: 0, z: 0 };
        let mut tiles = TileMap::default();
        tiles.insert(coord, crate::terrain::tile::TerrainTile::generate(1, coord));
        let mut renderer =
            Renderer::new(&gpu, FORMAT, w, h, flat_horizon(), &ModelLibrary::default()).unwrap();
        renderer.add_tile(&gpu, &tiles, coord);
        // Above the middle of the terrain, looking a little down.
        let camera = Camera {
            position: glam::Vec3::new(128.0, 60.0, 128.0),
            pitch: -10f32.to_radians(),
            ..Default::default()
        };
        let pixels = render_to_pixels(&gpu, &mut renderer, &camera, w, h);
        let pixel = |x: u32, y: u32| &pixels[((y * w + x) * 4) as usize..][..3];

        // Daytime sky: blue on top.
        let top = pixel(w / 2, 1);
        assert!(
            top[2] > top[0] && top[2] > 120,
            "top should be blue sky, got {top:?}"
        );
        let bottom = pixel(w / 2, h - 2);
        assert_ne!(bottom, top, "bottom should show the scene, not the sky");
    }
}
