//! Draws the 3D scene into any colour target: the window or an off-screen texture.

use glam::Vec3;

use crate::camera::Camera;
use crate::cover::pass::{CoverPass, CoverStats};
use crate::debug_draw::DebugDraw;
use crate::editor::sculpt::VertexRect;
use crate::editor::undo::Changed;
use crate::globals::{Globals, GlobalsUniform};
use crate::gpu::Gpu;
use crate::math::Frustum;
use crate::objects::library::ModelLibrary;
use crate::objects::pass::{ObjectPass, ObjectStats};
use crate::shadow::ShadowMap;
use crate::sky::light::{LightKey, LightProfile, sun_direction};
use crate::sky::pass::{HDR_FORMAT, SkyPass, TonemapPass};
use crate::terrain::heightmap::Heightmap;
use crate::terrain::horizon::HorizonPass;
use crate::terrain::pass::{DrawStats, TerrainPass};
use crate::terrain::tile::TerrainTile;
use crate::water::WaterPass;
use crate::weather::WeatherPass;
use crate::world::TileCoord;
use crate::world::consts::TILE_CELLS;
use crate::world::tiles::TileMap;
use crate::zones::Weather;

/// A horizon far below the ground, for tests that do not have a world folder.
pub fn flat_horizon() -> Vec<f32> {
    let size = 2 * crate::world::consts::HALF_WORLD_TILES as usize * 4 + 1;
    vec![-1000.0; size * size]
}

/// The HDR colour target and its view.
fn create_hdr_target(gpu: &Gpu, width: u32, height: u32) -> wgpu::TextureView {
    gpu.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Numbers from the last frame, for the overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub terrain: DrawStats,
    pub objects: ObjectStats,
    pub cover: CoverStats,
    pub tiles: usize,
    pub horizon_triangles: usize,
}

pub struct Renderer {
    pub globals: Globals,
    terrain: TerrainPass,
    horizon: HorizonPass,
    objects: ObjectPass,
    cover: CoverPass,
    sky: SkyPass,
    tonemap: TonemapPass,
    water: WaterPass,
    weather_pass: WeatherPass,
    /// How wet the ground is (0..1): rises while it rains, dries slowly after.
    wetness: f32,
    /// How much snow lies on the ground (0..1).
    snow_cover: f32,
    /// `time` at the last frame, to find the frame time.
    last_time: f32,
    /// The scene is drawn here, then tonemapped to the output.
    hdr_view: wgpu::TextureView,
    shadow_map: ShadowMap,
    /// Draw sun shadows.
    pub shadows: bool,
    /// Time of day, 0..24.
    pub hour: f32,
    /// The light to draw with, already blended for the camera's zone (see `zones::ZoneSet`).
    pub light: LightKey,
    /// The weather: wind strength and fog thickness here, rain and snow in chapter 21.
    pub weather: Weather,
    /// Show each chunk's zone as a colour (the editor's Zones mode).
    pub show_zones: bool,
    /// Seconds since start, for animation (wind).
    pub time: f32,
    /// Wind direction (x, z). The strength comes from the weather.
    pub wind_dir: glam::Vec2,
    /// Boxes to draw this frame: push to `debug.boxes` before `render`.
    pub debug: DebugDraw,
    depth_view: wgpu::TextureView,
    size: (u32, u32),
    /// The last shader error, for the overlay. `None` when all shaders are fine.
    pub shader_error: Option<String>,
    /// Where to draw the editor's brush ring: centre and radius.
    pub brush_ring: Option<(Vec3, f32)>,
}

impl Renderer {
    /// `output_format` is the format of the targets `render` draws to (the window, a screenshot).
    /// The scene passes draw to an HDR texture; only the tonemap pass uses `output_format`.
    pub fn new(
        gpu: &Gpu,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        horizon_heights: Vec<f32>,
        library: &ModelLibrary,
    ) -> anyhow::Result<Self> {
        let shadow_map = ShadowMap::new(&gpu.device, 2048, 120.0);
        let globals = Globals::new(&gpu.device, &shadow_map.view);
        let format = HDR_FORMAT;
        let terrain = TerrainPass::new(gpu, format, &globals.layout, &globals.shadow_layout)?;
        let horizon = HorizonPass::new(gpu, format, &globals.layout, horizon_heights)?;
        let debug = DebugDraw::new(&gpu.device, format, &globals.layout)?;
        let objects = ObjectPass::new(
            gpu,
            format,
            &globals.layout,
            &globals.shadow_layout,
            library,
        )?;
        let cover = CoverPass::new(gpu, format, &globals.layout, 1)?;
        let sky = SkyPass::new(&gpu.device, &globals.layout)?;
        let water = WaterPass::new(&gpu.device, format, &globals.layout)?;
        let weather_pass = WeatherPass::new(&gpu.device, &gpu.queue, format, &globals.layout)?;
        let hdr_view = create_hdr_target(gpu, width, height);
        let tonemap = TonemapPass::new(&gpu.device, output_format, &globals.layout, &hdr_view)?;
        Ok(Self {
            globals,
            terrain,
            horizon,
            objects,
            cover,
            sky,
            tonemap,
            water,
            weather_pass,
            wetness: 0.0,
            snow_cover: 0.0,
            last_time: 0.0,
            hdr_view,
            shadow_map,
            shadows: true,
            hour: 10.0,
            light: LightProfile::built_in().sample(10.0),
            weather: Weather {
                fog_scale: 1.0,
                wind: 0.5,
                ..Default::default()
            },
            show_zones: false,
            time: 0.0,
            wind_dir: glam::Vec2::new(0.8, 0.6),
            debug,
            depth_view: gpu.create_depth_view(width, height),
            size: (width, height),
            shader_error: None,
            brush_ring: None,
        })
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        self.size = (width, height);
        self.depth_view = gpu.create_depth_view(width, height);
        self.hdr_view = create_hdr_target(gpu, width, height);
        self.tonemap.set_input(&gpu.device, &self.hdr_view);
    }

    /// Upload a newly loaded tile, and refresh its neighbours' edge chunks: their normals
    /// on the shared edge can now use this tile's heights.
    pub fn add_tile(&mut self, gpu: &Gpu, tiles: &TileMap, coord: TileCoord) {
        self.terrain.add_tile(gpu, coord, tiles);
        self.horizon.set_loaded(&gpu.queue, coord, true);
        if let Some(tile) = tiles.get(coord) {
            self.objects.set_tile(coord, &tile.objects);
            self.water.set_tile(coord, tile);
        }
        let last = TILE_CELLS;
        let edges = [
            (
                (-1, 0),
                VertexRect {
                    x0: last - 1,
                    z0: 0,
                    x1: last,
                    z1: last,
                },
            ),
            (
                (1, 0),
                VertexRect {
                    x0: 0,
                    z0: 0,
                    x1: 1,
                    z1: last,
                },
            ),
            (
                (0, -1),
                VertexRect {
                    x0: 0,
                    z0: last - 1,
                    x1: last,
                    z1: last,
                },
            ),
            (
                (0, 1),
                VertexRect {
                    x0: 0,
                    z0: 0,
                    x1: last,
                    z1: 1,
                },
            ),
        ];
        for ((dx, dz), rect) in edges {
            self.update_heights(gpu, tiles, coord.offset(dx, dz), rect);
        }
        // Hand the queued uploads to the GPU now. wgpu collects `write_buffer` and `write_texture`
        // calls until the next submit, and each new write gets slower while the list is long.
        // Loading many tiles before one submit (as screenshots do) would take minutes.
        gpu.queue.submit([]);
    }

    /// `edited` is the tile's heights if it was edited, so the horizon can show the change.
    pub fn remove_tile(&mut self, gpu: &Gpu, coord: TileCoord, edited: Option<&Heightmap>) {
        self.terrain.remove_tile(coord);
        self.objects.remove_tile(coord);
        self.water.remove_tile(coord);
        if let Some(heights) = edited {
            self.horizon.update_tile(&gpu.queue, coord, heights);
        }
        self.horizon.set_loaded(&gpu.queue, coord, false);
    }

    /// Send edits to the GPU: rebuild every chunk that uses changed heights,
    /// and upload the layers of every repainted chunk.
    pub fn apply_changes(&mut self, gpu: &Gpu, tiles: &TileMap, changes: &[(TileCoord, Changed)]) {
        for (coord, changed) in changes {
            // Plants stand on the ground and grow from its textures: remake them where it changed.
            self.cover
                .invalidate(*coord, changed.layers.iter().copied());
            if let Some(rect) = changed.heights {
                self.cover.invalidate(*coord, rect.touched_chunks());
                self.update_heights(gpu, tiles, *coord, rect);
                // Heights on or next to a tile edge change the neighbour's normals too.
                let last = TILE_CELLS;
                if rect.x0 <= 1 {
                    let edge = VertexRect {
                        x0: last - 1,
                        x1: last,
                        ..rect
                    };
                    self.update_heights(gpu, tiles, coord.offset(-1, 0), edge);
                }
                if rect.x1 >= last - 1 {
                    let edge = VertexRect {
                        x0: 0,
                        x1: 1,
                        ..rect
                    };
                    self.update_heights(gpu, tiles, coord.offset(1, 0), edge);
                }
                if rect.z0 <= 1 {
                    let edge = VertexRect {
                        z0: last - 1,
                        z1: last,
                        ..rect
                    };
                    self.update_heights(gpu, tiles, coord.offset(0, -1), edge);
                }
                if rect.z1 >= last - 1 {
                    let edge = VertexRect {
                        z0: 0,
                        z1: 1,
                        ..rect
                    };
                    self.update_heights(gpu, tiles, coord.offset(0, 1), edge);
                }
            }
            if let Some(tile) = tiles.get(*coord) {
                if changed.objects {
                    self.objects.set_tile(*coord, &tile.objects);
                }
                if changed.zones {
                    self.terrain.set_zones(*coord, &tile.zones);
                }
                // The water's depth colours depend on the ground under it, too.
                if changed.water || changed.heights.is_some() {
                    self.water.set_tile(*coord, tile);
                }
                if changed.water || changed.holes {
                    // No grass under water or in holes.
                    self.cover.invalidate(*coord, crate::water::all_chunks());
                }
                for &(cx, cz) in &changed.layers {
                    let layers = &tile.layers[TerrainTile::chunk_index(cx, cz)];
                    self.terrain
                        .upload_layers(&gpu.queue, *coord, cx, cz, layers);
                }
            }
        }
    }

    fn update_heights(&mut self, gpu: &Gpu, tiles: &TileMap, coord: TileCoord, rect: VertexRect) {
        for (cx, cz) in rect.touched_chunks() {
            self.terrain.update_chunk(gpu, tiles, coord, cx, cz);
        }
    }

    /// Set the ground's wetness and snow cover to match the weather at once, with no waiting
    /// (screenshots, tests).
    pub fn settle_weather(&mut self) {
        self.wetness = self.weather.rain.min(1.0);
        self.snow_cover = self.weather.snow.min(1.0);
    }

    /// Make ground cover near the camera: up to `budget` chunks per call.
    pub fn update_cover(&mut self, tiles: &TileMap, camera_pos: Vec3, budget: usize) {
        self.cover.update(tiles, camera_pos, budget);
    }

    /// Rebuild the pipelines that use the changed shader files.
    pub fn reload_shaders(&mut self, gpu: &Gpu, changed: &[String]) {
        for name in changed {
            let result = self
                .terrain
                .reload_shader(&gpu.device, name)
                .and_then(|()| self.horizon.reload_shader(&gpu.device, name))
                .and_then(|()| self.debug.reload_shader(&gpu.device, name))
                .and_then(|()| self.objects.reload_shader(&gpu.device, name))
                .and_then(|()| self.cover.reload_shader(&gpu.device, name))
                .and_then(|()| self.sky.reload_shader(&gpu.device, name))
                .and_then(|()| self.tonemap.reload_shader(&gpu.device, name))
                .and_then(|()| self.water.reload_shader(&gpu.device, name))
                .and_then(|()| self.weather_pass.reload_shader(&gpu.device, name));
            match result {
                Ok(()) => {
                    log::info!("reloaded {name}");
                    self.shader_error = None;
                }
                Err(e) => {
                    log::error!("{e}");
                    self.shader_error = Some(e);
                }
            }
        }
    }

    /// Record the commands to draw one frame into `target`.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &Camera,
    ) -> RenderStats {
        let aspect = self.size.0 as f32 / self.size.1 as f32;
        // Culling works in world space; the shaders work relative to the camera.
        let frustum = Frustum::from_view_proj(camera.view_projection(aspect));
        let view_proj = camera.view_projection_relative(aspect);
        let light = LightKey {
            fog_density: self.light.fog_density * self.weather.fog_scale,
            ..self.light
        };
        let sun = sun_direction(self.hour);
        let mut uniform = GlobalsUniform::new(view_proj, camera.position, sun, &light);
        // No shadows from a sun that is (almost) down: they would be endless streaks.
        let shadows = self.shadows && sun.y > 0.05;
        if shadows {
            let map = &self.shadow_map;
            uniform.shadow_view_proj = map.view_projection(camera.position, sun).to_cols_array_2d();
            uniform.shadow_params = [1.0 / map.size as f32, 0.15, 0.0, 1.0];
        }
        if let Some((center, radius)) = self.brush_ring {
            uniform.brush = [center.x, center.z, radius, 1.0];
        }
        let dir = self.wind_dir;
        uniform.time_wind = [self.time, self.weather.wind, dir.x, dir.y];
        uniform.editor_view[0] = if self.show_zones { 1.0 } else { 0.0 };

        // Wetness and snow cover follow the weather slowly: wet in about 20 s, dry in about a minute.
        let dt = (self.time - self.last_time).clamp(0.0, 0.1);
        self.last_time = self.time;
        let approach = |value: f32, target: f32, up: f32, down: f32| {
            let rate = if target > value { up } else { down };
            value + (target - value) * (rate * dt).min(1.0)
        };
        self.wetness = approach(
            self.wetness,
            self.weather.rain.min(1.0),
            1.0 / 20.0,
            1.0 / 60.0,
        );
        self.snow_cover = approach(
            self.snow_cover,
            self.weather.snow.min(1.0),
            1.0 / 30.0,
            1.0 / 90.0,
        );
        let w = &self.weather;
        uniform.weather = [w.rain, w.snow, self.wetness, self.snow_cover];
        self.globals.update(&gpu.queue, &uniform);
        self.terrain.prepare(&gpu.queue, camera.position);
        self.debug.upload(&gpu.queue, camera.position);
        self.water.prepare(gpu, camera.position);
        let wind = self.wind_dir * self.weather.wind * 8.0; // up to 8 m/s
        self.weather_pass
            .update(gpu, encoder, camera.position, wind, dt, self.time);
        let objects = self
            .objects
            .prepare(gpu, camera.position, &frustum, self.shadow_map.radius);
        let cover = self.cover.prepare(gpu, camera.position, &frustum);

        if shadows {
            // The shadow map first: depth only, from the sun.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map.view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0), // an ordinary projection: 1 is far
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.globals.shadow_bind_group, &[]);
            self.terrain
                .draw_shadow(&mut pass, camera.position, self.shadow_map.radius);
            self.objects.draw_shadow(&mut pass);
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // Every pixel is drawn (the sky fills the rest), so the clear colour never shows.
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0), // reversed-Z: 0 is "infinitely far"
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &self.globals.bind_group, &[]);
        let terrain = self.terrain.draw(&mut pass, &frustum, camera.position);
        self.objects.draw(&mut pass);
        self.cover.draw(&mut pass);
        self.debug.draw(&mut pass);
        // See-through, so after everything solid. (The horizon and sky only fill empty pixels,
        // so drawing them after the water is fine.)
        self.water.draw(&mut pass);
        self.weather_pass
            .draw(&mut pass, self.weather.rain, self.weather.snow);
        // Where anything is in front, the depth test skips the horizon, and then the sky.
        self.horizon.draw(&mut pass);
        self.sky.draw(&mut pass);
        drop(pass);

        // HDR to the output, with exposure and the filmic curve.
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tonemap"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_bind_group(0, &self.globals.bind_group, &[]);
        self.tonemap.draw(&mut pass);
        drop(pass);

        RenderStats {
            terrain,
            objects,
            cover,
            tiles: self.terrain.tile_count(),
            horizon_triangles: self.horizon.triangle_count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn culling_draws_some_chunks_but_not_all() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let coord = TileCoord { x: 0, z: 0 };
        let mut tiles = TileMap::default();
        tiles.insert(coord, TerrainTile::generate(1, coord));
        let mut renderer = Renderer::new(
            &gpu,
            format,
            64,
            64,
            flat_horizon(),
            &ModelLibrary::default(),
        )
        .unwrap();
        renderer.add_tile(&gpu, &tiles, coord);
        let target = gpu.create_target(64, 64, format);
        let view = target.create_view(&Default::default());

        // Just outside the tile's south edge, looking north and a little down: the near chunks
        // are close (full detail), the far ones are 250 m away, and the chunks behind are culled.
        let camera = Camera {
            position: Vec3::new(128.0, 90.0, 270.0),
            yaw: 0.0,
            pitch: -25f32.to_radians(),
            ..Default::default()
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = renderer.render(&gpu, &mut encoder, &view, &camera);
        gpu.queue.submit([encoder.finish()]);

        let t = stats.terrain;
        assert_eq!(t.chunks_total, 256);
        assert!(t.chunks_drawn > 0, "nothing drawn");
        assert!(
            t.chunks_drawn < 256,
            "{} drawn: culling does not work",
            t.chunks_drawn
        );
        // Near chunks at full detail, far ones less.
        assert!(
            t.chunks_per_lod[0] > 0 && t.chunks_per_lod[1] > 0,
            "{:?}",
            t.chunks_per_lod
        );
    }

    /// A rock floating over flat ground at noon: with shadows on, the picture is darker.
    #[test]
    fn a_floating_rock_casts_a_shadow() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let coord = TileCoord { x: 0, z: 0 };
        let mut tile = TerrainTile::flat();
        tile.objects.push(crate::objects::ObjectInstance {
            model: "rock".into(),
            position: [128.0, 12.0, 136.0],
            yaw: 0.0,
            scale: 5.0,
        });
        let mut tiles = TileMap::default();
        tiles.insert(coord, tile);
        let mut library = ModelLibrary::default();
        library.add("rock".into(), crate::objects::shapes::rock());
        let mut renderer = Renderer::new(&gpu, format, 64, 64, flat_horizon(), &library).unwrap();
        renderer.add_tile(&gpu, &tiles, coord);
        renderer.hour = 12.0;
        // Looking straight down from above the rock.
        let camera = Camera {
            position: Vec3::new(128.0, 32.0, 128.0),
            pitch: -89f32.to_radians(),
            ..Default::default()
        };
        let mut brightness = |shadows: bool| {
            renderer.shadows = shadows;
            let target = gpu.create_target(64, 64, format);
            let view = target.create_view(&Default::default());
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu, &mut encoder, &view, &camera);
            gpu.queue.submit([encoder.finish()]);
            gpu.read_texture_rgba8(&target)
                .iter()
                .map(|&b| b as u64)
                .sum::<u64>()
        };
        let lit = brightness(false);
        let shadowed = brightness(true);
        assert!(
            shadowed < lit * 97 / 100,
            "shadowed {shadowed} vs lit {lit}"
        );
    }
}
