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
use crate::terrain::heightmap::Heightmap;
use crate::terrain::horizon::HorizonPass;
use crate::terrain::pass::{DrawStats, TerrainPass};
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::consts::TILE_CELLS;
use crate::world::tiles::TileMap;

/// Direction towards the sun: from the north-west (+z is south), 40° above the horizon.
pub fn sun_direction() -> Vec3 {
    let elevation = 40f32.to_radians();
    let azimuth = 225f32.to_radians();
    Vec3::new(
        elevation.cos() * azimuth.sin(),
        elevation.sin(),
        elevation.cos() * azimuth.cos(),
    )
}

/// A horizon far below the ground, for tests that do not have a world folder.
pub fn flat_horizon() -> Vec<f32> {
    let size = 2 * crate::world::consts::HALF_WORLD_TILES as usize * 4 + 1;
    vec![-1000.0; size * size]
}

pub const SKY_COLOR: wgpu::Color = wgpu::Color {
    r: 0.35,
    g: 0.55,
    b: 0.85,
    a: 1.0,
};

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
    /// Seconds since start, for animation (wind).
    pub time: f32,
    /// Wind strength (0..1) and direction (x, z).
    pub wind: (f32, glam::Vec2),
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
    pub fn new(
        gpu: &Gpu,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        horizon_heights: Vec<f32>,
        library: &ModelLibrary,
    ) -> anyhow::Result<Self> {
        let globals = Globals::new(&gpu.device);
        let terrain = TerrainPass::new(gpu, format, &globals.layout)?;
        let horizon = HorizonPass::new(gpu, format, &globals.layout, horizon_heights)?;
        let debug = DebugDraw::new(&gpu.device, format, &globals.layout)?;
        let objects = ObjectPass::new(gpu, format, &globals.layout, library)?;
        let cover = CoverPass::new(gpu, format, &globals.layout, 1)?;
        Ok(Self {
            globals,
            terrain,
            horizon,
            objects,
            cover,
            time: 0.0,
            wind: (0.5, glam::Vec2::new(0.8, 0.6)),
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
    }

    /// Upload a newly loaded tile, and refresh its neighbours' edge chunks: their normals
    /// on the shared edge can now use this tile's heights.
    pub fn add_tile(&mut self, gpu: &Gpu, tiles: &TileMap, coord: TileCoord) {
        self.terrain.add_tile(gpu, coord, tiles);
        self.horizon.set_loaded(&gpu.queue, coord, true);
        if let Some(tile) = tiles.get(coord) {
            self.objects.set_tile(coord, &tile.objects);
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
            self.terrain.update_chunk(&gpu.queue, tiles, coord, cx, cz);
        }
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
                .and_then(|()| self.cover.reload_shader(&gpu.device, name));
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
        let mut uniform = GlobalsUniform::new(view_proj, camera.position, sun_direction());
        if let Some((center, radius)) = self.brush_ring {
            uniform.brush = [center.x, center.z, radius, 1.0];
        }
        let (strength, dir) = self.wind;
        uniform.time_wind = [self.time, strength, dir.x, dir.y];
        self.globals.update(&gpu.queue, &uniform);
        self.terrain.prepare(&gpu.queue, camera.position);
        self.debug.upload(&gpu.queue, camera.position);
        let objects = self.objects.prepare(gpu, camera.position, &frustum);
        let cover = self.cover.prepare(gpu, camera.position, &frustum);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(SKY_COLOR),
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
        // Last: where anything is in front, the depth test skips the horizon.
        self.horizon.draw(&mut pass);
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
}
