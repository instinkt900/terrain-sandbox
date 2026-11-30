//! Draws the 3D scene into any colour target: the window or an off-screen texture.

use glam::Vec3;

use crate::camera::Camera;
use crate::editor::undo::Changed;
use crate::globals::{Globals, GlobalsUniform};
use crate::gpu::Gpu;
use crate::math::Frustum;
use crate::terrain::pass::TerrainPass;
use crate::terrain::tile::TerrainTile;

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

pub const SKY_COLOR: wgpu::Color = wgpu::Color {
    r: 0.35,
    g: 0.55,
    b: 0.85,
    a: 1.0,
};

/// Numbers from the last frame, for the overlay.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub chunks_drawn: usize,
    pub chunks_total: usize,
}

pub struct Renderer {
    pub globals: Globals,
    pub tile: TerrainTile,
    terrain: TerrainPass,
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
        tile: TerrainTile,
    ) -> anyhow::Result<Self> {
        let globals = Globals::new(&gpu.device);
        let terrain = TerrainPass::new(gpu, format, &globals.layout, &tile)?;
        Ok(Self {
            globals,
            tile,
            terrain,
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

    /// Send edits to the GPU: rebuild every chunk that uses changed heights,
    /// and upload the layers of every repainted chunk.
    pub fn apply_changes(&mut self, gpu: &Gpu, changed: &Changed) {
        if let Some(rect) = changed.heights {
            for (cx, cz) in rect.touched_chunks() {
                self.terrain.update_chunk(&gpu.queue, &self.tile, cx, cz);
            }
        }
        for &(cx, cz) in &changed.layers {
            let layers = &self.tile.layers[TerrainTile::chunk_index(cx, cz)];
            self.terrain.upload_layers(&gpu.queue, cx, cz, layers);
        }
    }

    /// Rebuild the pipelines that use the changed shader files.
    pub fn reload_shaders(&mut self, gpu: &Gpu, changed: &[String]) {
        for name in changed {
            match self.terrain.reload_shader(&gpu.device, name) {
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
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &Camera,
    ) -> RenderStats {
        let aspect = self.size.0 as f32 / self.size.1 as f32;
        let view_proj = camera.view_projection(aspect);
        let frustum = Frustum::from_view_proj(view_proj);
        let mut uniform = GlobalsUniform::new(view_proj, camera.position, sun_direction());
        if let Some((center, radius)) = self.brush_ring {
            uniform.brush = [center.x, center.z, radius, 1.0];
        }
        self.globals.update(&gpu.queue, &uniform);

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
        let chunks_drawn = self.terrain.draw(&mut pass, &frustum);
        RenderStats {
            chunks_drawn,
            chunks_total: self.terrain.chunk_count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::TileCoord;

    #[test]
    fn culling_draws_some_chunks_but_not_all() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let tile = TerrainTile::generate(1, TileCoord { x: 0, z: 0 });
        let renderer = Renderer::new(&gpu, format, 64, 64, tile).unwrap();
        let target = gpu.create_target(64, 64, format);
        let view = target.create_view(&Default::default());

        // In the middle of the tile, looking along the ground: about a quarter of the chunks.
        let camera = Camera {
            position: Vec3::new(128.0, 100.0, 128.0),
            yaw: 0.0,
            pitch: 0.0,
            ..Default::default()
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = renderer.render(&gpu, &mut encoder, &view, &camera);
        gpu.queue.submit([encoder.finish()]);

        assert_eq!(stats.chunks_total, 256);
        assert!(stats.chunks_drawn > 0, "nothing drawn");
        assert!(
            stats.chunks_drawn < 128,
            "{} drawn: culling does not work",
            stats.chunks_drawn
        );
    }
}
