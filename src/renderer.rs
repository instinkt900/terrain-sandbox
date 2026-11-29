//! Draws the 3D scene into any colour target: the window or an off-screen texture.

use glam::Vec3;

use crate::camera::Camera;
use crate::globals::{Globals, GlobalsUniform};
use crate::gpu::Gpu;
use crate::terrain::heightmap::Heightmap;
use crate::terrain::noise;
use crate::terrain::pass::TerrainPass;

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

pub struct Renderer {
    pub globals: Globals,
    terrain: TerrainPass,
    depth_view: wgpu::TextureView,
    size: (u32, u32),
    /// The last shader error, for the overlay. `None` when all shaders are fine.
    pub shader_error: Option<String>,
}

impl Renderer {
    pub fn new(
        gpu: &Gpu,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> anyhow::Result<Self> {
        let globals = Globals::new(&gpu.device);
        let map = Heightmap::from_fn(257, 1.0, |x, z| noise::terrain_height(x, z, 1));
        let terrain = TerrainPass::new(&gpu.device, format, &globals.layout, &map)?;
        Ok(Self {
            globals,
            terrain,
            depth_view: gpu.create_depth_view(width, height),
            size: (width, height),
            shader_error: None,
        })
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        self.size = (width, height);
        self.depth_view = gpu.create_depth_view(width, height);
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
    ) {
        let aspect = self.size.0 as f32 / self.size.1 as f32;
        let uniform = GlobalsUniform::new(
            camera.view_projection(aspect),
            camera.position,
            sun_direction(),
        );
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
        self.terrain.draw(&mut pass);
    }
}
