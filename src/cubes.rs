//! A field of coloured boxes: a 3D test scene until we have terrain.

use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::gpu::DEPTH_FORMAT;
use crate::shader;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColorVertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

impl ColorVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ColorVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// An axis-aligned box.
#[derive(Clone, Copy, Debug)]
pub struct Cube {
    pub center: Vec3,
    pub size: Vec3,
    pub color: Vec3,
}

/// 36 vertices (6 faces × 2 triangles × 3), counter-clockwise seen from outside.
/// Each face gets a fixed brightness so the shape reads without lighting.
pub fn cube_vertices(cube: &Cube) -> Vec<ColorVertex> {
    // (normal, brightness)
    let faces = [
        (Vec3::Y, 1.0),
        (Vec3::NEG_Y, 0.5),
        (Vec3::X, 0.8),
        (Vec3::NEG_X, 0.8),
        (Vec3::Z, 0.65),
        (Vec3::NEG_Z, 0.65),
    ];
    let half = cube.size * 0.5;
    let mut out = Vec::with_capacity(36);
    for (n, brightness) in faces {
        // Two axes that span the face, chosen so that u × v = n (counter-clockwise from outside).
        let u = if n.y.abs() > 0.5 { Vec3::X } else { Vec3::Y };
        let v = n.cross(u);
        let corner = |su: f32, sv: f32| cube.center + (n + u * su + v * sv) * half;
        let quad = [
            corner(-1.0, -1.0),
            corner(1.0, -1.0),
            corner(1.0, 1.0),
            corner(-1.0, 1.0),
        ];
        let color = (cube.color * brightness).to_array();
        for i in [0, 1, 2, 0, 2, 3] {
            out.push(ColorVertex {
                position: quad[i].to_array(),
                color,
            });
        }
    }
    out
}

/// The default scene: a ground slab and a 5×5 grid of boxes.
pub fn test_scene() -> Vec<Cube> {
    let mut cubes = vec![Cube {
        center: Vec3::new(0.0, -0.5, 0.0),
        size: Vec3::new(40.0, 1.0, 40.0),
        color: Vec3::new(0.3, 0.5, 0.25),
    }];
    for x in -2..=2 {
        for z in -2..=2 {
            let height = 1.0 + ((x + z) as f32).abs();
            cubes.push(Cube {
                center: Vec3::new(x as f32 * 5.0, height * 0.5, z as f32 * 5.0),
                size: Vec3::new(1.5, height, 1.5),
                color: Vec3::new(0.5 + x as f32 * 0.1, 0.4, 0.5 + z as f32 * 0.1),
            });
        }
    }
    cubes
}

pub struct CubesPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
}

const SHADER: &str = "cubes.wgsl";

impl CubesPass {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        cubes: &[Cube],
    ) -> anyhow::Result<Self> {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cubes layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);

        let vertices: Vec<ColorVertex> = cubes.iter().flat_map(cube_vertices).collect();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        Ok(Self {
            pipeline,
            pipeline_layout,
            target_format,
            vertex_buffer,
            vertex_count: vertices.len() as u32,
        })
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        target_format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cubes pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(ColorVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(target_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                // Reversed-Z: nearer fragments have a *greater* depth.
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    /// Rebuild the pipeline if `name` is our shader. On a shader error, keep the old pipeline.
    pub fn reload_shader(&mut self, device: &wgpu::Device, name: &str) -> Result<(), String> {
        if name != SHADER {
            return Ok(());
        }
        let source = shader::load_wgsl(SHADER)?;
        self.pipeline =
            Self::build_pipeline(device, &self.pipeline_layout, self.target_format, &source);
        Ok(())
    }

    /// Expects bind group 0 (globals) to be set already.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::globals::{Globals, GlobalsUniform};
    use crate::gpu::Gpu;

    #[test]
    fn every_triangle_faces_outward() {
        let cube = Cube {
            center: Vec3::new(1.0, 2.0, 3.0),
            size: Vec3::splat(2.0),
            color: Vec3::ONE,
        };
        let verts = cube_vertices(&cube);
        assert_eq!(verts.len(), 36);
        for tri in verts.chunks(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| Vec3::from(v.position));
            let normal = (b - a).cross(c - a);
            let outward = (a + b + c) / 3.0 - cube.center;
            assert!(
                normal.dot(outward) > 0.0,
                "triangle {a} {b} {c} winds inward"
            );
        }
    }

    /// A red box in front of a blue box: the depth test must keep the red one,
    /// even though the blue box is drawn last.
    #[test]
    fn nearer_box_wins_the_depth_test() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (w, h) = (64, 64);
        let target = gpu.create_target(w, h, format);
        let view = target.create_view(&Default::default());
        let depth = gpu.create_depth_view(w, h);

        let red = Cube {
            center: Vec3::new(0.0, 0.0, -5.0),
            size: Vec3::ONE,
            color: Vec3::X,
        };
        let blue = Cube {
            center: Vec3::new(0.0, 0.0, -10.0),
            size: Vec3::splat(4.0),
            color: Vec3::Z,
        };
        let globals = Globals::new(&gpu.device);
        let pass_obj = CubesPass::new(&gpu.device, format, &globals.layout, &[red, blue]).unwrap();

        let camera = Camera {
            position: Vec3::ZERO,
            ..Default::default()
        };
        globals.update(
            &gpu.queue,
            &GlobalsUniform::new(camera.view_projection(1.0), camera.position),
        );

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &globals.bind_group, &[]);
            pass_obj.draw(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);

        let pixels = gpu.read_texture_rgba8(&target);
        let pixel = |x: u32, y: u32| &pixels[((y * w + x) * 4) as usize..][..4];
        let centre = pixel(w / 2, h / 2);
        assert!(
            centre[0] > 100 && centre[2] < 50,
            "centre should be red, got {centre:?}"
        );
        let edge = pixel(w / 2, h / 2 - 12); // outside the red box, inside the blue one
        assert!(
            edge[2] > 100 && edge[0] < 50,
            "edge should be blue, got {edge:?}"
        );
    }
}
