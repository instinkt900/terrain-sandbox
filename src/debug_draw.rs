//! Debug drawing: coloured boxes, rebuilt every frame. Used for the walking character until
//! chapter 14 brings real meshes, and handy for showing anything else while you work.

use glam::Vec3;

use crate::gpu::DEPTH_FORMAT;
use crate::shader;

const SHADER: &str = "debug.wgsl";
/// Boxes per frame the vertex buffer has room for.
const MAX_BOXES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugVertex {
    /// Relative to the camera, like the terrain.
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
}

impl DebugVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
}

/// A box to draw this frame.
#[derive(Clone, Copy, Debug)]
pub struct DebugBox {
    pub center: Vec3,
    pub half_size: Vec3,
    pub color: Vec3,
}

pub struct DebugDraw {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
    /// Boxes for the next frame. Cleared by `upload`.
    pub boxes: Vec<DebugBox>,
}

impl DebugDraw {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
    ) -> anyhow::Result<Self> {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("debug layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug vertices"),
            size: (MAX_BOXES * 36 * std::mem::size_of::<DebugVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            pipeline,
            pipeline_layout,
            target_format,
            vertex_buffer,
            vertex_count: 0,
            boxes: Vec::new(),
        })
    }

    /// Turn this frame's boxes into triangles relative to the camera, and upload them.
    pub fn upload(&mut self, queue: &wgpu::Queue, camera_pos: Vec3) {
        let mut vertices = Vec::with_capacity(self.boxes.len() * 36);
        for b in self.boxes.drain(..).take(MAX_BOXES) {
            for (n, quad) in box_faces(b.center - camera_pos, b.half_size) {
                for i in [0, 1, 2, 0, 2, 3] {
                    vertices.push(DebugVertex {
                        position: quad[i].to_array(),
                        normal: n.to_array(),
                        color: b.color.to_array(),
                    });
                }
            }
        }
        queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        self.vertex_count = vertices.len() as u32;
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        target_format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("debug pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<DebugVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &DebugVertex::ATTRIBUTES,
                })],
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
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    pub fn reload_shader(&mut self, device: &wgpu::Device, name: &str) -> Result<(), String> {
        if !shader::affects(name, SHADER) {
            return Ok(());
        }
        let source = shader::load_wgsl(SHADER)?;
        self.pipeline =
            Self::build_pipeline(device, &self.pipeline_layout, self.target_format, &source);
        Ok(())
    }

    /// Expects bind group 0 (globals) to be set already.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

/// The six faces of a box: (outward normal, four corners counter-clockwise seen from outside).
fn box_faces(center: Vec3, half: Vec3) -> [(Vec3, [Vec3; 4]); 6] {
    [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ]
    .map(|n| {
        // Two axes across the face, with u × v = n (as in chapter 3's boxes).
        let u = if n.y.abs() > 0.5 { Vec3::X } else { Vec3::Y };
        let v = n.cross(u);
        let corner = |su: f32, sv: f32| center + (n + u * su + v * sv) * half;
        (
            n,
            [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ],
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_faces_point_outward() {
        for (n, quad) in box_faces(Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)) {
            let normal = (quad[1] - quad[0]).cross(quad[2] - quad[0]);
            assert!(normal.dot(n) > 0.0);
            let centre = (quad[0] + quad[2]) * 0.5;
            assert!(centre.dot(n) > 0.0, "face {n} is on the wrong side");
        }
    }
}
