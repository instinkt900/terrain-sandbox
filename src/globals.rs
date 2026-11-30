//! Per-frame values every shader can read: bind group 0.

use glam::{Mat4, Vec3};

/// Must match `struct Globals` in the WGSL shaders. WGSL aligns vec3 to 16 bytes,
/// so we use vec4 / padding to keep both sides the same.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GlobalsUniform {
    pub view_proj: [[f32; 4]; 4],
    /// xyz = camera position, w unused.
    pub camera_pos: [f32; 4],
    /// xyz = direction towards the sun (normalised), w unused.
    pub sun_dir: [f32; 4],
    /// Editor brush ring: [centre x, centre z, radius, 1 = shown / 0 = hidden].
    pub brush: [f32; 4],
    /// [time in seconds, wind strength 0..1, wind direction x, wind direction z].
    pub time_wind: [f32; 4],
}

impl GlobalsUniform {
    pub fn new(view_proj: Mat4, camera_pos: Vec3, sun_dir: Vec3) -> Self {
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: camera_pos.extend(1.0).to_array(),
            sun_dir: sun_dir.normalize().extend(0.0).to_array(),
            brush: [0.0; 4],
            time_wind: [0.0; 4],
        }
    }
}

/// The GPU side: one uniform buffer and its bind group.
pub struct Globals {
    pub buffer: wgpu::Buffer,
    pub layout: wgpu::BindGroupLayout,
    pub bind_group: wgpu::BindGroup,
}

impl Globals {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<GlobalsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            buffer,
            layout,
            bind_group,
        }
    }

    pub fn update(&self, queue: &wgpu::Queue, data: &GlobalsUniform) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(data));
    }
}
