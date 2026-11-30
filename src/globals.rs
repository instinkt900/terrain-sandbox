//! Per-frame values every shader can read: bind group 0.

use glam::{Mat4, Vec3};

use crate::sky::light::LightKey;

/// Must match `struct Globals` in common.wgsl. WGSL aligns vec3 to 16 bytes,
/// so everything is a vec4 (or a matrix) to keep both sides the same.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GlobalsUniform {
    /// Camera-relative view-projection: for (world position - camera position).
    pub view_proj: [[f32; 4]; 4],
    /// Its inverse: from clip space back to a camera-relative direction (the sky uses it).
    pub inv_view_proj: [[f32; 4]; 4],
    /// xyz = camera position, w unused.
    pub camera_pos: [f32; 4],
    /// xyz = direction towards the sun (normalised), w unused.
    pub sun_dir: [f32; 4],
    /// Editor brush ring: [centre x, centre z, radius, 1 = shown / 0 = hidden].
    pub brush: [f32; 4],
    /// [time in seconds, wind strength 0..1, wind direction x, wind direction z].
    pub time_wind: [f32; 4],
    /// The rest come from the light profile. rgb = colour, w unused unless noted.
    pub sun_color: [f32; 4],
    pub ambient_sky: [f32; 4],
    pub ambient_ground: [f32; 4],
    /// rgb = fog colour, w = fog density per metre.
    pub fog: [f32; 4],
    pub sky_top: [f32; 4],
    pub sky_horizon: [f32; 4],
    /// x = exposure for the tonemap pass.
    pub exposure: [f32; 4],
}

impl GlobalsUniform {
    pub fn new(view_proj: Mat4, camera_pos: Vec3, sun_dir: Vec3, light: &LightKey) -> Self {
        let rgb = |c: [f32; 3]| [c[0], c[1], c[2], 0.0];
        let [r, g, b] = light.fog_color;
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            camera_pos: camera_pos.extend(1.0).to_array(),
            sun_dir: sun_dir.normalize().extend(0.0).to_array(),
            brush: [0.0; 4],
            time_wind: [0.0; 4],
            sun_color: rgb(light.sun_color),
            ambient_sky: rgb(light.ambient_sky),
            ambient_ground: rgb(light.ambient_ground),
            fog: [r, g, b, light.fog_density],
            sky_top: rgb(light.sky_top),
            sky_horizon: rgb(light.sky_horizon),
            exposure: [light.exposure, 0.0, 0.0, 0.0],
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
