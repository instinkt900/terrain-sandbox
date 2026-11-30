//! Rain and snow: particles in a box around the camera, moved by a compute shader on the GPU.

use glam::{Vec2, Vec3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::shader;

const UPDATE_SHADER: &str = "weather_update.wgsl";
const DRAW_SHADER: &str = "weather_draw.wgsl";
/// Particles in total: the first half are rain drops, the second half snow flakes.
pub const PARTICLES: u32 = 16 * 1024;
/// Side of the box of particles around the camera, metres.
pub const BOX_SIZE: f32 = 50.0;
/// Threads per workgroup in the compute shader (must match `@workgroup_size`).
const WORKGROUP: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Particle {
    /// World position, wrapped into [0, BOX_SIZE) on each axis.
    pub position: [f32; 3],
    /// A random number per particle, so they do not all move the same.
    pub seed: f32,
}

/// Must match `struct Params` in both weather shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// xyz = camera position wrapped into the box, w = box size.
    camera_box: [f32; 4],
    /// x = seconds since the last update, y = index of the first snow flake, z = time.
    step: [f32; 4],
    /// xz = wind velocity, m/s.
    wind: [f32; 4],
}

/// Where a particle (stored wrapped into the box) is relative to the camera: the copy of it that
/// is nearest, in -box/2 .. box/2. The draw shader does the same; this is for tests.
pub fn relative_to_camera(particle: Vec3, camera: Vec3, box_size: f32) -> Vec3 {
    let wrap = |v: f32| v - box_size * (v / box_size).floor();
    let half = box_size * 0.5;
    let d = particle - camera + Vec3::splat(half);
    Vec3::new(wrap(d.x), wrap(d.y), wrap(d.z)) - Vec3::splat(half)
}

pub struct WeatherPass {
    update: wgpu::ComputePipeline,
    update_layout: wgpu::PipelineLayout,
    update_group: wgpu::BindGroup,
    draw: wgpu::RenderPipeline,
    draw_layout: wgpu::PipelineLayout,
    draw_group: wgpu::BindGroup,
    target_format: wgpu::TextureFormat,
    params: wgpu::Buffer,
    pub particles: wgpu::Buffer,
}

impl WeatherPass {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
    ) -> anyhow::Result<Self> {
        // Start with every particle at a random place in the box.
        let mut rng = StdRng::seed_from_u64(7);
        let start: Vec<Particle> = (0..PARTICLES)
            .map(|_| Particle {
                position: std::array::from_fn(|_| rng.random_range(0.0..BOX_SIZE)),
                seed: rng.random(),
            })
            .collect();
        let particles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weather particles"),
            size: (start.len() * std::mem::size_of::<Particle>()) as u64,
            // STORAGE: the compute shader writes it, the vertex shader reads it.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&particles, 0, bytemuck::cast_slice(&start));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weather params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Two layouts over the same buffers: the compute shader writes the particles
        // (`read_only: false`), the vertex shader only reads them.
        let layout_with = |read_only: bool, stage: wgpu::ShaderStages| {
            let buffer = |ty| wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            };
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("weather"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: stage,
                        ty: buffer(wgpu::BufferBindingType::Uniform),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: stage,
                        ty: buffer(wgpu::BufferBindingType::Storage { read_only }),
                        count: None,
                    },
                ],
            })
        };
        let update_bgl = layout_with(false, wgpu::ShaderStages::COMPUTE);
        let draw_bgl = layout_with(true, wgpu::ShaderStages::VERTEX);
        let group_for = |layout: &wgpu::BindGroupLayout| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("weather"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: particles.as_entire_binding(),
                    },
                ],
            })
        };
        let update_group = group_for(&update_bgl);
        let draw_group = group_for(&draw_bgl);

        let update_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weather update layout"),
            bind_group_layouts: &[Some(&update_bgl)],
            ..Default::default()
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weather draw layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&draw_bgl)],
            ..Default::default()
        });
        let update_source = shader::load_wgsl(UPDATE_SHADER).map_err(anyhow::Error::msg)?;
        let draw_source = shader::load_wgsl(DRAW_SHADER).map_err(anyhow::Error::msg)?;
        Ok(Self {
            update: Self::build_update(device, &update_layout, &update_source),
            update_layout,
            update_group,
            draw: Self::build_draw(device, &draw_layout, target_format, &draw_source),
            draw_layout,
            draw_group,
            target_format,
            params,
            particles,
        })
    }

    fn build_update(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        source: &str,
    ) -> wgpu::ComputePipeline {
        let module = shader::create_module(device, UPDATE_SHADER, source);
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("weather update"),
            layout: Some(layout),
            module: &module,
            entry_point: Some("update"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn build_draw(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let module = shader::create_module(device, DRAW_SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("weather draw"),
            layout: Some(layout),
            // No vertex buffers: the shader reads the particles from the storage buffer.
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false), // see-through, like water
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
        if shader::affects(name, UPDATE_SHADER) {
            self.update = Self::build_update(
                device,
                &self.update_layout,
                &shader::load_wgsl(UPDATE_SHADER)?,
            );
        }
        if shader::affects(name, DRAW_SHADER) {
            let source = shader::load_wgsl(DRAW_SHADER)?;
            self.draw = Self::build_draw(device, &self.draw_layout, self.target_format, &source);
        }
        Ok(())
    }

    /// Move every particle by `dt` seconds, on the GPU. `wind` is the wind velocity (x, z) in m/s.
    pub fn update(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        camera: Vec3,
        wind: Vec2,
        dt: f32,
        time: f32,
    ) {
        let wrapped = Vec3::new(
            camera.x.rem_euclid(BOX_SIZE),
            camera.y.rem_euclid(BOX_SIZE),
            camera.z.rem_euclid(BOX_SIZE),
        );
        let params = Params {
            camera_box: wrapped.extend(BOX_SIZE).to_array(),
            step: [dt, (PARTICLES / 2) as f32, time, 0.0],
            wind: [wind.x, 0.0, wind.y, 0.0],
        };
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("weather update"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.update);
        pass.set_bind_group(0, &self.update_group, &[]);
        // One thread per particle, in groups of 64.
        pass.dispatch_workgroups(PARTICLES.div_ceil(WORKGROUP), 1, 1);
    }

    /// Draw `rain` (0..1) of the rain drops and `snow` (0..1) of the snow flakes.
    /// Bind group 0 (globals) must be set.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, rain: f32, snow: f32) {
        let half = PARTICLES / 2;
        let count = |amount: f32| (amount.clamp(0.0, 1.0) * half as f32) as u32;
        let (rain, snow) = (count(rain), count(snow));
        if rain + snow == 0 {
            return;
        }
        pass.set_pipeline(&self.draw);
        pass.set_bind_group(1, &self.draw_group, &[]);
        // Six vertices (two triangles) per particle; the instance number picks the particle.
        pass.draw(0..6, 0..rain);
        pass.draw(0..6, half..half + snow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particles_wrap_to_the_nearest_copy() {
        let camera = Vec3::new(1000.0, 30.0, -500.0);
        // A particle stored in the box, and the camera far away: the result is within half a box.
        let rel = relative_to_camera(Vec3::new(3.0, 49.0, 10.0), camera, BOX_SIZE);
        assert!(rel.abs().max_element() <= BOX_SIZE * 0.5, "{rel}");
        // It is the same point, moved by whole boxes.
        let back = rel + camera - Vec3::new(3.0, 49.0, 10.0);
        for v in back.to_array() {
            assert!(
                (v / BOX_SIZE - (v / BOX_SIZE).round()).abs() < 1e-4,
                "{back}"
            );
        }
    }

    /// Run the compute shader once and read the particles back: rain must fall.
    #[test]
    fn compute_shader_moves_rain_down() {
        let gpu = pollster::block_on(Gpu::headless()).unwrap();
        let globals = crate::globals::Globals::new(
            &gpu.device,
            &crate::shadow::ShadowMap::new(&gpu.device, 16, 10.0).view,
        );
        let weather = WeatherPass::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba16Float,
            &globals.layout,
        )
        .unwrap();
        let before = read_particles(&gpu, &weather.particles);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        weather.update(&gpu, &mut encoder, Vec3::ZERO, Vec2::ZERO, 0.1, 0.0);
        gpu.queue.submit([encoder.finish()]);
        let after = read_particles(&gpu, &weather.particles);

        // Rain drop 0 falls 9 m/s × 0.1 s = 0.9 m (unless it wrapped round the box's floor).
        let (y0, y1) = (before[0].position[1], after[0].position[1]);
        let fell = (y0 - y1).rem_euclid(BOX_SIZE);
        assert!((fell - 0.9).abs() < 0.01, "fell {fell}");
        // A snow flake falls much more slowly.
        let i = (PARTICLES / 2) as usize;
        let snow = (before[i].position[1] - after[i].position[1]).rem_euclid(BOX_SIZE);
        assert!(snow < 0.3, "snow fell {snow}");
    }

    fn read_particles(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<Particle> {
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        gpu.queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = staging.get_mapped_range(..).unwrap();
        bytemuck::cast_slice(&data).to_vec()
    }
}
