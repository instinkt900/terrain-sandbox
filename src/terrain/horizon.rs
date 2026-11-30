//! The horizon: one low-detail mesh of the whole world, for where no tile is loaded.
//! WoW does the same with its WDL files.

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::heightmap::Heightmap;
use super::mesh::{self, TerrainVertex};
use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::shader;
use crate::world::TileCoord;
use crate::world::consts::{HALF_WORLD_TILES, HORIZON_SPACING, TILE_SIZE};

const SHADER: &str = "horizon.wgsl";
/// Tiles along one side of the loaded-tiles mask: one texel per tile.
const MASK_SIZE: u32 = 2 * HALF_WORLD_TILES as u32;

pub struct HorizonPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// One texel per tile: 255 where the tile is loaded (the horizon sinks out of sight there).
    mask: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    /// Grid heights, kept to rebuild normals when a patch changes.
    heights: Heightmap,
}

impl HorizonPass {
    /// `heights` from `World::horizon_heights`.
    pub fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        heights: Vec<f32>,
    ) -> anyhow::Result<Self> {
        let device = &gpu.device;
        let size = (heights.len() as f64).sqrt() as usize;
        let heights = Heightmap {
            size,
            spacing: HORIZON_SPACING,
            heights,
        };

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("horizon vertices"),
            contents: bytemuck::cast_slice(&Self::vertices(&heights)),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let indices = mesh::grid_indices(size as u32);
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("horizon indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mask = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("loaded tiles mask"),
            size: wgpu::Extent3d {
                width: MASK_SIZE,
                height: MASK_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("horizon layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("horizon"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &mask.create_view(&Default::default()),
                ),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("horizon pipeline layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);

        Ok(Self {
            pipeline,
            pipeline_layout,
            target_format,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            mask,
            bind_group,
            heights,
        })
    }

    /// World position of horizon vertex (0, 0).
    fn start() -> f32 {
        -(HALF_WORLD_TILES as f32) * TILE_SIZE
    }

    fn vertices(heights: &Heightmap) -> Vec<TerrainVertex> {
        let start = Self::start();
        let mut out = mesh::grid_vertices(|x, z| heights.get(x, z), heights.spacing, heights.size);
        for v in &mut out {
            v.position[0] += start;
            v.position[2] += start;
        }
        out
    }

    /// Mark a tile as loaded (the horizon hides there) or not.
    pub fn set_loaded(&self, queue: &wgpu::Queue, coord: TileCoord, loaded: bool) {
        let (x, z) = (coord.x + HALF_WORLD_TILES, coord.z + HALF_WORLD_TILES);
        if !(0..MASK_SIZE as i32).contains(&x) || !(0..MASK_SIZE as i32).contains(&z) {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.mask,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: x as u32,
                    y: z as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &[if loaded { 255 } else { 0 }],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: None,
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    /// A tile was edited: copy its new heights into the horizon (call when it unloads).
    pub fn update_tile(&mut self, queue: &wgpu::Queue, coord: TileCoord, tile: &Heightmap) {
        if coord.x.abs() >= HALF_WORLD_TILES || coord.z.abs() >= HALF_WORLD_TILES {
            return;
        }
        let size = self.heights.size;
        crate::world::write_horizon_patch(&mut self.heights.heights, size, coord, tile);
        // Simplest correct update: rebuild the whole vertex buffer (1 MB, a few ms).
        let vertices = Self::vertices(&self.heights);
        queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        target_format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("horizon pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(TerrainVertex::layout())],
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
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    pub fn triangle_count(&self) -> usize {
        self.index_count as usize / 3
    }

    /// For tests: the world position of horizon vertex (x, z).
    pub fn vertex_position(&self, x: usize, z: usize) -> Vec3 {
        let start = Self::start();
        Vec3::new(
            start + x as f32 * HORIZON_SPACING,
            self.heights.get(x as isize, z as isize),
            start + z as f32 * HORIZON_SPACING,
        )
    }
}
