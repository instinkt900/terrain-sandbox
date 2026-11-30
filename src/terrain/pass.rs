//! Draws terrain tiles, one draw call per visible chunk.

use wgpu::util::DeviceExt;

use super::layers::ChunkLayers;
use super::mesh::{self, TerrainVertex};
use super::textures;
use super::tile::TerrainTile;
use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::math::{Aabb, Frustum};
use crate::shader;
use crate::world::consts::{CHUNK_VERTS, CHUNKS_PER_TILE, WEIGHT_RES};

/// The weight maps of all chunks in a tile, side by side in one texture.
const ATLAS_SIZE: u32 = (CHUNKS_PER_TILE * WEIGHT_RES) as u32;

const SHADER: &str = "terrain.wgsl";

/// The GPU side of one chunk.
struct ChunkMesh {
    vertex_buffer: wgpu::Buffer,
    bounds: Aabb,
}

pub struct TerrainPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    /// Every chunk has the same grid, so all chunks share one index buffer.
    index_buffer: wgpu::Buffer,
    index_count: u32,
    chunks: Vec<ChunkMesh>,
    /// Bind group 1: ground textures, weight atlas, chunk layer ids.
    material: wgpu::BindGroup,
    weight_atlas: wgpu::Texture,
    chunk_layer_buffer: wgpu::Buffer,
}

impl TerrainPass {
    pub fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        tile: &TerrainTile,
    ) -> anyhow::Result<Self> {
        let device = &gpu.device;
        let material_layout = Self::material_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&material_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);

        let indices = mesh::grid_indices(CHUNK_VERTS as u32);
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chunk indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mut chunks = Vec::with_capacity(CHUNKS_PER_TILE * CHUNKS_PER_TILE);
        for cz in 0..CHUNKS_PER_TILE {
            for cx in 0..CHUNKS_PER_TILE {
                let (x0, z0) = TerrainTile::chunk_origin(cx, cz);
                let vertices = mesh::chunk_vertices(&tile.heights, x0, z0);
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk vertices"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                });
                chunks.push(ChunkMesh {
                    vertex_buffer,
                    bounds: tile.chunk_bounds(cx, cz),
                });
            }
        }

        let ground_view = textures::create_ground_array(gpu);
        let weight_atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("weight atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Not sRGB: weights are numbers, not colours.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // One vec4<u32> of layer ids per chunk.
        let chunk_layer_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk layer ids"),
            size: (CHUNKS_PER_TILE * CHUNKS_PER_TILE * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let material = Self::material_bind_group(
            device,
            &material_layout,
            &ground_view,
            &weight_atlas.create_view(&Default::default()),
            &chunk_layer_buffer,
        );

        let terrain = Self {
            pipeline,
            pipeline_layout,
            target_format,
            index_buffer,
            index_count: indices.len() as u32,
            chunks,
            material,
            weight_atlas,
            chunk_layer_buffer,
        };
        for cz in 0..CHUNKS_PER_TILE {
            for cx in 0..CHUNKS_PER_TILE {
                terrain.upload_layers(
                    &gpu.queue,
                    cx,
                    cz,
                    &tile.layers[TerrainTile::chunk_index(cx, cz)],
                );
            }
        }
        Ok(terrain)
    }

    fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let texture = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain material layout"),
            entries: &[
                texture(0, wgpu::TextureViewDimension::D2Array),
                sampler(1),
                texture(2, wgpu::TextureViewDimension::D2),
                sampler(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn material_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        ground: &wgpu::TextureView,
        weights: &wgpu::TextureView,
        chunk_layers: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        // Ground textures repeat, use mipmaps, and stay sharp at grazing angles (anisotropic).
        let ground_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ground sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        // Weights blend smoothly between texels and never wrap.
        let weight_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("weight sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain material"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ground),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&ground_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(weights),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&weight_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: chunk_layers.as_entire_binding(),
                },
            ],
        })
    }

    /// Send one chunk's layer ids and weight map to the GPU.
    pub fn upload_layers(&self, queue: &wgpu::Queue, cx: usize, cz: usize, layers: &ChunkLayers) {
        let ids = layers.ids.map(|id| id as u32);
        let offset = (TerrainTile::chunk_index(cx, cz) * 16) as u64;
        queue.write_buffer(&self.chunk_layer_buffer, offset, bytemuck::bytes_of(&ids));
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.weight_atlas,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: (cx * WEIGHT_RES) as u32,
                    y: (cz * WEIGHT_RES) as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&layers.weights),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * WEIGHT_RES as u32),
                rows_per_image: Some(WEIGHT_RES as u32),
            },
            wgpu::Extent3d {
                width: WEIGHT_RES as u32,
                height: WEIGHT_RES as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        target_format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain pipeline"),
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

    /// Rebuild one chunk's vertices and bounds from the tile, after the heights changed.
    pub fn update_chunk(&mut self, queue: &wgpu::Queue, tile: &TerrainTile, cx: usize, cz: usize) {
        let (x0, z0) = TerrainTile::chunk_origin(cx, cz);
        let vertices = mesh::chunk_vertices(&tile.heights, x0, z0);
        let chunk = &mut self.chunks[TerrainTile::chunk_index(cx, cz)];
        queue.write_buffer(&chunk.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        chunk.bounds = tile.chunk_bounds(cx, cz);
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Draw the chunks inside the frustum. Returns how many were drawn.
    /// Expects bind group 0 (globals) to be set already.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frustum: &Frustum) -> usize {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.material, &[]);
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        let mut drawn = 0;
        for (index, chunk) in self.chunks.iter().enumerate() {
            if !frustum.intersects(&chunk.bounds) {
                continue;
            }
            pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
            // One instance, numbered with the chunk index: the shader reads it as
            // @builtin(instance_index) to find the chunk's layers.
            let i = index as u32;
            pass.draw_indexed(0..self.index_count, 0, i..i + 1);
            drawn += 1;
        }
        drawn
    }
}
