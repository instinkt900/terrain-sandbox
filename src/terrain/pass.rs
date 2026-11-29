//! Draws terrain tiles, one draw call per visible chunk.

use wgpu::util::DeviceExt;

use super::mesh::{self, TerrainVertex};
use super::tile::TerrainTile;
use crate::gpu::DEPTH_FORMAT;
use crate::math::{Aabb, Frustum};
use crate::shader;
use crate::world::consts::{CHUNK_VERTS, CHUNKS_PER_TILE};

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
}

impl TerrainPass {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        tile: &TerrainTile,
    ) -> anyhow::Result<Self> {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain layout"),
            bind_group_layouts: &[Some(globals_layout)],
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

        Ok(Self {
            pipeline,
            pipeline_layout,
            target_format,
            index_buffer,
            index_count: indices.len() as u32,
            chunks,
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

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Draw the chunks inside the frustum. Returns how many were drawn.
    /// Expects bind group 0 (globals) to be set already.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frustum: &Frustum) -> usize {
        pass.set_pipeline(&self.pipeline);
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        let mut drawn = 0;
        for chunk in self.chunks.iter().filter(|c| frustum.intersects(&c.bounds)) {
            pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
            pass.draw_indexed(0..self.index_count, 0, 0..1);
            drawn += 1;
        }
        drawn
    }
}
