//! Water: a flat surface per chunk at the chunk's water height, drawn see-through after the
//! solid scene. Each vertex knows how deep the water is under it, which gives the colour.

use std::collections::HashMap;

use glam::Vec3;

use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::shader;
use crate::terrain::tile::TerrainTile;
use crate::world::TileCoord;
use crate::world::consts::{CHUNK_SIZE, CHUNKS_PER_TILE};

const SHADER: &str = "water.wgsl";
/// Quads along one side of a chunk's water surface: 4 × 4, so the depth follows the ground.
const QUADS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct WaterVertex {
    /// Relative to the camera (filled in each frame).
    position: [f32; 3],
    /// Water depth here: surface height minus ground height. Negative on dry ground.
    depth: f32,
}

impl WaterVertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32];
}

/// The triangles of every water chunk in a tile, in tile space. Two triangles per quad, no index buffer.
pub fn tile_water_mesh(tile: &TerrainTile) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    let step = CHUNK_SIZE / QUADS as f32;
    for (index, level) in tile.water.iter().enumerate() {
        let Some(level) = *level else {
            continue;
        };
        let (cx, cz) = TerrainTile::chunk_coords(index);
        let (x0, z0) = (cx as f32 * CHUNK_SIZE, cz as f32 * CHUNK_SIZE);
        let vertex = |i: usize, j: usize| {
            let (x, z) = (x0 + i as f32 * step, z0 + j as f32 * step);
            [x, level, z, level - tile.heights.sample(x, z)]
        };
        for j in 0..QUADS {
            for i in 0..QUADS {
                let (a, b, c, d) = (
                    vertex(i, j),
                    vertex(i + 1, j),
                    vertex(i, j + 1),
                    vertex(i + 1, j + 1),
                );
                // Counter-clockwise seen from above, like the terrain.
                out.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }
    out
}

pub struct WaterPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    tiles: HashMap<TileCoord, Vec<[f32; 4]>>,
    buffer: wgpu::Buffer,
    capacity: usize,
    vertex_count: u32,
}

impl WaterPass {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
    ) -> anyhow::Result<Self> {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build(device, &layout, target_format, &source);
        let capacity = 6 * 1024;
        Ok(Self {
            pipeline,
            layout,
            target_format,
            tiles: HashMap::new(),
            buffer: Self::vertex_buffer(device, capacity),
            capacity,
            vertex_count: 0,
        })
    }

    fn vertex_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("water vertices"),
            size: (capacity * std::mem::size_of::<WaterVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// (Re)build a tile's water surface. Call when the tile loads, or its water or heights change.
    pub fn set_tile(&mut self, coord: TileCoord, tile: &TerrainTile) {
        let mesh = tile_water_mesh(tile);
        if mesh.is_empty() {
            self.tiles.remove(&coord);
        } else {
            self.tiles.insert(coord, mesh);
        }
    }

    pub fn remove_tile(&mut self, coord: TileCoord) {
        self.tiles.remove(&coord);
    }

    /// Put this frame's water triangles, relative to the camera, into the vertex buffer.
    pub fn prepare(&mut self, gpu: &Gpu, camera_pos: Vec3) {
        let mut vertices = Vec::new();
        for (coord, mesh) in &self.tiles {
            let (ox, oz) = coord.origin();
            let offset = Vec3::new(ox, 0.0, oz) - camera_pos;
            vertices.extend(mesh.iter().map(|&[x, y, z, depth]| WaterVertex {
                position: (Vec3::new(x, y, z) + offset).to_array(),
                depth,
            }));
        }
        if vertices.len() > self.capacity {
            self.capacity = vertices.len().next_power_of_two();
            self.buffer = Self::vertex_buffer(&gpu.device, self.capacity);
        }
        gpu.queue
            .write_buffer(&self.buffer, 0, bytemuck::cast_slice(&vertices));
        self.vertex_count = vertices.len() as u32;
    }

    fn build(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let module = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<WaterVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &WaterVertex::ATTRIBUTES,
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // See-through: colour × alpha + what is behind × (1 - alpha).
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            // Both sides: from under water you see the surface from below.
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                // Tested against the solid scene, but not written: water does not hide what is
                // drawn after it, and see-through surfaces should not block each other.
                depth_write_enabled: Some(false),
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
        if shader::affects(name, SHADER) {
            self.pipeline = Self::build(
                device,
                &self.layout,
                self.target_format,
                &shader::load_wgsl(SHADER)?,
            );
        }
        Ok(())
    }

    /// Draw after the solid scene. Bind group 0 must be set.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}

/// Every chunk index of a tile, for invalidating a whole tile's ground cover.
pub fn all_chunks() -> impl Iterator<Item = (usize, usize)> {
    (0..CHUNKS_PER_TILE * CHUNKS_PER_TILE).map(TerrainTile::chunk_coords)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_mesh_covers_wet_chunks_and_knows_the_depth() {
        let mut tile = TerrainTile::flat(); // ground at 0
        tile.water[TerrainTile::chunk_index(2, 3)] = Some(1.5);
        let mesh = tile_water_mesh(&tile);
        assert_eq!(mesh.len(), QUADS * QUADS * 6);
        for [x, y, z, depth] in mesh {
            assert!((32.0..=48.0).contains(&x) && (48.0..=64.0).contains(&z));
            assert_eq!(y, 1.5);
            assert_eq!(depth, 1.5);
        }
    }

    #[test]
    fn water_triangles_face_up() {
        let mut tile = TerrainTile::flat();
        tile.water[0] = Some(1.0);
        for tri in tile_water_mesh(&tile).chunks(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| Vec3::new(v[0], v[1], v[2]));
            assert!((b - a).cross(c - a).y > 0.0);
        }
    }
}
