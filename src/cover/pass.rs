//! Draws ground cover: per-chunk plant lists made near the camera, drawn with instancing,
//! swaying in the wind.

use std::collections::HashMap;
use std::ops::Range;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::{CoverInstance, KIND_COUNT, generate_chunk};
use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::math::{Aabb, Frustum};
use crate::objects::mesh::{MeshData, MeshVertex};
use crate::shader;
use crate::world::TileCoord;
use crate::world::consts::{CHUNK_SIZE, CHUNKS_PER_TILE};
use crate::world::tiles::TileMap;

const SHADER: &str = "cover.wgsl";

/// Per-instance data. Must match the instance inputs in cover.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    /// xyz = position relative to the camera, w = yaw.
    offset_yaw: [f32; 4],
    /// x = scale (already shrunk by distance), y = a random phase for the wind.
    scale_phase: [f32; 4],
}

impl InstanceRaw {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4];
}

type ChunkKey = (TileCoord, usize, usize);

struct ChunkCover {
    plants: Vec<CoverInstance>,
    /// World-space box around the plants, for culling.
    bounds: Aabb,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CoverStats {
    pub chunks: usize,
    pub drawn: usize,
}

pub struct CoverPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    /// (base vertex, index range) of each kind's mesh.
    meshes: [(i32, Range<u32>); KIND_COUNT],
    chunks: HashMap<ChunkKey, ChunkCover>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    batches: Vec<(usize, Range<u32>)>,
    /// Plants grow out to this distance (metres).
    pub radius: f32,
    seed: u32,
}

impl CoverPass {
    pub fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        seed: u32,
    ) -> anyhow::Result<Self> {
        let device = &gpu.device;
        let kinds = [
            grass_clump(GRASS_BASE, GRASS_TIP, 7),
            grass_clump(DRY_BASE, DRY_TIP, 4),
            flower(),
        ];
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        let meshes = kinds.map(|mesh| {
            let base = vertices.len() as i32;
            let start = indices.len() as u32;
            vertices.extend_from_slice(&mesh.vertices);
            indices.extend_from_slice(&mesh.indices);
            (base, start..indices.len() as u32)
        });
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cover vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cover indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cover layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);
        let instance_capacity = 16 * 1024;
        Ok(Self {
            pipeline,
            pipeline_layout,
            target_format,
            vertex_buffer,
            index_buffer,
            meshes,
            chunks: HashMap::new(),
            instance_buffer: Self::instance_buffer(device, instance_capacity),
            instance_capacity,
            batches: Vec::new(),
            radius: 70.0,
            seed,
        })
    }

    fn instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cover instances"),
            size: (capacity * std::mem::size_of::<InstanceRaw>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Make plants for up to `budget` chunks near the camera that have none yet (nearest first),
    /// and forget chunks that are far away or whose tile is gone.
    pub fn update(&mut self, tiles: &TileMap, camera_pos: Vec3, budget: usize) {
        let reach = self.radius + CHUNK_SIZE;
        self.chunks.retain(|(coord, cx, cz), _| {
            tiles.contains(*coord)
                && chunk_center(*coord, *cx, *cz).distance(camera_pos) < reach + CHUNK_SIZE
        });

        let mut wanted = chunks_near(camera_pos, self.radius);
        wanted.retain(|key| tiles.contains(key.0) && !self.chunks.contains_key(key));
        for (coord, cx, cz) in wanted.into_iter().take(budget) {
            let tile = tiles.get(coord).expect("checked above");
            let plants = generate_chunk(tile, coord, cx, cz, self.seed);
            let (ox, oz) = coord.origin();
            let origin = Vec3::new(ox, 0.0, oz);
            let mut bounds = Aabb::new(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in &plants {
                bounds.min = bounds.min.min(p.position + origin);
                bounds.max = bounds.max.max(p.position + origin + Vec3::Y);
            }
            self.chunks
                .insert((coord, cx, cz), ChunkCover { plants, bounds });
        }
    }

    /// Forget the plants of these chunks: the ground under them changed. `update` remakes them.
    pub fn invalidate(
        &mut self,
        coord: TileCoord,
        chunks: impl IntoIterator<Item = (usize, usize)>,
    ) {
        for (cx, cz) in chunks {
            self.chunks.remove(&(coord, cx, cz));
        }
    }

    /// Instances for this frame: shrink plants towards the edge of the radius, cull whole chunks.
    pub fn prepare(&mut self, gpu: &Gpu, camera_pos: Vec3, frustum: &Frustum) -> CoverStats {
        let mut per_kind: [Vec<InstanceRaw>; KIND_COUNT] = Default::default();
        let mut stats = CoverStats {
            chunks: self.chunks.len(),
            drawn: 0,
        };
        for ((coord, _, _), chunk) in &self.chunks {
            if chunk.plants.is_empty() || !frustum.intersects(&chunk.bounds) {
                continue;
            }
            let (ox, oz) = coord.origin();
            let origin = Vec3::new(ox, 0.0, oz);
            for p in &chunk.plants {
                let world = p.position + origin;
                let distance = world.distance(camera_pos);
                // Full size up to 70 % of the radius, then shrink to nothing at the edge.
                let shrink = 1.0 - smoothstep(self.radius * 0.7, self.radius, distance);
                if shrink <= 0.0 {
                    continue;
                }
                per_kind[p.kind as usize].push(InstanceRaw {
                    offset_yaw: (world - camera_pos).extend(p.yaw).to_array(),
                    scale_phase: [p.scale * shrink, p.yaw * 3.7, 0.0, 0.0],
                });
            }
        }
        self.batches.clear();
        let mut all = Vec::new();
        for (kind, instances) in per_kind.into_iter().enumerate() {
            if !instances.is_empty() {
                let start = all.len() as u32;
                all.extend(instances);
                self.batches.push((kind, start..all.len() as u32));
            }
        }
        if all.len() > self.instance_capacity {
            self.instance_capacity = all.len().next_power_of_two();
            self.instance_buffer = Self::instance_buffer(&gpu.device, self.instance_capacity);
        }
        gpu.queue
            .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&all));
        stats.drawn = all.len();
        stats
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        target_format: wgpu::TextureFormat,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cover pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<MeshVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &MeshVertex::ATTRIBUTES,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<InstanceRaw>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &InstanceRaw::ATTRIBUTES,
                    }),
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(target_format.into())],
                compilation_options: Default::default(),
            }),
            // Blades are flat: draw both sides.
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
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

    /// Expects bind group 0 (globals) to be set already, and `prepare` to have run.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.batches.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for (kind, instances) in &self.batches {
            let (base, indices) = &self.meshes[*kind];
            pass.draw_indexed(indices.clone(), *base, instances.clone());
        }
    }
}

fn chunk_center(coord: TileCoord, cx: usize, cz: usize) -> Vec3 {
    let (ox, oz) = coord.origin();
    Vec3::new(
        ox + (cx as f32 + 0.5) * CHUNK_SIZE,
        0.0,
        oz + (cz as f32 + 0.5) * CHUNK_SIZE,
    )
}

/// Chunks whose centre is within `radius` (+ half a chunk) of the camera, ignoring height,
/// nearest first.
pub fn chunks_near(camera_pos: Vec3, radius: f32) -> Vec<ChunkKey> {
    let flat = Vec3::new(camera_pos.x, 0.0, camera_pos.z);
    let reach = radius + CHUNK_SIZE * 0.75;
    let first = TileCoord::at(flat.x - reach, flat.z - reach);
    let last = TileCoord::at(flat.x + reach, flat.z + reach);
    let mut out = Vec::new();
    for tz in first.z..=last.z {
        for tx in first.x..=last.x {
            let coord = TileCoord { x: tx, z: tz };
            for cz in 0..CHUNKS_PER_TILE {
                for cx in 0..CHUNKS_PER_TILE {
                    if chunk_center(coord, cx, cz).distance(flat) < reach {
                        out.push((coord, cx, cz));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| {
        let d = |k: &ChunkKey| chunk_center(k.0, k.1, k.2).distance(flat);
        d(a).total_cmp(&d(b))
    });
    out
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const GRASS_BASE: Vec3 = Vec3::new(0.04, 0.09, 0.02);
const GRASS_TIP: Vec3 = Vec3::new(0.20, 0.36, 0.08);
const DRY_BASE: Vec3 = Vec3::new(0.12, 0.09, 0.04);
const DRY_TIP: Vec3 = Vec3::new(0.45, 0.38, 0.16);

/// One blade: a thin triangle from the ground to a tip that leans a little.
fn blade(angle: f32, lean: f32, height: f32, base: Vec3, tip: Vec3) -> MeshData {
    let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
    let side = Vec3::new(-dir.z, 0.0, dir.x) * 0.04;
    // Normals point up: lit like the ground under them, which hides that the blades are flat.
    let v = |p: Vec3, c: Vec3| MeshVertex {
        position: p.to_array(),
        normal: [0.0, 1.0, 0.0],
        color: c.to_array(),
    };
    MeshData {
        vertices: vec![
            v(-side, base),
            v(side, base),
            v(dir * lean + Vec3::Y * height, tip),
        ],
        indices: vec![0, 1, 2],
    }
}

/// A clump of blades around a point.
fn grass_clump(base: Vec3, tip: Vec3, blades: u32) -> MeshData {
    let mut mesh = MeshData::default();
    for i in 0..blades {
        let a = i as f32 * 2.4; // the golden angle, roughly: spreads the blades evenly
        let height = 0.35 + 0.25 * ((i * 7 % 5) as f32 / 4.0);
        mesh.append(&blade(a, 0.12, height, base, tip));
    }
    mesh
}

/// A few blades and a flower head on top.
fn flower() -> MeshData {
    let mut mesh = grass_clump(GRASS_BASE, GRASS_TIP, 3);
    let petal = Vec3::new(0.9, 0.8, 0.25);
    let top = Vec3::Y * 0.45;
    let v = |p: Vec3| MeshVertex {
        position: (top + p).to_array(),
        normal: [0.0, 1.0, 0.0],
        color: petal.to_array(),
    };
    let base = mesh.vertices.len() as u32;
    for p in [
        Vec3::new(-0.06, 0.0, -0.06),
        Vec3::new(0.06, 0.0, -0.06),
        Vec3::new(0.06, 0.0, 0.06),
        Vec3::new(-0.06, 0.0, 0.06),
    ] {
        mesh.vertices.push(v(p));
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cover::CoverKind;

    #[test]
    fn chunks_near_are_sorted_and_in_reach() {
        let camera = Vec3::new(100.0, 50.0, 100.0);
        let chunks = chunks_near(camera, 40.0);
        assert!(!chunks.is_empty());
        assert_eq!(
            chunks[0],
            (TileCoord { x: 0, z: 0 }, 6, 6),
            "the chunk under the camera first"
        );
        let flat = Vec3::new(100.0, 0.0, 100.0);
        for k in &chunks {
            assert!(chunk_center(k.0, k.1, k.2).distance(flat) < 40.0 + 12.0);
        }
    }

    #[test]
    fn chunks_near_cross_tile_edges() {
        let chunks = chunks_near(Vec3::new(2.0, 0.0, 2.0), 30.0);
        assert!(chunks.iter().any(|k| k.0 == TileCoord { x: -1, z: -1 }));
    }

    #[test]
    fn kinds_match_the_mesh_order() {
        assert_eq!(CoverKind::Grass as usize, 0);
        assert_eq!(CoverKind::Flower as usize, KIND_COUNT - 1);
    }
}
