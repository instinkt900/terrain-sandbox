//! Draws terrain tiles, one draw call per visible chunk.

use std::collections::HashMap;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::layers::ChunkLayers;
use super::lod::{self, LOD_LEVELS};
use super::mesh::{self, TerrainVertex};
use super::textures;
use super::tile::TerrainTile;
use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::math::{Aabb, Frustum};
use crate::shader;
use crate::shadow::SHADOW_FORMAT;
use crate::world::TileCoord;
use crate::world::consts::{CHUNKS_PER_TILE, VERTEX_SPACING, WEIGHT_RES};
use crate::world::tiles::TileMap;

const SHADER: &str = "terrain.wgsl";

/// The weight maps of all chunks in a tile, side by side in one texture.
const ATLAS_SIZE: u32 = (CHUNKS_PER_TILE * WEIGHT_RES) as u32;

/// Per-tile values for the shader. Must match `struct Tile` in terrain.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct TileUniform {
    /// xyz = tile corner minus camera position: where the tile is, relative to the camera.
    offset: [f32; 4],
    /// xz = tile corner in world space.
    origin: [f32; 4],
    /// Zone id of each chunk, four per u32 (one byte each), for the zone overlay.
    zones: [[u32; 4]; 16],
}

/// Pack 256 zone ids, one byte each, into the uniform's 16 × vec4<u32>.
fn pack_zones(zones: &[u8]) -> [[u32; 4]; 16] {
    let mut out = [[0u32; 4]; 16];
    for (i, &zone) in zones.iter().enumerate().take(256) {
        out[i / 16][(i / 4) % 4] |= (zone as u32) << ((i % 4) * 8);
    }
    out
}

/// What `TerrainPass::draw` did.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawStats {
    pub chunks_drawn: usize,
    pub chunks_total: usize,
    pub chunks_per_lod: [usize; LOD_LEVELS],
    pub triangles: usize,
}

/// The GPU side of one chunk.
struct ChunkMesh {
    vertex_buffer: wgpu::Buffer,
    /// In tile space.
    bounds: Aabb,
    /// A chunk with holes has its own index buffer (all LOD levels, minus the holes).
    /// Chunks without holes use the shared one.
    holes: Option<(wgpu::Buffer, [std::ops::Range<u32>; LOD_LEVELS])>,
}

/// The index buffer for a chunk with holes, or `None` if it has none.
fn hole_indices(
    device: &wgpu::Device,
    holes: u64,
) -> Option<(wgpu::Buffer, [std::ops::Range<u32>; LOD_LEVELS])> {
    if holes == 0 {
        return None;
    }
    let (indices, ranges) = lod::all_lod_indices_with_holes(holes);
    // wgpu cannot bind an empty buffer: keep one (unused) index for a chunk that is all hole.
    let contents: Vec<u32> = if indices.is_empty() { vec![0] } else { indices };
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("chunk indices with holes"),
        contents: bytemuck::cast_slice(&contents),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some((buffer, ranges))
}

/// The GPU side of one tile.
struct TileGpu {
    /// World position of the tile's corner.
    origin: Vec3,
    chunks: Vec<ChunkMesh>,
    /// Bind group 1: ground textures, weight atlas, chunk layer ids, tile uniform.
    material: wgpu::BindGroup,
    weight_atlas: wgpu::Texture,
    chunk_layer_buffer: wgpu::Buffer,
    tile_buffer: wgpu::Buffer,
    zones: [[u32; 4]; 16],
}

pub struct TerrainPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    /// Depth only, from the sun: draws into the shadow map.
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    /// Every chunk has the same grid, so all chunks share one index buffer.
    /// It holds every LOD level, one after the other.
    index_buffer: wgpu::Buffer,
    lod_ranges: [std::ops::Range<u32>; LOD_LEVELS],
    material_layout: wgpu::BindGroupLayout,
    ground_view: wgpu::TextureView,
    ground_sampler: wgpu::Sampler,
    weight_sampler: wgpu::Sampler,
    tiles: HashMap<TileCoord, TileGpu>,
}

impl TerrainPass {
    /// `shadow_globals_layout`: the globals without the shadow map, for the shadow pass.
    pub fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        shadow_globals_layout: &wgpu::BindGroupLayout,
    ) -> anyhow::Result<Self> {
        let device = &gpu.device;
        let material_layout = Self::material_layout(device);
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain shadow layout"),
            bind_group_layouts: &[Some(shadow_globals_layout), Some(&material_layout)],
            ..Default::default()
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain layout"),
            bind_group_layouts: &[Some(globals_layout), Some(&material_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);
        let shadow_pipeline = Self::build_shadow_pipeline(device, &shadow_layout, &source);

        let (indices, lod_ranges) = lod::all_lod_indices();
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("chunk indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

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

        Ok(Self {
            pipeline,
            pipeline_layout,
            shadow_pipeline,
            shadow_layout,
            target_format,
            index_buffer,
            lod_ranges,
            material_layout,
            ground_view: textures::create_ground_array(gpu),
            ground_sampler,
            weight_sampler,
            tiles: HashMap::new(),
        })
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
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain material layout"),
            entries: &[
                texture(0, wgpu::TextureViewDimension::D2Array),
                sampler(1),
                texture(2, wgpu::TextureViewDimension::D2),
                sampler(3),
                uniform(4, wgpu::ShaderStages::FRAGMENT),
                uniform(5, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        })
    }

    /// Make the GPU side of a tile that is in `tiles`. Replaces it if it exists.
    pub fn add_tile(&mut self, gpu: &Gpu, coord: TileCoord, tiles: &TileMap) {
        let device = &gpu.device;
        let tile = tiles.get(coord).expect("add_tile: tile is not loaded");

        let mut chunks = Vec::with_capacity(CHUNKS_PER_TILE * CHUNKS_PER_TILE);
        for cz in 0..CHUNKS_PER_TILE {
            for cx in 0..CHUNKS_PER_TILE {
                let (x0, z0) = TerrainTile::chunk_origin(cx, cz);
                let height = |x, z| tiles.vertex_height(coord, x, z);
                let mut vertices = mesh::chunk_vertices(height, VERTEX_SPACING, x0, z0);
                lod::add_skirts(&mut vertices);
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("chunk vertices"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                });
                chunks.push(ChunkMesh {
                    vertex_buffer,
                    bounds: tile.chunk_bounds(cx, cz),
                    holes: hole_indices(device, tile.holes[TerrainTile::chunk_index(cx, cz)]),
                });
            }
        }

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
        let tile_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile uniform"),
            size: std::mem::size_of::<TileUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atlas_view = weight_atlas.create_view(&Default::default());
        let material = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain material"),
            layout: &self.material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.ground_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.ground_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.weight_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: chunk_layer_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tile_buffer.as_entire_binding(),
                },
            ],
        });

        let (ox, oz) = coord.origin();
        let gpu_tile = TileGpu {
            origin: Vec3::new(ox, 0.0, oz),
            chunks,
            material,
            weight_atlas,
            chunk_layer_buffer,
            tile_buffer,
            zones: pack_zones(&tile.zones),
        };
        gpu_tile.upload_all_layers(&gpu.queue, tile);
        self.tiles.insert(coord, gpu_tile);
    }

    /// The tile's zone ids changed (zone painting): the next `prepare` uploads them.
    pub fn set_zones(&mut self, coord: TileCoord, zones: &[u8]) {
        if let Some(tile) = self.tiles.get_mut(&coord) {
            tile.zones = pack_zones(zones);
        }
    }

    pub fn remove_tile(&mut self, coord: TileCoord) {
        self.tiles.remove(&coord);
    }

    /// Rebuild one chunk's vertices and bounds, after heights changed.
    /// Rebuild one chunk's vertices, bounds and holes, after its heights or holes changed.
    pub fn update_chunk(
        &mut self,
        gpu: &Gpu,
        tiles: &TileMap,
        coord: TileCoord,
        cx: usize,
        cz: usize,
    ) {
        let (Some(gpu_tile), Some(tile)) = (self.tiles.get_mut(&coord), tiles.get(coord)) else {
            return;
        };
        let (x0, z0) = TerrainTile::chunk_origin(cx, cz);
        let height = |x, z| tiles.vertex_height(coord, x, z);
        let mut vertices = mesh::chunk_vertices(height, VERTEX_SPACING, x0, z0);
        lod::add_skirts(&mut vertices);
        let index = TerrainTile::chunk_index(cx, cz);
        let chunk = &mut gpu_tile.chunks[index];
        gpu.queue
            .write_buffer(&chunk.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        chunk.bounds = tile.chunk_bounds(cx, cz);
        chunk.holes = hole_indices(&gpu.device, tile.holes[index]);
    }

    /// Send one chunk's layer ids and weight map to the GPU.
    pub fn upload_layers(
        &self,
        queue: &wgpu::Queue,
        coord: TileCoord,
        cx: usize,
        cz: usize,
        layers: &ChunkLayers,
    ) {
        if let Some(gpu_tile) = self.tiles.get(&coord) {
            gpu_tile.upload_layers(queue, cx, cz, layers);
        }
    }

    /// Write each tile's position relative to the camera. Call once per frame, before `draw`.
    pub fn prepare(&self, queue: &wgpu::Queue, camera_pos: Vec3) {
        for tile in self.tiles.values() {
            let uniform = TileUniform {
                offset: (tile.origin - camera_pos).extend(0.0).to_array(),
                origin: tile.origin.extend(0.0).to_array(),
                zones: tile.zones,
            };
            queue.write_buffer(&tile.tile_buffer, 0, bytemuck::bytes_of(&uniform));
        }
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

    fn build_shadow_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        source: &str,
    ) -> wgpu::RenderPipeline {
        let shader = shader::create_module(device, SHADER, source);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain shadow pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(TerrainVertex::layout())],
                compilation_options: Default::default(),
            },
            fragment: None,
            // Both sides cast shadows: the terrain is a sheet, not a closed shape.
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                // An ordinary projection: nearer the sun is a smaller depth.
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                // Push the stored depth a little away from the sun, more on steep slopes:
                // together with the normal offset, this stops surfaces shadowing themselves.
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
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
        self.shadow_pipeline = Self::build_shadow_pipeline(device, &self.shadow_layout, &source);
        Ok(())
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Draw the chunks inside the frustum (world space), each at the LOD for its distance
    /// from the camera. Expects bind group 0 (globals) to be set already.
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frustum: &Frustum,
        camera_pos: Vec3,
    ) -> DrawStats {
        pass.set_pipeline(&self.pipeline);
        let mut stats = DrawStats::default();
        for tile in self.tiles.values() {
            pass.set_bind_group(1, &tile.material, &[]);
            for (index, chunk) in tile.chunks.iter().enumerate() {
                stats.chunks_total += 1;
                let world_bounds = Aabb::new(
                    chunk.bounds.min + tile.origin,
                    chunk.bounds.max + tile.origin,
                );
                if !frustum.intersects(&world_bounds) {
                    continue;
                }
                let level = lod::select_lod(world_bounds.center().distance(camera_pos));
                let range = self.bind_indices(pass, chunk, level);
                pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
                stats.triangles += (range.end - range.start) as usize / 3;
                // One instance, numbered with the chunk index: the shader reads it as
                // @builtin(instance_index) to find the chunk's layers.
                let i = index as u32;
                pass.draw_indexed(range, 0, i..i + 1);
                stats.chunks_drawn += 1;
                stats.chunks_per_lod[level] += 1;
            }
        }
        stats
    }
}

impl TerrainPass {
    /// Draw the chunks within `radius` of the camera into the shadow map.
    /// Bind group 0 must be the globals *without* the shadow map.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, camera_pos: Vec3, radius: f32) {
        pass.set_pipeline(&self.shadow_pipeline);
        for tile in self.tiles.values() {
            pass.set_bind_group(1, &tile.material, &[]);
            for chunk in &tile.chunks {
                let center = (chunk.bounds.min + chunk.bounds.max) * 0.5 + tile.origin;
                let distance =
                    Vec3::new(center.x - camera_pos.x, 0.0, center.z - camera_pos.z).length();
                // A chunk is 16 m: its centre can be 11.3 m from a corner that is in range.
                if distance > radius * std::f32::consts::SQRT_2 + 12.0 {
                    continue;
                }
                // The same level of detail as the main pass, so the shadows fit the ground.
                let level = lod::select_lod(center.distance(camera_pos));
                let range = self.bind_indices(pass, chunk, level);
                pass.set_vertex_buffer(0, chunk.vertex_buffer.slice(..));
                pass.draw_indexed(range, 0, 0..1);
            }
        }
    }
}

impl TerrainPass {
    /// Bind the chunk's index buffer (its own if it has holes, else the shared one), and return
    /// the range of the LOD level to draw.
    fn bind_indices(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        chunk: &ChunkMesh,
        level: usize,
    ) -> std::ops::Range<u32> {
        match &chunk.holes {
            Some((buffer, ranges)) => {
                pass.set_index_buffer(buffer.slice(..), wgpu::IndexFormat::Uint32);
                ranges[level].clone()
            }
            None => {
                pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                self.lod_ranges[level].clone()
            }
        }
    }
}

impl TileGpu {
    /// Upload every chunk's layers in two writes: one for the ids, one for the whole atlas.
    /// (256 small `write_texture` calls per tile are much slower than one big one.)
    fn upload_all_layers(&self, queue: &wgpu::Queue, tile: &TerrainTile) {
        let ids: Vec<[u32; 4]> = tile
            .layers
            .iter()
            .map(|l| l.ids.map(|id| id as u32))
            .collect();
        queue.write_buffer(&self.chunk_layer_buffer, 0, bytemuck::cast_slice(&ids));

        // Lay the 64×64 weight maps side by side, as they sit in the atlas.
        let atlas = ATLAS_SIZE as usize;
        let mut texels = vec![[0u8; 4]; atlas * atlas];
        for (index, layers) in tile.layers.iter().enumerate() {
            let (cx, cz) = TerrainTile::chunk_coords(index);
            for row in 0..WEIGHT_RES {
                let src = &layers.weights[row * WEIGHT_RES..(row + 1) * WEIGHT_RES];
                let start = (cz * WEIGHT_RES + row) * atlas + cx * WEIGHT_RES;
                texels[start..start + WEIGHT_RES].copy_from_slice(src);
            }
        }
        queue.write_texture(
            self.weight_atlas.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * ATLAS_SIZE),
                rows_per_image: Some(ATLAS_SIZE),
            },
            self.weight_atlas.size(),
        );
    }

    fn upload_layers(&self, queue: &wgpu::Queue, cx: usize, cz: usize, layers: &ChunkLayers) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_pack_four_per_word() {
        let mut zones = vec![0u8; 256];
        zones[0] = 1;
        zones[5] = 2;
        zones[255] = 7;
        let packed = pack_zones(&zones);
        assert_eq!(packed[0][0], 1);
        assert_eq!(packed[0][1], 2 << 8); // chunk 5: word 1, byte 1
        assert_eq!(packed[15][3], 7 << 24);
    }
}
