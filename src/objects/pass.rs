//! Draws placed objects with instancing: one draw call per model, however many copies.

use std::collections::HashMap;
use std::ops::Range;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::ObjectInstance;
use super::library::ModelLibrary;
use super::mesh::MeshVertex;
use crate::gpu::{DEPTH_FORMAT, Gpu};
use crate::math::{Aabb, Frustum};
use crate::shader;
use crate::shadow::SHADOW_FORMAT;
use crate::world::TileCoord;

const SHADER: &str = "objects.wgsl";
/// Objects start to fade out at this distance (metres) and are gone at `FADE_END`.
pub const FADE_START: f32 = 300.0;
pub const FADE_END: f32 = 380.0;

/// Per-instance data for the GPU. Must match the instance inputs in objects.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    /// xyz = position relative to the camera, w = yaw.
    offset_yaw: [f32; 4],
    /// x = scale, y = fade (1 = solid, 0 = gone).
    scale_fade: [f32; 4],
}

impl InstanceRaw {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4];
}

/// Where one model is in the shared buffers, and its bounding sphere.
struct GpuMesh {
    base_vertex: i32,
    indices: Range<u32>,
    center: Vec3,
    radius: f32,
}

/// An object ready to draw: model index and world position.
#[derive(Clone, Copy, Debug)]
struct Placed {
    mesh: usize,
    position: Vec3,
    yaw: f32,
    scale: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectStats {
    pub drawn: usize,
    pub total: usize,
    pub draw_calls: usize,
}

pub struct ObjectPass {
    pipeline: wgpu::RenderPipeline,
    pipeline_layout: wgpu::PipelineLayout,
    /// Depth only, from the sun: draws into the shadow map.
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_layout: wgpu::PipelineLayout,
    target_format: wgpu::TextureFormat,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    meshes: Vec<GpuMesh>,
    /// Model name -> mesh index.
    names: HashMap<String, usize>,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    tiles: HashMap<TileCoord, Vec<Placed>>,
    /// This frame's draws: (mesh, instance range).
    batches: Vec<(usize, Range<u32>)>,
}

impl ObjectPass {
    pub fn new(
        gpu: &Gpu,
        target_format: wgpu::TextureFormat,
        globals_layout: &wgpu::BindGroupLayout,
        shadow_globals_layout: &wgpu::BindGroupLayout,
        library: &ModelLibrary,
    ) -> anyhow::Result<Self> {
        let device = &gpu.device;
        // All models in one vertex buffer and one index buffer. Each draw says where its model is.
        let (mut vertices, mut indices, mut meshes) =
            (Vec::<MeshVertex>::new(), Vec::<u32>::new(), Vec::new());
        for mesh in &library.meshes {
            let (center, radius) = mesh.bounding_sphere();
            let start = indices.len() as u32;
            meshes.push(GpuMesh {
                base_vertex: vertices.len() as i32,
                indices: start..start + mesh.indices.len() as u32,
                center,
                radius,
            });
            vertices.extend_from_slice(&mesh.vertices);
            indices.extend_from_slice(&mesh.indices);
        }
        // wgpu does not allow empty buffers to be bound; keep one dummy vertex and index.
        if vertices.is_empty() {
            vertices.push(MeshVertex {
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                color: [0.0; 3],
            });
            indices.push(0);
        }
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("object vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("object indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("objects layout"),
            bind_group_layouts: &[Some(globals_layout)],
            ..Default::default()
        });
        let source = shader::load_wgsl(SHADER).map_err(anyhow::Error::msg)?;
        let pipeline = Self::build_pipeline(device, &pipeline_layout, target_format, &source);
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("objects shadow layout"),
            bind_group_layouts: &[Some(shadow_globals_layout)],
            ..Default::default()
        });
        let shadow_pipeline = Self::build_shadow_pipeline(device, &shadow_layout, &source);
        let instance_capacity = 1024;
        let names = library
            .names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();
        Ok(Self {
            pipeline,
            pipeline_layout,
            shadow_pipeline,
            shadow_layout,
            target_format,
            vertex_buffer,
            index_buffer,
            meshes,
            names,
            instance_buffer: Self::instance_buffer(device, instance_capacity),
            instance_capacity,
            tiles: HashMap::new(),
            batches: Vec::new(),
        })
    }

    fn instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object instances"),
            size: (capacity * std::mem::size_of::<InstanceRaw>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Set the objects of a tile. Positions in `objects` are in tile space.
    /// Objects with an unknown model name are skipped (and logged once per tile).
    pub fn set_tile(&mut self, coord: TileCoord, objects: &[ObjectInstance]) {
        let (ox, oz) = coord.origin();
        let mut missing = None;
        let placed = objects
            .iter()
            .filter_map(|o| {
                let Some(&mesh) = self.names.get(&o.model) else {
                    missing = Some(o.model.clone());
                    return None;
                };
                let [x, y, z] = o.position;
                Some(Placed {
                    mesh,
                    position: Vec3::new(ox + x, y, oz + z),
                    yaw: o.yaw,
                    scale: o.scale,
                })
            })
            .collect();
        if let Some(name) = missing {
            log::warn!("tile {coord:?}: no model called {name:?} in assets/models");
        }
        self.tiles.insert(coord, placed);
    }

    pub fn remove_tile(&mut self, coord: TileCoord) {
        self.tiles.remove(&coord);
    }

    /// Cull, fade and sort this frame's objects by model, and upload them as instances.
    /// Objects within `shadow_radius` are kept even when off screen: they can cast a shadow
    /// into view.
    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        camera_pos: Vec3,
        frustum: &Frustum,
        shadow_radius: f32,
    ) -> ObjectStats {
        let mut per_mesh: Vec<Vec<InstanceRaw>> = vec![Vec::new(); self.meshes.len()];
        let mut stats = ObjectStats::default();
        for placed in self.tiles.values().flatten() {
            stats.total += 1;
            let mesh = &self.meshes[placed.mesh];
            // The sphere's centre is close to the model's axis, so ignoring the yaw here is fine.
            let center = placed.position + mesh.center * placed.scale;
            let radius = mesh.radius * placed.scale;
            let distance = center.distance(camera_pos);
            if distance - radius > FADE_END {
                continue;
            }
            let bounds = Aabb::new(center - Vec3::splat(radius), center + Vec3::splat(radius));
            if !frustum.intersects(&bounds) && distance > shadow_radius * std::f32::consts::SQRT_2 {
                continue;
            }
            let fade = 1.0 - smoothstep(FADE_START, FADE_END, distance);
            per_mesh[placed.mesh].push(InstanceRaw {
                offset_yaw: (placed.position - camera_pos).extend(placed.yaw).to_array(),
                scale_fade: [placed.scale, fade, 0.0, 0.0],
            });
        }

        // One list, grouped by model, and the range of each group.
        self.batches.clear();
        let mut all = Vec::new();
        for (mesh, instances) in per_mesh.into_iter().enumerate() {
            if instances.is_empty() {
                continue;
            }
            let start = all.len() as u32;
            all.extend(instances);
            self.batches.push((mesh, start..all.len() as u32));
        }
        if all.len() > self.instance_capacity {
            // Grow to the next power of two, so this happens rarely.
            self.instance_capacity = all.len().next_power_of_two();
            self.instance_buffer = Self::instance_buffer(&gpu.device, self.instance_capacity);
        }
        gpu.queue
            .write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&all));
        stats.drawn = all.len();
        stats.draw_calls = self.batches.len();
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
            label: Some("objects pipeline"),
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
                    // Step once per instance, not per vertex.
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
            label: Some("objects shadow pipeline"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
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

    /// Draw this frame's objects into the shadow map. Bind group 0 must be the globals
    /// *without* the shadow map, and `prepare` must have run.
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with(pass, &self.shadow_pipeline);
    }

    /// Expects bind group 0 (globals) to be set already, and `prepare` to have run.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with(pass, &self.pipeline);
    }

    fn draw_with(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline) {
        if self.batches.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for (mesh, instances) in &self.batches {
            let mesh = &self.meshes[*mesh];
            pass.draw_indexed(mesh.indices.clone(), mesh.base_vertex, instances.clone());
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
