//! The model library: every .glb/.gltf in `assets/models`, loaded as `MeshData`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use glam::{Mat4, Vec3};

use super::mesh::{MeshData, MeshVertex};

pub fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/models")
}

#[derive(Default)]
pub struct ModelLibrary {
    pub names: Vec<String>,
    pub meshes: Vec<MeshData>,
    by_name: HashMap<String, usize>,
}

impl ModelLibrary {
    /// Load every model file in a folder. A file that does not load is logged and skipped.
    pub fn load_dir(dir: &Path) -> anyhow::Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "glb" || e == "gltf"))
            .collect();
        paths.sort(); // the same order every run
        let mut library = Self::default();
        for path in paths {
            match load_model(&path) {
                Ok(mesh) => {
                    let name = path.file_stem().unwrap().to_string_lossy().into_owned();
                    log::info!("model {name}: {} triangles", mesh.triangle_count());
                    library.add(name, mesh);
                }
                Err(e) => log::error!("{}: {e:#}", path.display()),
            }
        }
        Ok(library)
    }

    pub fn add(&mut self, name: String, mesh: MeshData) {
        self.by_name.insert(name.clone(), self.names.len());
        self.names.push(name);
        self.meshes.push(mesh);
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }
}

pub fn load_model(path: &Path) -> anyhow::Result<MeshData> {
    let (document, buffers, _images) = gltf::import(path)?;
    model_from_gltf(&document, &buffers)
}

/// Load a .glb from memory (tests use this).
pub fn load_model_from_slice(bytes: &[u8]) -> anyhow::Result<MeshData> {
    let (document, buffers, _images) = gltf::import_slice(bytes)?;
    model_from_gltf(&document, &buffers)
}

/// Flatten the default scene into one mesh: every primitive of every node, moved by the node's
/// transform, with its material's base colour baked into the vertex colour.
fn model_from_gltf(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> anyhow::Result<MeshData> {
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .context("the file has no scene")?;
    let mut out = MeshData::default();
    for node in scene.nodes() {
        add_node(&node, Mat4::IDENTITY, buffers, &mut out)?;
    }
    anyhow::ensure!(!out.indices.is_empty(), "the file has no triangles");
    Ok(out)
}

/// Add a node and its children. glTF nodes form a tree; each one's transform is relative to its
/// parent, so multiply down the tree.
fn add_node(
    node: &gltf::Node,
    parent: Mat4,
    buffers: &[gltf::buffer::Data],
    out: &mut MeshData,
) -> anyhow::Result<()> {
    let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue; // lines and points are not for us
            }
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
            let positions: Vec<[f32; 3]> =
                reader.read_positions().context("no POSITION")?.collect();
            let base_color = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_factor();
            let colors: Vec<[f32; 3]> = match reader.read_colors(0) {
                Some(c) => c.into_rgb_f32().collect(),
                None => vec![[1.0; 3]; positions.len()],
            };
            let indices: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(n) => n.collect(),
                None => flat_normals(&positions, &indices),
            };
            let mut part = MeshData {
                vertices: (0..positions.len())
                    .map(|i| MeshVertex {
                        position: positions[i],
                        normal: normals[i],
                        color: std::array::from_fn(|k| colors[i][k] * base_color[k]),
                    })
                    .collect(),
                indices,
            };
            part.transform(transform);
            out.append(&part);
        }
    }
    for child in node.children() {
        add_node(&child, transform, buffers, out)?;
    }
    Ok(())
}

/// For files without normals: each vertex gets the normal of the last triangle that uses it.
fn flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    for tri in indices.chunks(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| Vec3::from(positions[i as usize]));
        let n = (b - a).cross(c - a).normalize_or_zero().to_array();
        for &i in tri {
            normals[i as usize] = n;
        }
    }
    normals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::{glb, shapes};

    #[test]
    fn written_models_load_back() {
        for (name, mesh) in shapes::all_models() {
            let bytes = glb::write_glb(&mesh);
            let loaded = load_model_from_slice(&bytes).unwrap_or_else(|e| panic!("{name}: {e:#}"));
            assert_eq!(loaded.triangle_count(), mesh.triangle_count(), "{name}");
            // Same set of colours (vertex colours became materials and back).
            let colors = |m: &MeshData| {
                let mut c: Vec<[u32; 3]> = m
                    .vertices
                    .iter()
                    .map(|v| v.color.map(f32::to_bits))
                    .collect();
                c.sort();
                c.dedup();
                c
            };
            assert_eq!(colors(&loaded), colors(&mesh), "{name}");
        }
    }

    #[test]
    fn the_assets_folder_loads() {
        let library = ModelLibrary::load_dir(&models_dir()).unwrap();
        for name in ["tree_pine", "tree_round", "rock", "bush"] {
            assert!(
                library.index_of(name).is_some(),
                "{name} missing: run `cargo run --bin make_assets`"
            );
        }
    }
}
