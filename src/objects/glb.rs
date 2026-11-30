//! A minimal glTF binary (.glb) writer: enough for `make_assets` to save its models.
//!
//! A .glb file is a 12-byte header, then a JSON chunk (the scene description) and a BIN chunk
//! (the vertex and index data). We write one primitive per colour, each with a material that has
//! that colour as its base colour. Many low-poly model packs (Kenney's, for example) look like this.

use std::collections::BTreeMap;

use super::mesh::{MeshData, MeshVertex};

/// One primitive's data: vertices and indices of the triangles with one colour.
struct Part {
    color: [f32; 3],
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
}

/// Group triangles by the colour of their first vertex.
fn split_by_color(mesh: &MeshData) -> Vec<Part> {
    // BTreeMap keeps the parts in a fixed order, so the output does not change from run to run.
    let mut parts: BTreeMap<[u32; 3], Part> = BTreeMap::new();
    for tri in mesh.indices.chunks(3) {
        let color = mesh.vertices[tri[0] as usize].color;
        let part = parts
            .entry(color.map(f32::to_bits))
            .or_insert_with(|| Part {
                color,
                vertices: Vec::new(),
                indices: Vec::new(),
            });
        for &i in tri {
            part.indices.push(part.vertices.len() as u32);
            part.vertices.push(mesh.vertices[i as usize]);
        }
    }
    parts.into_values().collect()
}

pub fn write_glb(mesh: &MeshData) -> Vec<u8> {
    let parts = split_by_color(mesh);
    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut accessors, mut primitives, mut materials) =
        (vec![], vec![], vec![], vec![]);

    for (i, part) in parts.iter().enumerate() {
        // Positions, normals and indices each get a buffer view and an accessor.
        let positions: Vec<[f32; 3]> = part.vertices.iter().map(|v| v.position).collect();
        let normals: Vec<[f32; 3]> = part.vertices.iter().map(|v| v.normal).collect();
        let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &positions {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let count = part.vertices.len();
        let mut add_view = |bytes: &[u8], target: u32| {
            views.push(format!(
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":{target}}}"#,
                bin.len(),
                bytes.len()
            ));
            bin.extend_from_slice(bytes);
            views.len() - 1
        };
        let pos_view = add_view(bytemuck::cast_slice(&positions), 34962); // ARRAY_BUFFER
        let normal_view = add_view(bytemuck::cast_slice(&normals), 34962);
        let index_view = add_view(bytemuck::cast_slice(&part.indices), 34963); // ELEMENT_ARRAY_BUFFER

        let base = accessors.len();
        // 5126 = FLOAT, 5125 = UNSIGNED_INT. POSITION must have min and max.
        accessors.push(format!(
            r#"{{"bufferView":{pos_view},"componentType":5126,"count":{count},"type":"VEC3","min":{min:?},"max":{max:?}}}"#
        ));
        accessors.push(format!(
            r#"{{"bufferView":{normal_view},"componentType":5126,"count":{count},"type":"VEC3"}}"#
        ));
        accessors.push(format!(
            r#"{{"bufferView":{index_view},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            part.indices.len()
        ));
        primitives.push(format!(
            r#"{{"attributes":{{"POSITION":{},"NORMAL":{}}},"indices":{},"material":{i}}}"#,
            base,
            base + 1,
            base + 2
        ));
        let [r, g, b] = part.color;
        materials.push(format!(
            r#"{{"pbrMetallicRoughness":{{"baseColorFactor":[{r},{g},{b},1.0],"metallicFactor":0.0,"roughnessFactor":1.0}}}}"#
        ));
    }

    let json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"terrain-sandbox"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{}]}}],"materials":[{}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        primitives.join(","),
        materials.join(","),
        bin.len(),
        views.join(","),
        accessors.join(",")
    );

    // Each chunk is padded to 4 bytes: JSON with spaces, BIN with zeros.
    let mut json = json.into_bytes();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes()); // version
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}
