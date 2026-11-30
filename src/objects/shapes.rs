//! Simple procedural models, so the tutorial needs no downloads.
//! `cargo run --bin make_assets` writes them to `assets/models/` as .glb files.

use std::f32::consts::TAU;

use glam::{Mat4, Vec3};

use super::mesh::{MeshData, MeshVertex};
use crate::terrain::noise;

fn vertex(p: Vec3, n: Vec3, color: Vec3) -> MeshVertex {
    MeshVertex {
        position: p.to_array(),
        normal: n.normalize().to_array(),
        color: color.to_array(),
    }
}

/// A cone (or a cylinder, if `top_radius` = `radius`) standing on y = 0, with flat shading
/// on the sides: each side face has its own vertices.
pub fn frustum(radius: f32, top_radius: f32, height: f32, sides: u32, color: Vec3) -> MeshData {
    let mut mesh = MeshData::default();
    let ring = |i: u32, r: f32, y: f32| {
        let a = i as f32 / sides as f32 * TAU;
        Vec3::new(a.cos() * r, y, -a.sin() * r)
    };
    for i in 0..sides {
        let (b0, b1) = (ring(i, radius, 0.0), ring(i + 1, radius, 0.0));
        let (t0, t1) = (ring(i, top_radius, height), ring(i + 1, top_radius, height));
        let n = (b1 - b0).cross(t0 - b0);
        let base = mesh.vertices.len() as u32;
        for p in [b0, b1, t1, t0] {
            mesh.vertices.push(vertex(p, n, color));
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    mesh
}

/// A sphere made by splitting an icosahedron's faces, pushed in and out by noise.
/// Flat shaded, so it looks faceted, like low-poly models.
pub fn lumpy_sphere(radius: f32, detail: u32, lumpiness: f32, seed: u32, color: Vec3) -> MeshData {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let mut points: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..detail {
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let mut mid = |i: usize, j: usize| {
                points.push(((points[i] + points[j]) * 0.5).normalize());
                points.len() - 1
            };
            let (ab, bc, ca) = (mid(a, b), mid(b, c), mid(c, a));
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    let shaped: Vec<Vec3> = points
        .iter()
        .map(|&p| {
            let bump = noise::fbm(p.x * 2.0 + p.y * 3.0, p.z * 2.0 - p.y, seed, 3);
            p * radius * (1.0 + bump * lumpiness)
        })
        .collect();
    let mut mesh = MeshData::default();
    for [a, b, c] in faces {
        let (pa, pb, pc) = (shaped[a], shaped[b], shaped[c]);
        let n = (pb - pa).cross(pc - pa);
        let base = mesh.vertices.len() as u32;
        for p in [pa, pb, pc] {
            mesh.vertices.push(vertex(p, n, color));
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    mesh
}

const BARK: Vec3 = Vec3::new(0.18, 0.10, 0.05);
const NEEDLES: Vec3 = Vec3::new(0.05, 0.16, 0.06);
const LEAVES: Vec3 = Vec3::new(0.10, 0.25, 0.05);
const STONE: Vec3 = Vec3::new(0.30, 0.29, 0.27);

/// The models `make_assets` writes, by name.
pub fn all_models() -> Vec<(&'static str, MeshData)> {
    vec![
        ("tree_pine", pine()),
        ("tree_round", round_tree()),
        ("rock", rock()),
        ("bush", bush()),
        ("cave_entrance", cave_entrance()),
    ]
}

/// Tunnel width (and height) in metres.
pub const CAVE_RADIUS: f32 = 3.0;
/// The tunnel floor: from the mouth at (0, 0, 0) down to (0, CAVE_DROP, -CAVE_LENGTH).
pub const CAVE_LENGTH: f32 = 24.0;
pub const CAVE_DROP: f32 = -8.0;

/// A cave entrance: a tunnel that slopes down into the ground, seen from inside, with rocks
/// around its mouth. Place it over a hole in the terrain, with the mouth facing +z (yaw 0).
/// The ground must be cut away above the part of the tunnel that is near the surface: 6 m wide
/// and 14 m long, from the mouth back into the tunnel. Hole cells are 2 m, on even metres, so put
/// the cave's centre on an odd metre (x = 99, say): then the tunnel walls are on cell edges and
/// three hole cells fit the tunnel exactly. A hole outside the tunnel is a pit with no floor.
pub fn cave_entrance() -> MeshData {
    let mut mesh = MeshData::default();
    let (rings, arc) = (12, 10);
    let floor_at = |t: f32| Vec3::new(0.0, CAVE_DROP * t, -CAVE_LENGTH * t);
    // Ring `i`, point `j`: j = 0..=arc goes round the half circle from the right floor edge,
    // over the top, to the left floor edge.
    let ring_point = |i: usize, j: usize| {
        let a = j as f32 / arc as f32 * std::f32::consts::PI;
        floor_at(i as f32 / rings as f32) + Vec3::new(a.cos(), a.sin(), 0.0) * CAVE_RADIUS
    };
    let wall = Vec3::new(0.16, 0.15, 0.14);
    let ground = Vec3::new(0.22, 0.16, 0.10);
    let mut quad = |p: [Vec3; 4], color: Vec3| {
        // Corners counter-clockwise as seen from where the normal points.
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        let base = mesh.vertices.len() as u32;
        for v in p {
            mesh.vertices.push(vertex(v, n, color));
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    for i in 0..rings {
        // The arched walls and roof, facing in.
        for j in 0..arc {
            quad(
                [
                    ring_point(i, j),
                    ring_point(i, j + 1),
                    ring_point(i + 1, j + 1),
                    ring_point(i + 1, j),
                ],
                wall,
            );
        }
        // The floor, facing up.
        let (a, b) = (
            floor_at(i as f32 / rings as f32),
            floor_at((i + 1) as f32 / rings as f32),
        );
        let side = Vec3::X * CAVE_RADIUS;
        quad([a + side, b + side, b - side, a - side], ground);
    }
    // A wall at the far end, facing back up the tunnel: a fan of triangles from the floor middle.
    let end = floor_at(1.0);
    for j in 0..arc {
        let (p, q) = (ring_point(rings, j), ring_point(rings, j + 1));
        let n = (p - end).cross(q - end);
        let base = mesh.vertices.len() as u32;
        for v in [end, p, q] {
            mesh.vertices.push(vertex(v, n, wall));
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    // Rocks around the mouth.
    for k in 0..7 {
        let a = k as f32 / 6.0 * std::f32::consts::PI;
        let mut rock = lumpy_sphere(1.1, 1, 0.35, 40 + k, STONE);
        let at = Vec3::new(
            a.cos() * (CAVE_RADIUS + 0.8),
            a.sin() * (CAVE_RADIUS + 0.4),
            0.5,
        );
        rock.transform(Mat4::from_translation(at));
        mesh.append(&rock);
    }
    mesh
}

pub fn pine() -> MeshData {
    let mut tree = frustum(0.25, 0.15, 2.0, 7, BARK);
    for (i, (r, h, y)) in [(2.2, 3.0, 1.5), (1.7, 2.6, 3.2), (1.1, 2.2, 4.8)]
        .into_iter()
        .enumerate()
    {
        let mut layer = frustum(r, 0.0, h, 8, NEEDLES);
        layer.transform(Mat4::from_rotation_translation(
            glam::Quat::from_rotation_y(i as f32 * 0.4),
            Vec3::new(0.0, y, 0.0),
        ));
        tree.append(&layer);
    }
    tree
}

pub fn round_tree() -> MeshData {
    let mut tree = frustum(0.3, 0.2, 3.0, 7, BARK);
    let mut crown = lumpy_sphere(2.2, 1, 0.25, 11, LEAVES);
    crown.transform(Mat4::from_translation(Vec3::new(0.0, 4.2, 0.0)));
    tree.append(&crown);
    tree
}

pub fn rock() -> MeshData {
    let mut rock = lumpy_sphere(1.0, 1, 0.35, 5, STONE);
    // Wider than tall, and sunk a little into the ground.
    rock.transform(Mat4::from_scale_rotation_translation(
        Vec3::new(1.3, 0.8, 1.0),
        glam::Quat::IDENTITY,
        Vec3::new(0.0, 0.3, 0.0),
    ));
    rock
}

pub fn bush() -> MeshData {
    let mut bush = lumpy_sphere(0.8, 1, 0.3, 21, LEAVES);
    bush.transform(Mat4::from_scale_rotation_translation(
        Vec3::new(1.0, 0.7, 1.0),
        glam::Quat::IDENTITY,
        Vec3::new(0.0, 0.4, 0.0),
    ));
    bush
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every triangle must face away from `inside(centroid)`, a point inside the shape.
    fn assert_faces_out(mesh: &MeshData, inside: impl Fn(Vec3) -> Vec3) {
        for tri in mesh.indices.chunks(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from(mesh.vertices[i as usize].position));
            let face_normal = (b - a).cross(c - a);
            let centroid = (a + b + c) / 3.0;
            assert!(
                face_normal.dot(centroid - inside(centroid)) > 0.0,
                "triangle {tri:?} faces in"
            );
        }
    }

    #[test]
    fn spheres_face_outward() {
        // Lumpy, but still around the origin.
        assert_faces_out(&lumpy_sphere(1.0, 2, 0.3, 7, Vec3::ONE), |_| Vec3::ZERO);
    }

    #[test]
    fn cones_face_outward() {
        // The point on the axis at the same height is inside.
        assert_faces_out(&frustum(1.0, 0.3, 2.0, 7, Vec3::ONE), |p| {
            Vec3::new(0.0, p.y, 0.0)
        });
    }

    #[test]
    fn cave_walls_face_into_the_tunnel() {
        let cave = cave_entrance();
        // Only the tunnel part (the rocks come after it): rings × (arc + floor) quads, then the
        // end wall's 10 triangles.
        let tunnel_triangles = 12 * (10 + 1) * 2 + 10;
        for tri in cave.indices[..tunnel_triangles * 3].chunks(3) {
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| Vec3::from(cave.vertices[i as usize].position));
            let normal = (b - a).cross(c - a);
            let centroid = (a + b + c) / 3.0;
            if centroid.z <= -CAVE_LENGTH + 1e-3 {
                assert!(normal.z > 0.0, "the end wall must face back up the tunnel");
                continue;
            }
            // The middle of the tunnel at this depth, a little above the floor.
            let t = (-centroid.z / CAVE_LENGTH).clamp(0.0, 1.0);
            let axis = Vec3::new(0.0, CAVE_DROP * t + 1.0, -CAVE_LENGTH * t);
            assert!(
                normal.dot(axis - centroid) > 0.0,
                "triangle at {centroid} faces out of the tunnel"
            );
        }
    }

    #[test]
    fn icosphere_detail_levels() {
        assert_eq!(lumpy_sphere(1.0, 0, 0.0, 1, Vec3::ONE).triangle_count(), 20);
        assert_eq!(lumpy_sphere(1.0, 1, 0.0, 1, Vec3::ONE).triangle_count(), 80);
    }
}
