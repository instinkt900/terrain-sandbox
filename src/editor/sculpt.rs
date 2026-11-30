//! Height brushes: raise, lower, smooth and flatten.

use glam::Vec3;

use crate::terrain::heightmap::Heightmap;
use crate::world::consts::{CHUNK_CELLS, CHUNKS_PER_TILE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SculptTool {
    Raise,
    Lower,
    Smooth,
    Flatten,
}

impl SculptTool {
    pub const ALL: [SculptTool; 4] = [Self::Raise, Self::Lower, Self::Smooth, Self::Flatten];

    pub fn name(self) -> &'static str {
        match self {
            Self::Raise => "Raise",
            Self::Lower => "Lower",
            Self::Smooth => "Smooth",
            Self::Flatten => "Flatten",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Brush {
    /// Metres.
    pub radius: f32,
    /// How fast the tool works at the brush centre. For raise/lower: metres per second.
    pub strength: f32,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            radius: 12.0,
            strength: 6.0,
        }
    }
}

/// 1 at the brush centre, falling smoothly to 0 at the edge.
pub fn falloff(distance: f32, radius: f32) -> f32 {
    let t = (1.0 - distance / radius).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A rectangle of height vertices, inclusive at both ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexRect {
    pub x0: usize,
    pub z0: usize,
    pub x1: usize,
    pub z1: usize,
}

impl VertexRect {
    /// The smallest rectangle that holds both.
    pub fn union(self, other: VertexRect) -> VertexRect {
        VertexRect {
            x0: self.x0.min(other.x0),
            z0: self.z0.min(other.z0),
            x1: self.x1.max(other.x1),
            z1: self.z1.max(other.z1),
        }
    }

    /// Every chunk whose mesh uses one of these vertices, or a neighbour of one.
    /// Neighbours count too, because a vertex's normal comes from its neighbours' heights.
    pub fn touched_chunks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let last_chunk = CHUNKS_PER_TILE - 1;
        // A vertex on a chunk edge belongs to the chunks on both sides.
        let first = |v: usize| v.saturating_sub(2) / CHUNK_CELLS;
        let last = |v: usize| ((v + 1) / CHUNK_CELLS).min(last_chunk);
        let (cx0, cx1, cz0, cz1) = (first(self.x0), last(self.x1), first(self.z0), last(self.z1));
        (cz0..=cz1).flat_map(move |cz| (cx0..=cx1).map(move |cx| (cx, cz)))
    }
}

/// Apply a tool for one frame of `dt` seconds around `center` (heightmap space).
/// Returns the vertices that changed, or `None` if the brush missed the map.
pub fn sculpt(
    map: &mut Heightmap,
    tool: SculptTool,
    brush: &Brush,
    center: Vec3,
    flatten_height: f32,
    dt: f32,
) -> Option<VertexRect> {
    let rect = brush_rect(map, center, brush.radius)?;
    // Smoothing reads the neighbours, so read from a copy: the result must not depend on
    // the order we visit the vertices in.
    let before = (tool == SculptTool::Smooth).then(|| map.clone());

    for z in rect.z0..=rect.z1 {
        for x in rect.x0..=rect.x1 {
            let (wx, wz) = (x as f32 * map.spacing, z as f32 * map.spacing);
            let distance = Vec3::new(wx - center.x, 0.0, wz - center.z).length();
            let weight = falloff(distance, brush.radius);
            if weight <= 0.0 {
                continue;
            }
            let (xi, zi) = (x as isize, z as isize);
            let h = map.get(xi, zi);
            // How far to move this frame, 0..1, for the tools that move towards a target.
            let amount = (weight * brush.strength * dt * 0.5).min(1.0);
            let new_h = match tool {
                SculptTool::Raise => h + brush.strength * weight * dt,
                SculptTool::Lower => h - brush.strength * weight * dt,
                SculptTool::Smooth => {
                    let m = before.as_ref().unwrap();
                    let avg = (m.get(xi - 1, zi)
                        + m.get(xi + 1, zi)
                        + m.get(xi, zi - 1)
                        + m.get(xi, zi + 1))
                        * 0.25;
                    h + (avg - h) * amount
                }
                SculptTool::Flatten => h + (flatten_height - h) * amount,
            };
            map.set(x, z, new_h);
        }
    }
    Some(rect)
}

/// The vertices inside the brush's square, clamped to the map. `None` if outside the map.
fn brush_rect(map: &Heightmap, center: Vec3, radius: f32) -> Option<VertexRect> {
    let max = (map.size - 1) as f32;
    let to_vertex = |v: f32| v / map.spacing;
    let (x0, x1) = (
        to_vertex(center.x - radius).ceil(),
        to_vertex(center.x + radius).floor(),
    );
    let (z0, z1) = (
        to_vertex(center.z - radius).ceil(),
        to_vertex(center.z + radius).floor(),
    );
    if x1 < 0.0 || z1 < 0.0 || x0 > max || z0 > max {
        return None;
    }
    let clamp = |v: f32| v.clamp(0.0, max) as usize;
    Some(VertexRect {
        x0: clamp(x0),
        z0: clamp(z0),
        x1: clamp(x1),
        z1: clamp(z1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brush() -> Brush {
        Brush {
            radius: 5.0,
            strength: 2.0,
        }
    }

    #[test]
    fn falloff_shape() {
        assert_eq!(falloff(0.0, 5.0), 1.0);
        assert_eq!(falloff(5.0, 5.0), 0.0);
        assert_eq!(falloff(9.0, 5.0), 0.0);
        assert!(falloff(1.0, 5.0) > falloff(3.0, 5.0));
    }

    #[test]
    fn raise_lifts_the_centre_most() {
        let mut map = Heightmap::flat(33, 1.0);
        let rect = sculpt(
            &mut map,
            SculptTool::Raise,
            &brush(),
            Vec3::new(16.0, 0.0, 16.0),
            0.0,
            0.5,
        );
        assert_eq!(
            rect,
            Some(VertexRect {
                x0: 11,
                z0: 11,
                x1: 21,
                z1: 21
            })
        );
        assert_eq!(map.get(16, 16), 1.0); // strength 2 m/s × 0.5 s × falloff 1
        assert!(map.get(18, 16) > 0.0 && map.get(18, 16) < 1.0);
        assert_eq!(map.get(22, 16), 0.0); // outside the radius
    }

    #[test]
    fn smooth_reduces_a_spike() {
        let mut map = Heightmap::flat(33, 1.0);
        map.set(16, 16, 10.0);
        sculpt(
            &mut map,
            SculptTool::Smooth,
            &brush(),
            Vec3::new(16.0, 0.0, 16.0),
            0.0,
            0.5,
        );
        assert!(map.get(16, 16) < 10.0);
        assert!(map.get(17, 16) > 0.0, "the spike spreads to its neighbours");
    }

    #[test]
    fn flatten_moves_towards_the_target() {
        let mut map = Heightmap::from_fn(33, 1.0, |x, _| x);
        for _ in 0..200 {
            sculpt(
                &mut map,
                SculptTool::Flatten,
                &brush(),
                Vec3::new(16.0, 0.0, 16.0),
                16.0,
                0.1,
            );
        }
        assert!((map.get(14, 16) - 16.0).abs() < 0.01, "{}", map.get(14, 16));
    }

    #[test]
    fn brush_outside_the_map_does_nothing() {
        let mut map = Heightmap::flat(33, 1.0);
        let rect = sculpt(
            &mut map,
            SculptTool::Raise,
            &brush(),
            Vec3::new(-50.0, 0.0, 10.0),
            0.0,
            1.0,
        );
        assert_eq!(rect, None);
    }

    #[test]
    fn touched_chunks_include_neighbours_across_edges() {
        // Vertex 16 is the edge between chunk 0 and chunk 1.
        let rect = VertexRect {
            x0: 16,
            z0: 5,
            x1: 16,
            z1: 5,
        };
        let chunks: Vec<_> = rect.touched_chunks().collect();
        assert_eq!(chunks, vec![(0, 0), (1, 0)]);
        // Vertex 17 is inside chunk 1, but its neighbour 16 is on chunk 0's edge:
        // chunk 0's normal at vertex 16 uses vertex 17's height.
        let rect = VertexRect {
            x0: 17,
            z0: 5,
            x1: 17,
            z1: 5,
        };
        let chunks: Vec<_> = rect.touched_chunks().collect();
        assert_eq!(chunks, vec![(0, 0), (1, 0)]);
        // Vertex 20 only affects chunk 1.
        let rect = VertexRect {
            x0: 20,
            z0: 5,
            x1: 20,
            z1: 5,
        };
        assert_eq!(rect.touched_chunks().collect::<Vec<_>>(), vec![(1, 0)]);
    }
}
