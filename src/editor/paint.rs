//! The texture paint brush.

use std::collections::HashMap;

use glam::Vec2;

use super::sculpt::{Brush, falloff};
use crate::terrain::layers::{ChunkLayers, normalize_weights};
use crate::terrain::tile::TerrainTile;
use crate::world::consts::{CHUNK_SIZE, CHUNKS_PER_TILE, LAYERS_PER_CHUNK, WEIGHT_RES};

/// The layer slot of `layers` to paint ground texture `id` into.
/// If the chunk already has the texture, use that slot. Otherwise take the slot that is used least
/// in this chunk, and give its weight to the other layers. This is how the 4-textures-per-chunk
/// limit stays hidden: an unused or nearly unused layer is recycled.
pub fn slot_for(layers: &mut ChunkLayers, id: u8) -> usize {
    let usage = layer_usage(layers);
    if let Some(slot) = (0..LAYERS_PER_CHUNK).find(|&s| layers.ids[s] == id && usage[s] > 0) {
        return slot;
    }
    let slot = (0..LAYERS_PER_CHUNK).min_by_key(|&s| usage[s]).unwrap();
    if usage[slot] > 0 {
        // Recycle a layer that still shows a little: hand its weight to the other layers.
        for texel in &mut layers.weights {
            let mut w = texel.map(|v| v as f32);
            w[slot] = 0.0;
            *texel = normalize_weights(w);
        }
    }
    layers.ids[slot] = id;
    slot
}

/// Total weight of each layer over the whole chunk.
fn layer_usage(layers: &ChunkLayers) -> [u32; LAYERS_PER_CHUNK] {
    let mut usage = [0; LAYERS_PER_CHUNK];
    for texel in &layers.weights {
        for (total, &w) in usage.iter_mut().zip(texel) {
            *total += w as u32;
        }
    }
    usage
}

/// Paint ground texture `id` for one frame of `dt` seconds around `center` (tile space, x and z).
/// `before` collects a copy of each chunk the first time it is touched, for undo.
/// Returns the chunks that changed.
pub fn paint(
    tile: &mut TerrainTile,
    id: u8,
    brush: &Brush,
    center: Vec2,
    dt: f32,
    before: &mut HashMap<usize, ChunkLayers>,
) -> Vec<(usize, usize)> {
    let texel_size = CHUNK_SIZE / WEIGHT_RES as f32;
    // How far each texel moves towards the painted texture this frame, at the brush centre.
    let rate = brush.strength * 0.2 * dt;
    let mut changed = Vec::new();

    for cz in 0..CHUNKS_PER_TILE {
        for cx in 0..CHUNKS_PER_TILE {
            let origin = Vec2::new(cx as f32, cz as f32) * CHUNK_SIZE;
            // Skip chunks the brush circle does not reach.
            let nearest = center.clamp(origin, origin + CHUNK_SIZE);
            if nearest.distance(center) > brush.radius {
                continue;
            }
            let index = TerrainTile::chunk_index(cx, cz);
            let layers = &mut tile.layers[index];
            before.entry(index).or_insert_with(|| layers.clone());
            let slot = slot_for(layers, id);

            for tz in 0..WEIGHT_RES {
                for tx in 0..WEIGHT_RES {
                    let pos = origin + (Vec2::new(tx as f32, tz as f32) + 0.5) * texel_size;
                    let amount = falloff(pos.distance(center), brush.radius) * rate;
                    if amount <= 0.0 {
                        continue;
                    }
                    let texel = &mut layers.weights[tz * WEIGHT_RES + tx];
                    // Blend towards "only this layer": the other layers shrink in proportion.
                    let a = amount.min(1.0);
                    let mut w = texel.map(|v| v as f32 / 255.0 * (1.0 - a));
                    w[slot] += a;
                    *texel = normalize_weights(w);
                }
            }
            changed.push((cx, cz));
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::textures::{DIRT, GRASS, ROCK, SAND};

    #[test]
    fn existing_layer_is_reused() {
        let mut layers = ChunkLayers::single(GRASS);
        layers.ids = [GRASS, DIRT, ROCK, SAND];
        layers.weights[0] = [0, 255, 0, 0]; // a bit of dirt
        assert_eq!(slot_for(&mut layers, DIRT), 1);
    }

    #[test]
    fn new_texture_takes_the_least_used_slot() {
        let mut layers = ChunkLayers::single(GRASS);
        layers.ids = [GRASS, DIRT, ROCK, SAND];
        layers.weights[0] = [0, 200, 55, 0];
        layers.weights[1] = [100, 100, 0, 55];
        // Usage: grass 100 + rest, dirt 300, rock 55, sand 55: grass is everywhere else.
        // Rock and sand tie; the first one (rock, slot 2) is taken.
        let slot = slot_for(&mut layers, 4);
        assert_eq!(slot, 2);
        assert_eq!(layers.ids[2], 4);
        // Rock's weight went to the other layers.
        assert_eq!(layers.weights[0][2], 0);
        assert_eq!(
            layers.weights[0].iter().map(|&v| v as u32).sum::<u32>(),
            255
        );
    }

    #[test]
    fn painting_moves_weight_to_the_painted_texture() {
        let mut tile = TerrainTile::flat();
        let brush = Brush {
            radius: 4.0,
            strength: 5.0,
        };
        let mut before = HashMap::new();
        let changed = paint(
            &mut tile,
            ROCK,
            &brush,
            Vec2::new(8.0, 8.0),
            1.0,
            &mut before,
        );
        assert_eq!(changed, vec![(0, 0)]);
        assert_eq!(before.len(), 1);

        let layers = &tile.layers[0];
        let slot = layers.ids.iter().position(|&id| id == ROCK).unwrap();
        let centre = layers.weights[32 * WEIGHT_RES + 32];
        assert!(centre[slot] > 200, "rock at the centre: {centre:?}");
        let corner = layers.weights[0];
        assert_eq!(corner[slot], 0, "no rock outside the brush");
    }

    #[test]
    fn brush_on_a_chunk_edge_paints_both_chunks() {
        let mut tile = TerrainTile::flat();
        let brush = Brush {
            radius: 3.0,
            strength: 5.0,
        };
        let changed = paint(
            &mut tile,
            ROCK,
            &brush,
            Vec2::new(16.0, 8.0),
            1.0,
            &mut HashMap::new(),
        );
        assert_eq!(changed, vec![(0, 0), (1, 0)]);
    }
}
