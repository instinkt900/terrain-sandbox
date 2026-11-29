//! Texture layers: each chunk blends up to four ground textures with a painted weight map.

use crate::world::consts::{LAYERS_PER_CHUNK, WEIGHT_RES};

#[derive(Clone, Debug, PartialEq)]
pub struct ChunkLayers {
    /// Ground texture ids (indices into the texture array) for the four layers.
    pub ids: [u8; LAYERS_PER_CHUNK],
    /// `WEIGHT_RES × WEIGHT_RES` texels, row by row. Each texel has one weight per layer,
    /// and the four weights add up to 255.
    pub weights: Vec<[u8; LAYERS_PER_CHUNK]>,
}

impl ChunkLayers {
    /// All of layer 0.
    pub fn single(id: u8) -> Self {
        Self {
            ids: [id, id, id, id],
            weights: vec![[255, 0, 0, 0]; WEIGHT_RES * WEIGHT_RES],
        }
    }
}

/// Turn any four non-negative weights into bytes that add up to exactly 255.
pub fn normalize_weights(w: [f32; LAYERS_PER_CHUNK]) -> [u8; LAYERS_PER_CHUNK] {
    let total: f32 = w.iter().sum();
    if total <= 0.0 {
        return [255, 0, 0, 0];
    }
    let mut out = w.map(|v| (v / total * 255.0).round() as u8);
    // Rounding can make the sum 254 or 256. Put the difference on the biggest weight.
    let sum: i32 = out.iter().map(|&v| v as i32).sum();
    let biggest = (0..LAYERS_PER_CHUNK).max_by_key(|&i| out[i]).unwrap();
    out[biggest] = (out[biggest] as i32 + 255 - sum) as u8;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_always_add_up_to_255() {
        let cases = [
            [1.0, 1.0, 1.0, 0.0],
            [0.2, 0.3, 0.5, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [3.0, 3.0, 3.0, 3.0],
        ];
        for w in cases {
            let out = normalize_weights(w);
            assert_eq!(
                out.iter().map(|&v| v as u32).sum::<u32>(),
                255,
                "{w:?} -> {out:?}"
            );
        }
    }

    #[test]
    fn zero_weights_fall_back_to_layer_zero() {
        assert_eq!(normalize_weights([0.0; 4]), [255, 0, 0, 0]);
    }
}
