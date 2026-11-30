// The sky: one triangle that covers the screen, drawn where nothing else was drawn.
#include "common.wgsl"

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

// A triangle big enough to cover the screen, from the vertex number alone: no vertex buffer.
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VertexOut {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)); // (0,0), (2,0), (0,2)
    let ndc = uv * 2.0 - 1.0;
    var out: VertexOut;
    // Depth 0: "infinitely far" with reversed-Z. The depth test (GreaterEqual) keeps the sky
    // only where the depth buffer still holds the clear value 0.
    out.clip_position = vec4<f32>(ndc, 0.0, 1.0);
    out.ndc = ndc;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Back from the screen to a direction: a point on the near plane (depth 1), relative to the
    // camera, is the view ray's direction.
    let p = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(p.xyz / p.w);
    return vec4<f32>(sky_color(dir), 1.0);
}
