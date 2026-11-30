// HDR to screen: exposure, then a filmic curve that rolls off bright colours instead of clipping.
#include "common.wgsl"

@group(1) @binding(0) var hdr: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// ACES filmic curve, Krzysztof Narkowicz's fit. Input and output are linear.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(hdr, vec2<i32>(pixel.xy), 0).rgb;
    // The output target is sRGB: the GPU encodes the linear result when it writes.
    return vec4<f32>(aces(color * globals.exposure.x), 1.0);
}
