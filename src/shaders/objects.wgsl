// Placed objects: instanced meshes with vertex colours, sun lighting and a distance fade.

#include "common.wgsl"

struct VertexIn {
    // Per vertex: the model.
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // Per instance: where this copy is.
    @location(3) offset_yaw: vec4<f32>, // xyz = position relative to the camera, w = yaw
    @location(4) scale_fade: vec4<f32>, // x = scale, y = fade
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) fade: f32,
    @location(3) relative: vec3<f32>,
};

// Turn a vector around the Y axis. Positive angles turn left (counter-clockwise from above),
// like the camera's yaw.
fn rotate_y(v: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let yaw = in.offset_yaw.w;
    let relative = rotate_y(in.position * in.scale_fade.x, yaw) + in.offset_yaw.xyz;
    var out: VertexOut;
    out.clip_position = globals.view_proj * vec4<f32>(relative, 1.0);
    out.normal = rotate_y(in.normal, yaw);
    out.color = in.color;
    out.fade = in.scale_fade.y;
    out.relative = relative;
    return out;
}

// A 4×4 ordered-dither threshold for each pixel position: 16 levels between 0 and 1.
fn dither(pixel: vec2<f32>) -> f32 {
    let bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    let p = vec2<u32>(pixel) % vec2<u32>(4u);
    return (bayer[p.y * 4u + p.x] + 0.5) / 16.0;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Fade out far objects by dropping more and more pixels: no blending or sorting needed.
    if in.fade < dither(in.clip_position.xy) {
        discard;
    }
    let n = normalize(in.normal);
    let lit = shade(weathered(in.color, n), n, in.relative);
    return vec4<f32>(apply_fog(lit, in.relative), 1.0);
}

// Shadow pass: the same placement as vs_main, seen from the sun. Depth only.
@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    let relative = rotate_y(in.position * in.scale_fade.x, in.offset_yaw.w) + in.offset_yaw.xyz;
    return globals.shadow_view_proj * vec4<f32>(relative, 1.0);
}
