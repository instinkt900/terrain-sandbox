// Draw the weather particles: rain as thin streaks, snow as soft flakes.
#include "common.wgsl"

struct Particle {
    position: vec3<f32>,
    seed: f32,
};

struct Params {
    camera_box: vec4<f32>,
    step: vec4<f32>,
    wind: vec4<f32>,
};

@group(1) @binding(0) var<uniform> params: Params;
@group(1) @binding(1) var<storage, read> particles: array<Particle>;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) snow: u32,
    @location(2) fade: f32,
    @location(3) relative: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) corner: u32, @builtin(instance_index) i: u32) -> VertexOut {
    let p = particles[i];
    let box_size = params.camera_box.w;
    let half = box_size * 0.5;
    // The copy of this particle nearest to the camera (the box repeats in every direction).
    let d = p.position - params.camera_box.xyz + vec3<f32>(half);
    let center = d - box_size * floor(d / box_size) - vec3<f32>(half);

    let snow = f32(i) >= params.step.y;
    // Two triangles: corners (-1,-1) .. (1,1).
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[corner];
    let view = normalize(center);
    var right: vec3<f32>;
    var up: vec3<f32>;
    if snow {
        // Faces the camera: 4 cm across.
        right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), view)) * 0.04;
        up = cross(view, right);
    } else {
        // A streak along the fall direction, turned to face the camera: 2 cm × 50 cm.
        let fall = normalize(vec3<f32>(params.wind.x * 0.3, -9.0, params.wind.z * 0.3));
        right = normalize(cross(fall, view)) * 0.02;
        up = -fall * 0.25;
    }
    let position = center + right * c.x + up * c.y;

    var out: VertexOut;
    out.clip_position = globals.view_proj * vec4<f32>(position, 1.0);
    out.uv = c;
    out.snow = u32(snow);
    // Fade out towards the edge of the box, so particles do not pop in and out.
    out.fade = 1.0 - smoothstep(half * 0.6, half, length(center));
    out.relative = position;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Lit by the sky and the sun a little, so rain is dark at night.
    let light = globals.ambient_sky.rgb + globals.sun_color.rgb * 0.3;
    var color: vec3<f32>;
    var alpha: f32;
    if in.snow == 1u {
        color = vec3<f32>(1.0) * light * 1.5;
        alpha = 0.9 * (1.0 - smoothstep(0.4, 1.0, length(in.uv))); // round and soft
    } else {
        color = vec3<f32>(0.7, 0.75, 0.8) * light;
        alpha = 0.4 * (1.0 - abs(in.uv.x)); // soft sides
    }
    return vec4<f32>(apply_fog(color, in.relative), alpha * in.fade);
}
