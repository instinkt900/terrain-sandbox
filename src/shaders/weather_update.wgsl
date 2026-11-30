// Move the weather particles: one thread per particle.

struct Particle {
    position: vec3<f32>, // world position, wrapped into [0, box) on each axis
    seed: f32,
};

struct Params {
    camera_box: vec4<f32>, // xyz = camera position wrapped into the box, w = box size
    step: vec4<f32>,       // x = dt, y = index of the first snow flake, z = time
    wind: vec4<f32>,       // xz = wind velocity, m/s
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&particles) {
        return; // the last workgroup can be partly empty
    }
    var p = particles[i];
    let time = params.step.z;
    let wind = vec3<f32>(params.wind.x, 0.0, params.wind.z);
    var velocity: vec3<f32>;
    if f32(i) >= params.step.y {
        // Snow: falls slowly and sways, each flake on its own rhythm.
        let sway = vec3<f32>(sin(time * 0.8 + p.seed * 40.0), 0.0, cos(time * 0.6 + p.seed * 27.0)) * 0.5;
        velocity = vec3<f32>(0.0, -1.2, 0.0) + sway + wind * 0.6;
    } else {
        // Rain: falls fast, a little slower or faster per drop, leaning with the wind.
        velocity = vec3<f32>(0.0, -9.0, 0.0) + wind * 0.3;
    }
    let box_size = params.camera_box.w;
    let moved = p.position + velocity * params.step.x;
    // Keep it inside [0, box): a drop that falls out of the bottom comes back at the top.
    p.position = moved - box_size * floor(moved / box_size);
    particles[i] = p;
}
