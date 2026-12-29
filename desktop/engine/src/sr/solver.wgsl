struct Params {
    size: vec4<u32>,
    kernel_info: vec4<u32>,
    regularization: vec4<f32>,
    step: vec4<f32>,
    kernel: array<vec4<f32>, 6>,
    camera: array<vec4<f32>, 3>,
}

struct Observation {
    base: u32,
    flags: u32,
    fx: f32,
    fy: f32,
    value: f32,
    weight: f32,
    threshold: f32,
    source: u32,
}

struct Entry {
    sample_index: u32,
    weight: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> obs: array<Observation>;
@group(0) @binding(4) var<storage, read> rows: array<u32>;
@group(0) @binding(5) var<storage, read> entries: array<Entry>;
@group(0) @binding(6) var<storage, read> diagonal: array<f32>;
@group(0) @binding(7) var<storage, read> envelope: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> gradient: array<f32>;

fn index(gid: vec3<u32>) -> u32 {
    return gid.x + gid.y * 32768u;
}

fn convolve(i: u32, horizontal: bool, adjoint: bool) {
    let stride = p.size.x * 3u;
    if i >= stride * p.size.y {
        return;
    }
    let coordinate = select(i / stride, (i % stride) / 3u, horizontal);
    let spacing = select(stride, 3u, horizontal);
    let axis_len = select(p.size.y, p.size.x, horizontal);
    let base = i - coordinate * spacing;
    let last = i32(axis_len) - 1;
    let pos = i32(coordinate);
    var sum = 0.0;
    for (var j = 0u; j < p.kernel_info.x; j += 1u) {
        let offset = i32(j) - i32(p.kernel_info.x / 2u);
        let weight = p.kernel[j / 4u][j % 4u];
        if !adjoint {
            let k = u32(clamp(pos + offset, 0, last));
            sum += weight * src[base + k * spacing];
        } else {
            let first = select(max(pos - offset, 0), 0, pos == 0);
            let end = select(min(pos - offset, last), last, pos == last);
            for (var k = first; k <= end; k += 1) {
                sum += weight * src[base + u32(k) * spacing];
            }
        }
    }
    dst[i] = sum;
}

@compute @workgroup_size(128)
fn blur_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    convolve(index(gid), true, false);
}

@compute @workgroup_size(128)
fn blur_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    convolve(index(gid), false, false);
}

@compute @workgroup_size(128)
fn adjoint_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    convolve(index(gid), true, true);
}

@compute @workgroup_size(128)
fn adjoint_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    convolve(index(gid), false, true);
}

@compute @workgroup_size(128)
fn measure(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = index(gid);
    if i >= p.size.z {
        return;
    }
    let s = obs[i];
    let w00 = (1.0 - s.fx) * (1.0 - s.fy);
    let w10 = s.fx * (1.0 - s.fy);
    let w01 = (1.0 - s.fx) * s.fy;
    let w11 = s.fx * s.fy;
    let base = s.base / 3u;
    let predicted = w00 * rgb(base) + w10 * rgb(base + 1u)
        + w01 * rgb(base + p.size.x) + w11 * rgb(base + p.size.x + 1u);
    let prediction = dot(p.camera[s.base % 3u].xyz, predicted);
    var r = prediction - s.value;
    if s.flags != 0u {
        r = min(r, 0.0);
    }
    if p.size.w != 0u {
        let z = r / s.threshold;
        r /= sqrt(1.0 + z * z);
    }
    dst[i] = r * s.weight;
}

@compute @workgroup_size(128)
fn backproject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = index(gid);
    if i >= p.size.x * p.size.y * 3u {
        return;
    }
    var sum = 0.0;
    for (var j = rows[i]; j < rows[i + 1u]; j += 1u) {
        let entry = entries[j];
        sum += entry.weight * src[entry.sample_index];
    }
    dst[i] = sum;
}

fn rgb(i: u32) -> vec3<f32> {
    let j = i * 3u;
    return vec3<f32>(src[j], src[j + 1u], src[j + 2u]);
}

const chroma_limit = 3.0;
const luma = vec3<f32>(0.2126, 0.7152, 0.0722);

fn guide(i: u32) -> vec3<f32> {
    let j = i * 3u;
    let c = vec3<f32>(envelope[j].z, envelope[j + 1u].z, envelope[j + 2u].z);
    return vec3<f32>(dot(luma, c), c.x - c.y, c.z - c.y);
}

fn luma_edges(i: u32) -> vec2<f32> {
    let here = dot(luma, rgb(i));
    var g = vec2<f32>(0.0);
    if i % p.size.x + 1u < p.size.x { g.x = dot(luma, rgb(i + 1u)) - here; }
    if i / p.size.x + 1u < p.size.y { g.y = dot(luma, rgb(i + p.size.x)) - here; }
    return g * pow(dot(g, g) + p.step.x * p.step.x, -0.6);
}

fn chroma_edge(i: u32, j: u32) -> vec2<f32> {
    let g = (guide(i) - guide(j)) / p.regularization.w;
    let d = rgb(i) - rgb(j);
    return vec2<f32>(d.x - d.y, d.z - d.y) / (1.0 + g.x * g.x + max(dot(g.yz, g.yz) - chroma_limit * chroma_limit, 0.0));
}

fn prior(i: u32) -> vec3<f32> {
    let w = p.size.x;
    let x = i % w;
    let y = i / w;
    let edges = luma_edges(i);
    var gy = -edges.x - edges.y;
    var chroma = vec2<f32>(0.0);
    if x > 0u {
        gy += luma_edges(i - 1u).x;
        chroma += chroma_edge(i, i - 1u);
    }
    if y > 0u {
        gy += luma_edges(i - w).y;
        chroma += chroma_edge(i, i - w);
    }
    if x + 1u < w { chroma += chroma_edge(i, i + 1u); }
    if y + 1u < p.size.y { chroma += chroma_edge(i, i + w); }
    var checker = vec3<f32>(0.0);
    for (var dy = 0u; dy <= min(y, 1u); dy += 1u) {
        for (var dx = 0u; dx <= min(x, 1u); dx += 1u) {
            let j = i - dx - dy * w;
            if j % w + 1u < w && j / w + 1u < p.size.y {
                let sign = select(-0.0625, 0.0625, (dx + dy) % 2u == 0u);
                checker += sign * (rgb(j) - rgb(j + 1u) - rgb(j + w) + rgb(j + w + 1u));
            }
        }
    }
    return p.regularization.x * luma * gy
        + p.regularization.y * vec3<f32>(chroma.x, -chroma.x - chroma.y, chroma.y)
        + p.regularization.z * checker;
}

@compute @workgroup_size(128)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = index(gid);
    if i >= p.size.x * p.size.y {
        return;
    }
    var g = vec3<f32>(0.0);
    if p.size.w != 0u {
        g = prior(i);
    }
    for (var k = 0u; k < 3u; k += 1u) {
        g += p.camera[k].xyz * gradient[i * 3u + k];
    }
    for (var c = 0u; c < 3u; c += 1u) {
        let j = i * 3u + c;
        let change = clamp(p.step.y * g[c] * diagonal[j], -p.step.z, p.step.z);
        let bound = envelope[j];
        dst[j] = clamp(src[j] - change, bound.x, bound.y);
    }
}
