use std::sync::{Mutex, OnceLock, mpsc};

use bytemuck::{Pod, Zeroable};
use wgpu::{Buffer, BufferUsages, Device, Queue, util::DeviceExt};

use crate::{Control, RgbImage, Stage};

use super::{Solver, model::{Bounds, Entry, Model, Observation}};

const GPU_MEMORY_LIMIT: u64 = 1_300_000_000;
const SOFTWARE_ADAPTER_MARKERS: &[&str] = &[
    "llvmpipe",
    "lavapipe",
    "softpipe",
    "swrast",
    "swiftshader",
    "mesa offscreen",
    "microsoft basic render driver",
];

pub(super) enum Failure {
    Cancelled,
    Unavailable(String),
}

pub(super) struct Context {
    pub name: String,
    device: Device,
    queue: Queue,
    pipelines: Pipelines,
    lock: Mutex<()>,
}

fn is_hardware_adapter(info: &wgpu::AdapterInfo) -> bool {
    if !matches!(
        info.device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    ) {
        return false;
    }
    let name = info.name.to_ascii_lowercase();
    let driver = info.driver.to_ascii_lowercase();
    !SOFTWARE_ADAPTER_MARKERS
        .iter()
        .any(|marker| name.contains(marker) || driver.contains(marker))
}

fn adapter_rank(info: &wgpu::AdapterInfo) -> (u8, u8) {
    let backend_rank = match info.backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0,
        _ => 1,
    };
    let type_rank = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        _ => 2,
    };
    (backend_rank, type_rank)
}

struct Pipelines {
    blur_x: wgpu::ComputePipeline,
    blur_y: wgpu::ComputePipeline,
    adjoint_x: wgpu::ComputePipeline,
    adjoint_y: wgpu::ComputePipeline,
    measure: wgpu::ComputePipeline,
    backproject: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Parameters {
    dims: [u32; 4],
    kernel_info: [u32; 4],
    regularization: [f32; 4],
    step: [f32; 4],
    kernel: [f32; 24],
    camera: [[f32; 4]; 3],
}

impl Context {
    pub fn get() -> Result<&'static Self, String> {
        static GPU: OnceLock<Result<Context, String>> = OnceLock::new();
        GPU.get_or_init(|| {
            std::panic::catch_unwind(Context::open).unwrap_or_else(|_| Err("wgpu adapter initialization failed".into()))
        }).as_ref().map_err(Clone::clone)
    }

    fn open() -> Result<Self, String> {
        let descriptor = wgpu::InstanceDescriptor::from_env_or_default();
        let instance = wgpu::Instance::new(&descriptor);
        let mut candidates: Vec<_> = instance
            .enumerate_adapters(descriptor.backends)
            .into_iter()
            .filter_map(|adapter| {
                let info = adapter.get_info();
                is_hardware_adapter(&info).then_some((adapter_rank(&info), adapter, info))
            })
            .collect();
        candidates.sort_by_key(|(rank, _, _)| *rank);
        let mut last_error = None;
        for (_, adapter, info) in candidates {
            match Self::open_adapter(adapter, info) {
                Ok(context) => return Ok(context),
                Err(error) => last_error = Some(error),
            }
        }
        Err(last_error.unwrap_or_else(|| "no compatible hardware wgpu adapter".to_owned()))
    }

    fn open_adapter(adapter: wgpu::Adapter, info: wgpu::AdapterInfo) -> Result<Self, String> {
        let limits = adapter.limits();
        if limits.max_compute_workgroup_size_x < 128 || limits.max_storage_buffers_per_shader_stage < 5 {
            return Err("adapter cannot run the SR compute shaders".into());
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("raw-sr-engine"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
        }, None)).map_err(|error| error.to_string())?;
        push_scopes(&device);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Raw SR forward, adjoint and update"),
            source: wgpu::ShaderSource::Wgsl(include_str!("solver.wgsl").into()),
        });
        let pipeline = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipelines = Pipelines {
            blur_x: pipeline("blur_x"),
            blur_y: pipeline("blur_y"),
            adjoint_x: pipeline("adjoint_x"),
            adjoint_y: pipeline("adjoint_y"),
            measure: pipeline("measure"),
            backproject: pipeline("backproject"),
            update: pipeline("update"),
        };
        if let Some(reason) = pop_scopes(&device) {
            return Err(reason);
        }
        let name = format!("{} ({:?})", info.name, info.backend);
        Ok(Self { name, device, queue, pipelines, lock: Mutex::new(()) })
    }

    pub fn map_memory_fits(&self, roi: crate::Roi, frames: usize) -> bool {
        let lr = u64::from(roi.width) * u64::from(roi.height);
        let elements = lr.saturating_mul(12);
        let samples = lr.saturating_mul(frames as u64);
        let bindings = [
            elements.saturating_mul(16),
            samples.saturating_mul(size_of::<Observation>() as u64),
            samples.saturating_mul(4 * size_of::<Entry>() as u64),
            elements.saturating_add(1).saturating_mul(4),
        ];
        let total = bindings.iter().copied().fold(elements.saturating_mul(24), u64::saturating_add);
        let limits = self.device.limits();
        let per_buffer = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        bindings.into_iter().all(|bytes| bytes <= per_buffer)
            && total <= GPU_MEMORY_LIMIT * 78 / 100
    }

    pub fn solve(&self, model: &Model, image: &RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage, Failure> {
        control.check().map_err(|_| Failure::Cancelled)?;
        let _lease = self.lock.try_lock().map_err(|_| Failure::Unavailable("wgpu device is busy".into()))?;
        let length = model.grid.pixels() * 3;
        let bindings = [
            length * 16,
            model.observations.len() * size_of::<Observation>(),
            model.entries.len() * size_of::<Entry>(),
            model.row_offsets.len() * size_of::<u32>(),
        ];
        let limits = self.device.limits();
        let per_buffer = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let total = bindings.into_iter().sum::<usize>() + length * 24;
        if bindings.into_iter().any(|n| n as u64 > per_buffer) || total as u64 > GPU_MEMORY_LIMIT {
            return Err(Failure::Unavailable("out of memory: burst exceeds the wgpu compute memory limits".into()));
        }
        push_scopes(&self.device);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.dispatch(model, image, bounds, iterations, control)
        }));
        let error = pop_scopes(&self.device);
        match result {
            Ok(Err(Failure::Cancelled)) => Err(Failure::Cancelled),
            Ok(result) => if let Some(error) = error { Err(Failure::Unavailable(error)) } else { result },
            Err(_) => Err(Failure::Unavailable("wgpu computation failed".into())),
        }
    }

    fn dispatch(&self, model: &Model, image: &RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage, Failure> {
        let device = &self.device;
        let pipelines = &self.pipelines;
        let count = model.grid.pixels();
        let image_bytes = bytes(count * 3);
        let is_map = model.solver == Solver::PreciseMap;
        let mut params = Parameters {
            dims: [model.grid.width as u32, model.grid.height as u32, model.observations.len() as u32, u32::from(is_map)],
            kernel_info: [model.kernel.len() as u32, 0, 0, 0],
            regularization: model.regularization,
            step: [(0.5 * model.noise.sigma).max(0.0005), model.relaxation(), if is_map { 0.12 } else { 0.10 }, 0.0],
            kernel: [0.0; 24],
            camera: model.to_camera.map(|[r, g, b]| [r, g, b, 0.0]),
        };
        params.kernel[..model.kernel.len()].copy_from_slice(&model.kernel);
        let storage = BufferUsages::STORAGE;
        let upload = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents, usage,
        });
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        let uniform = upload("solver parameters", bytemuck::bytes_of(&params), BufferUsages::UNIFORM);
        let first = upload("image A", bytemuck::cast_slice(image.pixels.as_flattened()), storage | BufferUsages::COPY_SRC);
        let second = buffer("image B", image_bytes, storage | BufferUsages::COPY_SRC);
        let a = buffer("convolution workspace", image_bytes, storage);
        let b = buffer("adjoint workspace", image_bytes, storage);
        let rx = buffer("measurement residuals", bytes(model.observations.len().max(1)), storage);
        let readback = buffer("reconstructed image readback", image_bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let observations = upload("sensor samples", if model.observations.is_empty() { &[0; 32] } else { bytemuck::cast_slice(&model.observations) }, storage);
        let rows = upload("adjoint row offsets", bytemuck::cast_slice(&model.row_offsets), storage);
        let entries = upload("adjoint taps", if model.entries.is_empty() { &[0; 8] } else { bytemuck::cast_slice(&model.entries) }, storage);
        let diagonal = upload("inverse diagonal", bytemuck::cast_slice(&model.inverse_diagonal), storage);
        let envelope: Vec<_> = bounds.lower.iter().zip(&bounds.upper).zip(&bounds.anchor)
            .map(|((&lo, &hi), &anchor)| [lo, hi, anchor, 0.0]).collect();
        let envelope = upload("solution envelope", bytemuck::cast_slice(&envelope), storage);
        let bind = |pipeline: &wgpu::ComputePipeline, input: &Buffer, output: &Buffer, additional: &[(u32, &Buffer)]| {
            let entries = [(0, &uniform), (1, input), (2, output)].into_iter().chain(additional.iter().copied())
                .map(|(binding, buffer)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() })
                .collect::<Vec<_>>();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries,
            })
        };
        let blur_first = bind(&pipelines.blur_x, &first, &a, &[]);
        let blur_second = bind(&pipelines.blur_x, &second, &a, &[]);
        let blur_y = bind(&pipelines.blur_y, &a, &b, &[]);
        let measure = bind(&pipelines.measure, &b, &rx, &[(3, &observations)]);
        let backproject = bind(&pipelines.backproject, &rx, &a, &[(4, &rows), (5, &entries)]);
        let adjoint_y = bind(&pipelines.adjoint_y, &a, &b, &[]);
        let adjoint_x = bind(&pipelines.adjoint_x, &b, &a, &[]);
        let update_data = [(6, &diagonal), (7, &envelope), (8, &a)];
        let update_first = bind(&pipelines.update, &first, &second, &update_data);
        let update_second = bind(&pipelines.update, &second, &first, &update_data);
        let mut submission = None;
        for it in 0..iterations {
            control.report(Stage::Solve, it as f32 / iterations as f32).map_err(|_| Failure::Cancelled)?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let mut run = |pipeline, group, n: usize| {
                let groups = n.div_ceil(128) as u32;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(groups.min(256), groups.div_ceil(256), 1);
            };
            let (first_bind, update) = if it % 2 == 0 { (&blur_first, &update_first) } else { (&blur_second, &update_second) };
            run(&pipelines.blur_x, first_bind, count * 3);
            run(&pipelines.blur_y, &blur_y, count * 3);
            if !model.observations.is_empty() {
                run(&pipelines.measure, &measure, model.observations.len());
            }
            run(&pipelines.backproject, &backproject, count * 3);
            run(&pipelines.adjoint_y, &adjoint_y, count * 3);
            run(&pipelines.adjoint_x, &adjoint_x, count * 3);
            run(&pipelines.update, update, count);
            if it + 1 == iterations {
                let result = if iterations % 2 == 0 { &first } else { &second };
                encoder.copy_buffer_to_buffer(result, 0, &readback, 0, image_bytes);
            }
            let id = self.queue.submit([encoder.finish()]);
            if it % 4 == 3 {
                let _ = device.poll(wgpu::Maintain::WaitForSubmissionIndex(id.clone()));
            }
            submission = Some(id);
        }
        let (sender, receiver) = mpsc::sync_channel(1);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |value| { let _ = sender.send(value); });
        let _ = device.poll(wgpu::Maintain::WaitForSubmissionIndex(submission.expect("solver iterations are nonzero")));
        receiver.recv().map_err(|error| Failure::Unavailable(error.to_string()))?
            .map_err(|error| Failure::Unavailable(error.to_string()))?;
        control.check().map_err(|_| Failure::Cancelled)?;
        let mapped = slice.get_mapped_range();
        let pixels: Vec<[f32; 3]> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        control.report(Stage::Solve, 1.0).map_err(|_| Failure::Cancelled)?;
        if pixels.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Failure::Unavailable("wgpu produced non-finite pixels".into()));
        }
        Ok(RgbImage { width: image.width, height: image.height, pixels })
    }
}

fn bytes(elements: usize) -> u64 {
    (elements * size_of::<f32>()) as u64
}

fn push_scopes(device: &Device) {
    device.push_error_scope(wgpu::ErrorFilter::Internal);
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
}

fn pop_scopes(device: &Device) -> Option<String> {
    (0..3).filter_map(|_| pollster::block_on(device.pop_error_scope()))
        .map(|e| e.to_string()).last()
}

#[cfg(test)]
mod tests {
    use super::{adapter_rank, is_hardware_adapter};
    use crate::{Roi, sr::{self, Acceleration, Runner}};

    fn adapter_info(name: &str, driver: &str, device_type: wgpu::DeviceType, backend: wgpu::Backend) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.into(),
            vendor: 0,
            device: 0,
            device_type,
            driver: driver.into(),
            driver_info: String::new(),
            backend,
        }
    }

    #[test]
    fn software_and_non_hardware_adapters_are_rejected() {
        let discrete = adapter_info("NVIDIA GeForce RTX 3050 Laptop GPU", "NVIDIA", wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        let integrated = adapter_info("AMD Radeon Graphics (RADV RENOIR)", "radv", wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan);
        let gl_integrated = adapter_info("Mesa Intel(R) Xe Graphics", "", wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Gl);
        assert!(is_hardware_adapter(&discrete));
        assert!(is_hardware_adapter(&integrated));
        assert!(is_hardware_adapter(&gl_integrated));
        assert!(adapter_rank(&discrete) < adapter_rank(&integrated));
        assert!(adapter_rank(&integrated) < adapter_rank(&gl_integrated));

        for rejected in [
            adapter_info("llvmpipe (LLVM 23.1.7, 256 bits)", "llvmpipe", wgpu::DeviceType::Cpu, wgpu::Backend::Gl),
            adapter_info("llvmpipe (LLVM 23.1.7, 256 bits)", "llvmpipe", wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan),
            adapter_info("AMD Radeon Graphics (radeonsi, renoir, ACO)", "", wgpu::DeviceType::Other, wgpu::Backend::Gl),
            adapter_info("virgl", "", wgpu::DeviceType::VirtualGpu, wgpu::Backend::Gl),
            adapter_info("llvmpipe (LLVM 23.1.7, 256 bits)", "", wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Gl),
            adapter_info("Microsoft Basic Render Driver", "", wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Dx12),
            adapter_info("SwiftShader Device", "SwiftShader", wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan),
            adapter_info("Mesa Offscreen", "", wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Gl),
        ] {
            assert!(!is_hardware_adapter(&rejected), "adapter must not count as hardware GPU: {rejected:?}");
        }
    }

    #[test]
    fn software_wgpu_adapter_is_not_reported_as_gpu() {
        if std::env::var_os("RAW_SR_SOFTWARE_GPU_PROBE").is_some() {
            let adapter = sr::gpu_adapter();
            let fits = sr::map_gpu_memory_fits(Roi { x: 0, y: 0, width: 64, height: 64 }, 4);
            assert!(
                adapter.is_none(),
                "software adapter must not be reported as GPU, got: {adapter:?}"
            );
            assert_eq!(fits, None, "software adapter must not be eligible for MAP");
            for mode in [Acceleration::Auto, Acceleration::Gpu, Acceleration::RequireGpu] {
                let runner = Runner::new(mode);
                assert!(runner.gpu.is_none(), "runner must not attach a software adapter for {mode:?}");
            }
            return;
        }
        let exe = std::env::current_exe().expect("test executable path");
        let output = std::process::Command::new(exe)
            .args(["--exact", "sr::gpu::tests::software_wgpu_adapter_is_not_reported_as_gpu", "--nocapture"])
            .env("RAW_SR_SOFTWARE_GPU_PROBE", "1")
            .env("WGPU_BACKEND", "gl")
            .env("LIBGL_ALWAYS_SOFTWARE", "1")
            .env("GALLIUM_DRIVER", "llvmpipe")
            .output()
            .expect("spawn software GPU probe");
        assert!(
            output.status.success(),
            "software GPU probe failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
