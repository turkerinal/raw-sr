mod session;
mod view;

#[cfg(test)]
mod tests;

use std::{
    collections::VecDeque,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use raw_sr_engine::{
    sr::{self, Acceleration, ProcessOptions, RobustFusion, Solver},
    CancellationToken, Control, EngineError, Progress, RgbImage, Stage,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{async_runtime::Mutex as AsyncMutex, State, Window};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;

use self::{
    session::{Fusion, ProcessRequest, ReadRequest, Session, WorkPlan},
    view::{DisplayResult, ExportAccess, ExportRequest, ExportTarget, ViewRequest, ViewSettings},
};

type Response = Result<Value, String>;

const MAX_JOB_HISTORY: usize = 8;
const MAX_PENDING_COMMANDS: usize = 8;

#[derive(Clone, Default)]
pub struct AppState(Arc<StateData>);

#[derive(Default)]
struct StateData {
    jobs: Mutex<Jobs>,
    files: Mutex<Session>,
    work: Arc<AsyncMutex<()>>,
    pending: Mutex<usize>,
    render_work: Arc<AsyncMutex<()>>,
    dialog: AsyncMutex<()>,
    exports: Mutex<ExportAccess>,
    adapter: OnceLock<Option<String>>,
}

impl AppState {
    fn adapter(&self) -> Option<&str> {
        self.0.adapter.get_or_init(sr::gpu_adapter).as_deref()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

fn request<T: DeserializeOwned>(body: Value) -> Result<T, String> {
    serde_json::from_value(body).map_err(|error| format!("Invalid request: {error}"))
}

async fn blocking<T: Send + 'static>(
    task: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(task)
        .await
        .map_err(|_| "The background operation failed.".to_owned())?
}

struct Pending {
    state: AppState,
}

impl Pending {
    fn acquire(state: AppState) -> Result<Self, String> {
        let mut count = lock(&state.0.pending);
        if *count >= MAX_PENDING_COMMANDS {
            return Err("Too many pending operations; try again.".to_owned());
        }
        *count += 1;
        drop(count);
        Ok(Self { state })
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        *lock(&self.state.0.pending) -= 1;
    }
}

async fn with_work(
    state: AppState,
    task: impl FnOnce(&AppState) -> Response + Send + 'static,
) -> Response {
    let pending = {
        let jobs = lock(&state.0.jobs);
        if jobs.active {
            return Err("A process job is already running".to_owned());
        }
        Pending::acquire(state.clone())?
    };
    let guard = Arc::clone(&state.0.work).lock_owned().await;
    blocking(move || {
        let _guard = guard;
        task(&pending.state)
    })
    .await
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Queued,
    Running,
    Done,
    Error,
    Cancelled,
}

impl Phase {
    fn terminal(self) -> bool {
        matches!(self, Self::Done | Self::Error | Self::Cancelled)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Serialize)]
struct JobStatus {
    state: Phase,
    progress: u8,
    message: String,
    error: Option<String>,
    error_kind: Option<&'static str>,
}

struct Job {
    id: String,
    token: CancellationToken,
    status: JobStatus,
    display: Option<Arc<DisplayResult>>,
    view: ViewSettings,
    images: Option<Arc<Value>>,
    render_revision: u64,
}

#[derive(Default)]
struct Jobs {
    next: u64,
    active: bool,
    entries: VecDeque<Job>,
    latest: Option<(String, Arc<RgbImage>)>,
}

struct Completed {
    image: RgbImage,
    display: DisplayResult,
    images: Value,
}

#[derive(Debug)]
enum JobError {
    Cancelled,
    Memory(String),
    Other(String),
}

impl From<EngineError> for JobError {
    fn from(error: EngineError) -> Self {
        match error {
            EngineError::Cancelled => Self::Cancelled,
            EngineError::Memory => Self::Memory(
                "Not enough memory for this request. Reduce the SR ratio or the ROI and try again."
                    .to_owned(),
            ),
            _ => Self::Other(error.to_string()),
        }
    }
}

impl Jobs {
    fn enqueue(&mut self) -> Result<(String, CancellationToken), String> {
        if self.active {
            return Err("A process job is already running".to_owned());
        }
        self.next = self.next.checked_add(1).ok_or("Job ID limit reached")?;
        let id = format!("job-{}", self.next);
        let token = CancellationToken::default();
        self.entries.push_back(Job {
            id: id.clone(),
            token: token.clone(),
            status: JobStatus {
                state: Phase::Queued,
                progress: 0,
                message: "Queued".to_owned(),
                error: None,
                error_kind: None,
            },
            display: None,
            view: ViewSettings::default(),
            images: None,
            render_revision: 0,
        });
        if self.entries.len() > MAX_JOB_HISTORY {
            let removable = self.entries.iter().position(|job| {
                job.status.state.terminal()
                    && self.latest.as_ref().is_none_or(|(id, _)| id != &job.id)
            });
            if let Some(index) = removable {
                self.entries.remove(index);
            }
        }
        self.active = true;
        Ok((id, token))
    }

    fn get(&mut self, id: &str) -> Result<&mut Job, String> {
        let index = self
            .entries
            .iter()
            .position(|job| job.id == id)
            .ok_or_else(unknown_job)?;
        let job = self.entries.remove(index).expect("job index exists");
        self.entries.push_back(job);
        Ok(self.entries.back_mut().expect("job was just inserted"))
    }

    fn get_mut(&mut self, id: &str) -> Result<&mut Job, String> {
        self.entries
            .iter_mut()
            .find(|job| job.id == id)
            .ok_or_else(unknown_job)
    }

    fn ready(&mut self, id: &str) -> Result<&mut Job, String> {
        let job = self.get(id)?;
        if job.status.state != Phase::Done {
            return Err(format!("Job is {}", job.status.state.label()));
        }
        Ok(job)
    }

    fn start(&mut self, id: &str) -> Result<(), JobError> {
        let job = self.get_mut(id).map_err(JobError::Other)?;
        if job.token.is_cancelled() {
            return Err(JobError::Cancelled);
        }
        job.status.state = Phase::Running;
        job.status.progress = 1;
        job.status.message = "Loading frames…".to_owned();
        Ok(())
    }

    fn update(&mut self, id: &str, progress: u8, message: &str) {
        if let Ok(job) = self.get_mut(id) {
            if job.status.state == Phase::Running
                && !job.token.is_cancelled()
                && progress >= job.status.progress
            {
                job.status.progress = progress.min(99);
                message.clone_into(&mut job.status.message);
            }
        }
    }

    fn finish(&mut self, id: &str, outcome: Result<Completed, JobError>) {
        let Ok(job) = self.get_mut(id) else {
            return;
        };
        if job.status.state.terminal() {
            return;
        }
        let outcome = if job.token.is_cancelled() {
            Err(JobError::Cancelled)
        } else {
            outcome
        };
        let status = &mut job.status;
        match outcome {
            Ok(output) => {
                status.state = Phase::Done;
                status.progress = 100;
                status.message = "Done.".to_owned();
                job.display = Some(Arc::new(output.display));
                job.images = Some(Arc::new(output.images));
                self.latest = Some((id.to_owned(), Arc::new(output.image)));
            }
            Err(JobError::Cancelled) => {
                status.state = Phase::Cancelled;
                status.message = "Cancelled.".to_owned();
            }
            Err(JobError::Memory(detail)) => {
                status.state = Phase::Error;
                status.message = "Not enough memory.".to_owned();
                status.error = Some(detail);
                status.error_kind = Some("memory");
            }
            Err(JobError::Other(detail)) => {
                status.state = Phase::Error;
                status.message = "Error.".to_owned();
                status.error = Some(detail);
            }
        }
        self.active = false;
    }

    fn cancel(&mut self, id: &str) -> Result<(), String> {
        let job = self.get(id)?;
        if !job.status.state.terminal() {
            job.token.cancel();
            job.status.message = "Cancelling…".to_owned();
        }
        Ok(())
    }

    fn exportable(&mut self, id: &str) -> Result<Arc<RgbImage>, String> {
        self.ready(id)?;
        self.latest
            .as_ref()
            .filter(|(latest, _)| latest == id)
            .map(|(_, image)| Arc::clone(image))
            .ok_or_else(|| {
                "The full-resolution result for this job was evicted from memory \
                 (only the most recent processed result is exportable). Re-run processing to export."
                    .to_owned()
            })
    }

    fn begin_render(&mut self, id: &str) -> Result<(u64, Arc<DisplayResult>), String> {
        let job = self.ready(id)?;
        let display = job.display.clone().ok_or("Result unavailable")?;
        job.render_revision += 1;
        Ok((job.render_revision, display))
    }

    fn check_render(&mut self, id: &str, revision: u64) -> Result<&mut Job, String> {
        let job = self.get_mut(id)?;
        if job.render_revision != revision {
            return Err("Render was superseded by a newer request.".to_owned());
        }
        Ok(job)
    }
}

fn unknown_job() -> String {
    "Unknown job".to_owned()
}

fn select_solver(
    request: &ProcessRequest,
    roi: raw_sr_engine::Roi,
    frames: usize,
    has_bayer: bool,
    gpu_memory: impl FnOnce() -> Option<bool>,
) -> (Solver, &'static str) {
    match request.fusion {
        Some(Fusion::Map) => return (Solver::PreciseMap, "explicit MAP"),
        Some(Fusion::DemosaicDrizzle) => return (Solver::DrizzleIbp, "explicit drizzle"),
        None | Some(Fusion::Auto) => {}
    }
    let pixels = u64::from(roi.width) * u64::from(roi.height);
    let reason = if (request.sr_ratio - 2.0).abs() > 1e-6 {
        "auto: MAP default is limited to 2x"
    } else if !has_bayer {
        "auto: frames carry no Bayer mosaic"
    } else if pixels.saturating_mul(4).saturating_mul(frames as u64) > 3072 * 3072 * 9 {
        "auto: ROI x frames too large for MAP (memory guard)"
    } else if request.use_opencl == Some(false) {
        "auto: GPU disabled"
    } else {
        match gpu_memory() {
            Some(true) => return (Solver::PreciseMap, "auto: 2x with hardware GPU"),
            Some(false) => "auto: insufficient GPU compute memory for MAP",
            None => "auto: no compatible hardware GPU",
        }
    };
    (Solver::DrizzleIbp, reason)
}

fn solve_with_fallback<T>(
    mut options: ProcessOptions,
    automatic: bool,
    reason: &str,
    mut solve: impl FnMut(&ProcessOptions) -> raw_sr_engine::Result<T>,
) -> raw_sr_engine::Result<(T, Solver, String)> {
    let auto_map = automatic && options.solver == Solver::PreciseMap;
    if auto_map {
        options.acceleration = Acceleration::RequireGpu;
    }
    match solve(&options) {
        Ok(result) => Ok((result, options.solver, reason.into())),
        Err(error @ (EngineError::Memory | EngineError::Gpu(_))) if auto_map => {
            let failure = match error {
                EngineError::Memory => format!("out of memory: {error}"),
                _ => error.to_string(),
            };
            options.solver = Solver::DrizzleIbp;
            options.acceleration = Acceleration::Cpu;
            options.iterations = Some(1);
            let result = solve(&options)?;
            Ok((result, options.solver, format!("auto: MAP failed: {failure}")))
        }
        Err(error) => Err(error),
    }
}

fn run_job(
    state: &AppState,
    id: &str,
    token: &CancellationToken,
    request: ProcessRequest,
) -> Result<Completed, JobError> {
    lock(&state.0.jobs).start(id)?;
    let items = lock(&state.0.files)
        .resolve_paths(request.paths.as_slice(), &request.exclude)
        .map_err(JobError::Other)?;
    let plan = WorkPlan::new(items, &request, token)?;
    let acceleration = match request.use_opencl {
        Some(false) => Acceleration::Cpu,
        Some(true) => Acceleration::Gpu,
        None => Acceleration::Auto,
    };
    let adapter = (request.use_opencl != Some(false))
        .then(|| state.adapter())
        .flatten();
    let robust_fusion = match request.robust_fusion {
        Some(true) => RobustFusion::On,
        Some(false) => RobustFusion::Off,
        None => RobustFusion::Auto,
    };
    let frames = plan.decode(token, |completed| {
        let progress = 4 + (41 * completed / plan.items.len()) as u8;
        lock(&state.0.jobs).update(
            id,
            progress,
            &format!("Loading frame {completed}/{}…", plan.items.len()),
        );
    })?;
    let (solver, reason) = select_solver(
        &request, plan.roi, frames.len(), frames.iter().all(|frame| frame.cfa.is_bayer()),
        || sr::map_gpu_memory_fits(plan.roi, frames.len()),
    );
    let options = ProcessOptions {
        roi: Some(plan.roi),
        ratio: request.sr_ratio,
        registration: request.registration.engine_mode(),
        solver,
        acceleration,
        robust_fusion,
        iterations: (solver == Solver::DrizzleIbp).then_some(1),
        max_output_pixels: plan.max_output_pixels,
        ..ProcessOptions::default()
    };
    let on_progress = |progress: Progress| {
        let message = match progress.stage {
            Stage::Decode => "Loading frames…",
            Stage::Align => "Registering frames…",
            Stage::Fuse => "Fusing frames…",
            Stage::Refine => "Refining result…",
            Stage::Solve => "Solving super-resolution…",
            Stage::Complete => "Building report…",
        };
        let pct = 46 + (46.0 * progress.fraction.clamp(0.0, 1.0)).round() as u8;
        lock(&state.0.jobs).update(id, pct, message);
    };
    let control = Control::new(token, &on_progress);
    let automatic = matches!(request.fusion, None | Some(Fusion::Auto));
    let (output, solver, reason) = solve_with_fallback(options, automatic, reason,
        |options| sr::reconstruct(&frames, options, &control))?;
    lock(&state.0.jobs).update(id, 93, "Building report…");
    let display = view::build_result(&output, frames, &plan, &request, adapter,
        solver == Solver::PreciseMap, &reason, &control)?;
    let images = display.render(ViewSettings::default()).map_err(JobError::Other)?;
    control.check()?;
    Ok(Completed {
        image: output.image,
        display,
        images,
    })
}

#[derive(Deserialize)]
struct JobRequest {
    job_id: String,
}

#[tauri::command]
pub fn health(body: Value) -> Response {
    request::<std::collections::HashMap<String, Value>>(body)?;
    Ok(json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")}))
}

pub(super) fn capabilities_payload(device: Option<&str>) -> Value {
    let reason = if device.is_some() {
        "Hardware GPU adapter available"
    } else {
        "No compatible hardware GPU adapter; processing uses the CPU"
    };
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    json!({
        "cpu_count": cpus,
        "wgpu": device.is_some(),
        "wgpu_device": device,
        "opencl": device.is_some(),
        "opencl_device": device,
        "opencl_vendor": null,
        "engine_status": {
            "gate_decision": if device.is_some() { "gpu" } else { "cpu" },
            "gate_reason": reason,
            "gpu_device": device,
            "backend": if device.is_some() { "wgpu" } else { "cpu" },
        },
    })
}

pub(super) async fn capabilities_state(body: Value, state: AppState) -> Response {
    request::<std::collections::HashMap<String, Value>>(body)?;
    blocking(move || Ok(capabilities_payload(state.adapter()))).await
}

#[tauri::command]
pub async fn capabilities(body: Value, state: State<'_, AppState>) -> Response {
    capabilities_state(body, state.inner().clone()).await
}

#[tauri::command]
pub async fn add_files(body: Value, state: State<'_, AppState>) -> Response {
    let request: ReadRequest = request(body)?;
    request.validate()?;
    with_work(state.inner().clone(), move |state| {
        lock(&state.0.files).add_files(request.paths)
    })
    .await
}

#[tauri::command]
pub async fn analyze(body: Value, state: State<'_, AppState>) -> Response {
    let request: session::AnalyzeRequest = request(body)?;
    request.validate()?;
    with_work(state.inner().clone(), move |state| {
        lock(&state.0.files).analyze(request)
    })
    .await
}

#[tauri::command]
pub fn process(body: Value, state: State<'_, AppState>) -> Response {
    let request: ProcessRequest = request(body)?;
    request.validate()?;
    let state = state.inner().clone();
    let (id, token) = {
        let mut jobs = lock(&state.0.jobs);
        if *lock(&state.0.pending) != 0 {
            return Err("File operations are still running; try again.".to_owned());
        }
        jobs.enqueue()?
    };
    let worker_id = id.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            run_job(&state, &worker_id, &token, request)
        }))
        .unwrap_or_else(|_| Err(JobError::Other("The processing worker failed.".to_owned())));
        lock(&state.0.jobs).finish(&worker_id, outcome);
    });
    Ok(json!({"job_id": id}))
}

pub(super) fn job_status_state(body: Value, state: &AppState) -> Response {
    let JobRequest { job_id } = request(body)?;
    let mut jobs = lock(&state.0.jobs);
    serde_json::to_value(&jobs.get(&job_id)?.status).map_err(|error| error.to_string())
}

#[tauri::command]
pub fn job_status(body: Value, state: State<'_, AppState>) -> Response {
    job_status_state(body, state.inner())
}

pub(super) fn cancel_state(body: Value, state: &AppState) -> Response {
    let JobRequest { job_id } = request(body)?;
    lock(&state.0.jobs).cancel(&job_id)?;
    Ok(json!({"cancelled": true}))
}

#[tauri::command]
pub fn cancel(body: Value, state: State<'_, AppState>) -> Response {
    cancel_state(body, state.inner())
}

pub(super) async fn result_state(body: Value, state: &AppState) -> Response {
    let JobRequest { job_id } = request(body)?;
    let (display, view, images) = {
        let mut jobs = lock(&state.0.jobs);
        let job = jobs.ready(&job_id)?;
        (
            job.display.clone().ok_or("Result unavailable")?,
            job.view,
            job.images.clone().ok_or("Result unavailable")?,
        )
    };
    Ok(display.result(view, &images))
}

#[tauri::command]
pub async fn result(body: Value, state: State<'_, AppState>) -> Response {
    result_state(body, state.inner()).await
}

pub(super) async fn render_state(body: Value, state: AppState) -> Response {
    let request: ViewRequest = request(body)?;
    let view = request.view_transform.validate()?;
    let (revision, display) = lock(&state.0.jobs).begin_render(&request.job_id)?;
    let guard = Arc::clone(&state.0.render_work).lock_owned().await;
    lock(&state.0.jobs).check_render(&request.job_id, revision)?;
    blocking(move || {
        let _guard = guard;
        let images = Arc::new(display.render(view)?);
        if let Ok(job) = lock(&state.0.jobs).check_render(&request.job_id, revision) {
            job.view = view;
            job.images = Some(Arc::clone(&images));
        }
        Ok((*images).clone())
    })
    .await
}

#[tauri::command]
pub async fn render(body: Value, state: State<'_, AppState>) -> Response {
    render_state(body, state.inner().clone()).await
}

#[derive(Deserialize)]
struct ChooseTiffRequest {
    default_name: String,
}

#[tauri::command]
pub async fn choose_tiff(body: Value, window: Window, state: State<'_, AppState>) -> Response {
    let request: ChooseTiffRequest = request(body)?;
    let name = &request.default_name;
    if name.is_empty()
        || name.contains(['/', '\\', ':', '\0'])
        || !matches!(
            Path::new(name).components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        )
    {
        return Err("The suggested TIFF name must be a file name.".to_owned());
    }
    let _dialog = state
        .0
        .dialog
        .try_lock()
        .map_err(|_| "An export dialog is already open.".to_owned())?;
    lock(&state.0.exports).clear_target();
    let target = blocking(move || {
        let Some(selection) = window
            .dialog()
            .file()
            .set_parent(&window)
            .set_title("Export TIFF")
            .set_file_name(request.default_name)
            .add_filter("TIFF image", &["tiff", "tif"])
            .blocking_save_file()
        else {
            return Ok(None);
        };
        let path = selection.into_path().map_err(|error| error.to_string())?;
        ExportTarget::choose(path, |final_path| {
            window
                .dialog()
                .message(format!(
                    "Replace the existing TIFF?\n{}",
                    final_path.display()
                ))
                .parent(&window)
                .title("Confirm TIFF replacement")
                .kind(MessageDialogKind::Warning)
                .buttons(MessageDialogButtons::YesNo)
                .blocking_show()
        })
    })
    .await?;
    let Some(target) = target else {
        return Ok(Value::Null);
    };
    let path = target.path.to_str().ok_or("The export path is not valid UTF-8.")?;
    let response = json!(path);
    lock(&state.0.exports).authorize(target);
    Ok(response)
}

pub(super) async fn export_state(body: Value, state: AppState) -> Response {
    let request: ExportRequest = request(body)?;
    with_work(state, move |state| {
        let image = lock(&state.0.jobs).exportable(&request.job_id)?;
        let target = lock(&state.0.exports).take_target(&request.output_path)?;
        if lock(&state.0.files).is_source(&target.path) {
            return Err("Cannot overwrite a source RAW file".to_owned());
        }
        let written = request.write(&target, &image)?;
        let response = json!({"output_path": target.path});
        lock(&state.0.exports).record(target.path, written);
        Ok(response)
    })
    .await
}

#[tauri::command]
pub async fn export(body: Value, state: State<'_, AppState>) -> Response {
    export_state(body, state.inner().clone()).await
}

#[derive(Deserialize)]
struct RevealRequest {
    path: PathBuf,
}

#[tauri::command]
pub async fn reveal_export(body: Value, window: Window, state: State<'_, AppState>) -> Response {
    let request: RevealRequest = request(body)?;
    let written = lock(&state.0.exports).written(&request.path)?;
    blocking(move || {
        written.verify(&request.path)?;
        window
            .opener()
            .reveal_item_in_dir(&request.path)
            .map_err(|error| error.to_string())?;
        Ok(Value::Null)
    })
    .await
}

#[tauri::command]
pub async fn quality(body: Value, state: State<'_, AppState>) -> Response {
    let request: session::QualityRequest = request(body)?;
    request.validate()?;
    with_work(state.inner().clone(), move |state| {
        lock(&state.0.files).quality(request)
    })
    .await
}
