use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
};

use super::{
    cancel_state, capabilities_payload, capabilities_state, export_state, job_status_state, lock,
    render_state, request, result_state, run_job, select_solver, solve_with_fallback,
    session::{
        overlap, resolve_roi, subpixel_coverage, AnalyzeRequest, ProcessRequest, QualityRequest,
        ReadRequest, Session, WorkPlan,
    },
    view::{DisplayResult, ExportAccess, ExportRequest, ExportTarget, ViewRequest},
    with_work, AppState, Completed, JobError, Jobs, Pending, Phase, ViewSettings,
    MAX_PENDING_COMMANDS,
};
use raw_sr_engine::{EngineError, RgbImage, sr::{Acceleration, ProcessOptions, Solver}};
use serde_json::json;

fn fixture_paths() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tauri_parity");
    (0..4)
        .map(|index| {
            root.join(format!("capture-{index}.dng"))
                .canonicalize()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

fn one_pixel() -> RgbImage {
    RgbImage {
        width: 1,
        height: 1,
        pixels: vec![[0.5 / 65535.0, 1.5 / 65535.0, 2.5 / 65535.0]],
    }
}

fn completed() -> Completed {
    let display = DisplayResult {
        report: json!({}),
        alignment: json!({}),
        fused: one_pixel(),
        before: one_pixel(),
    };
    let images = display.render(ViewSettings::default()).unwrap();
    Completed {
        image: one_pixel(),
        display,
        images,
    }
}

fn options(paths: &[String]) -> ProcessRequest {
    request(json!({
        "paths": paths,
        "sr_ratio": 2.0,
        "target_roi": [9, 11, 64, 52],
        "registration": "homography",
        "use_opencl": false,
        "robust_fusion": false,
    }))
    .unwrap()
}

#[test]
fn validates_request_and_resolves_an_ordered_session() {
    let paths = fixture_paths();
    let mut session = Session::default();
    let first = session.add_files(paths[..2].to_vec()).unwrap();
    let second = session.add_files(paths[2..].to_vec()).unwrap();
    assert_eq!(first["frames"][0]["id"], "0");
    assert_eq!(second["frames"][0]["id"], "2");
    let alias = Path::new(&paths[2])
        .with_file_name("../tauri_parity/capture-2.dng")
        .to_str()
        .unwrap()
        .to_owned();
    let repeated = session
        .add_files(vec![alias, paths[2].clone(), paths[0].clone()])
        .unwrap();
    assert_eq!(repeated["frames"].as_array().unwrap().len(), 2);
    assert_eq!(repeated["frames"][0]["id"], "2");
    assert_eq!(repeated["frames"][0]["path"], paths[2]);
    assert_eq!(repeated["frames"][1]["id"], "0");
    assert_eq!(second["frames"][0]["width"], 96);
    assert_eq!(second["frames"][0]["height"], 80);
    let reordered = [paths[2].clone(), paths[3].clone()];
    let kept = session
        .resolve_paths(&reordered, &["0".to_owned()])
        .unwrap();
    assert_eq!(kept.len(), 2);
    let kept = session
        .resolve_paths(&reordered, &["2".to_owned()])
        .unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].id, "3");

    let bad: ProcessRequest =
        request(json!({"paths": paths, "target_roi": [1, 2, 0, 20]})).unwrap();
    assert!(bad.validate().is_err());
    let bad: ProcessRequest = request(json!({"paths": paths, "sr_ratio": 7})).unwrap();
    assert!(bad.validate().is_err());
    let bad: ViewRequest = request(json!({
        "job_id": "job-1", "view_transform": {"brightness": 1.1},
    }))
    .unwrap();
    assert!(bad.view_transform.validate().is_err());
}

#[test]
fn paths_commands_accept_24_frames_and_reject_25() {
    for count in [24, 25] {
        let paths: Vec<_> = (0..count).map(|index| format!("/raw/{index}.dng")).collect();
        let body = json!({"paths": paths});
        let validations = [
            request::<ReadRequest>(body.clone()).unwrap().validate(),
            request::<AnalyzeRequest>(body.clone()).unwrap().validate(),
            request::<ProcessRequest>(body.clone()).unwrap().validate(),
            request::<QualityRequest>(body).unwrap().validate(),
        ];
        for validation in validations {
            if count == 24 {
                assert_eq!(validation, Ok(()));
            } else {
                assert_eq!(validation, Err("Too many frames (25 > 24)".to_owned()));
            }
        }
    }
}

#[test]
fn raw_errors_are_per_file_and_analysis_keeps_request_positions() {
    let paths = fixture_paths();
    let missing = Path::new(&paths[0]).with_file_name("missing-fixture.dng");
    let paths = vec![
        missing.to_string_lossy().into_owned(),
        paths[1].clone(),
        paths[2].clone(),
    ];
    let mut session = Session::default();
    let input = session.add_files(paths.clone()).unwrap();
    assert_eq!(input["frames"].as_array().unwrap().len(), 2);
    assert_eq!(input["rejected"][0]["path"], paths[0]);
    let analyze = request(json!({
        "paths": paths,
        "sr_ratio": 2.0,
        "target_roi": [9, 11, 64, 52],
        "search_area": [5, 7, 72, 60],
    }))
    .unwrap();
    let response = session.analyze(analyze).unwrap();
    assert_eq!(response["total_frames"], 3);
    assert_eq!(response["per_frame_usable"][0], false);
    assert_eq!(response["motion"]["shifts"][1], json!([0.0, 0.0]));
    let quality = session
        .quality(request(json!({"paths": paths})).unwrap())
        .unwrap();
    assert_eq!(quality["scores"][0], 0.0);
    assert!(quality["scores"][1].as_f64().unwrap() > 0.0);
}

#[test]
fn active_flag_and_export_retention_follow_terminal_state() {
    let mut jobs = Jobs::default();
    let (first, _) = jobs.enqueue().unwrap();
    assert!(jobs.enqueue().is_err());
    jobs.start(&first).unwrap();
    jobs.update(&first, 20, "Loading");
    jobs.update(&first, 10, "Out of order");
    assert_eq!(jobs.get(&first).unwrap().status.progress, 20);
    jobs.finish(&first, Ok(completed()));
    assert_eq!(jobs.get(&first).unwrap().status.state, Phase::Done);
    assert!(jobs.exportable(&first).is_ok());

    let (cancelled, _) = jobs.enqueue().unwrap();
    jobs.cancel(&cancelled).unwrap();
    assert!(matches!(jobs.start(&cancelled), Err(JobError::Cancelled)));
    jobs.finish(&cancelled, Ok(completed()));
    assert_eq!(jobs.get(&cancelled).unwrap().status.state, Phase::Cancelled);
    assert!(jobs.exportable(&first).is_ok());

    let (second, _) = jobs.enqueue().unwrap();
    jobs.start(&second).unwrap();
    jobs.finish(&second, Ok(completed()));
    assert!(jobs.exportable(&first).is_err());
    assert!(jobs.ready(&first).unwrap().display.is_some());
    assert!(jobs.exportable(&second).is_ok());

    assert!(jobs.exportable(&cancelled).is_err());
}

#[test]
fn running_cancellation_stops_raw_decode_and_releases_the_job_slot() {
    let paths = fixture_paths();
    let items = Session::default().resolve_paths(&paths, &[]).unwrap();
    let mut jobs = Jobs::default();
    let (id, token) = jobs.enqueue().unwrap();
    jobs.start(&id).unwrap();
    let plan = WorkPlan::new(items, &options(&paths), &token).unwrap();

    let mut attempts = Vec::new();
    let output = plan.decode(&token, |index| {
        attempts.push(index);
        assert_eq!(jobs.get(&id).unwrap().status.state, Phase::Running);
        jobs.cancel(&id).unwrap();
        jobs.update(&id, 50, "Loading");
        assert_eq!(jobs.get(&id).unwrap().status.message, "Cancelling…");
        assert!(jobs.enqueue().is_err());
    });
    assert_eq!(attempts, [1]);
    assert!(matches!(output, Err(JobError::Cancelled)));
    jobs.finish(&id, output.map(|_| completed()));
    assert_eq!(jobs.get(&id).unwrap().status.state, Phase::Cancelled);
    assert!(jobs.ready(&id).is_err());
    assert!(jobs.enqueue().is_ok());
}

#[test]
fn job_history_evicts_the_least_recently_used_job_and_pins_the_latest_export() {
    let mut jobs = Jobs::default();
    let (first, _) = jobs.enqueue().unwrap();
    jobs.finish(&first, Ok(completed()));
    let (second, _) = jobs.enqueue().unwrap();
    jobs.finish(&second, Ok(completed()));
    let mut failures = Vec::new();
    for _ in 2..super::MAX_JOB_HISTORY {
        let (id, _) = jobs.enqueue().unwrap();
        jobs.finish(&id, Err(JobError::Memory("ROI too large".to_owned())));
        failures.push(id);
    }
    assert!(jobs.ready(&first).is_ok());
    let (newest, _) = jobs.enqueue().unwrap();
    jobs.finish(&newest, Err(JobError::Memory("ROI too large".to_owned())));
    assert_eq!(jobs.entries.len(), super::MAX_JOB_HISTORY);
    assert!(jobs.get(&failures[0]).is_err());
    assert_eq!(
        jobs.get(&failures[1]).unwrap().status.error_kind,
        Some("memory")
    );
    assert!(jobs.ready(&first).is_ok());
    assert!(jobs.exportable(&first).is_err());
    assert!(jobs.exportable(&second).is_ok());
}

#[test]
fn roi_and_memory_guard_are_checked_before_demosaic() {
    let (roi, clipped) = resolve_roi(5000, 4000, Some([2000, 1000, 2000, 1500]), 4.0);
    assert!(clipped);
    assert!(roi.x > 2000 && roi.y > 1000);
    assert!(u64::from(roi.width) * u64::from(roi.height) * 16 <= 4096 * 4096);
    assert_eq!(
        overlap([0.0, 0.0, 20.0, 20.0], [40.0, 40.0], [15.0, 0.0]),
        0.25
    );
    assert_eq!(
        subpixel_coverage(&[[0.0, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.5, 0.5]], 2.0),
        (2.0, 1.0)
    );

    let paths = fixture_paths();
    let request =
        request(json!({"paths": paths, "sr_ratio": 2, "memory_budget_bytes": 16})).unwrap();
    let items = Session::default().resolve_paths(&paths, &[]).unwrap();
    let result = WorkPlan::new(items, &request, &Default::default());
    assert!(matches!(result, Err(JobError::Memory(_))));
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "raw-sr-processing-tests-{}-{sequence}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("{error}"),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn atomic_tiff_export_preserves_the_old_destination_on_failure() {
    let directory = Scratch::new();
    let output = directory.0.join("saved.tiff");
    fs::write(&output, b"old content").unwrap();
    let invalid = RgbImage {
        width: 0,
        ..one_pixel()
    };
    let req: ExportRequest =
        request(json!({"job_id": "job-1", "kind": "master", "output_path": output})).unwrap();
    let target = ExportTarget::choose(output.clone(), |_| true)
        .unwrap()
        .unwrap();
    assert!(req.write(&target, &invalid).is_err());
    assert_eq!(fs::read(&output).unwrap(), b"old content");
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);

    let req: ExportRequest =
        request(json!({"job_id": "job-1", "kind": "master", "output_path": output})).unwrap();
    let target = ExportTarget::choose(output.clone(), |_| true)
        .unwrap()
        .unwrap();
    req.write(&target, &one_pixel()).unwrap();
    let tiff = image::open(&output).unwrap();
    assert_eq!(tiff.as_rgb16().unwrap().get_pixel(0, 0).0, [0, 2, 2]);
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);

    #[cfg(unix)]
    {
        let symlink = directory.0.join("link.tiff");
        std::os::unix::fs::symlink(&output, &symlink).unwrap();
        assert!(ExportTarget::choose(symlink, |_| true).is_err());
    }
}

#[test]
fn choose_tiff_appends_extension_including_dotted_names_and_confirms_overwrite() {
    let directory = Scratch::new();
    let root = directory.0.canonicalize().unwrap();

    let prompted = AtomicBool::new(false);
    let plain = ExportTarget::choose(root.join("out"), |_| {
        prompted.store(true, Ordering::SeqCst);
        true
    })
    .unwrap()
    .unwrap();
    assert_eq!(plain.path, root.join("out.tiff"));
    assert!(!prompted.load(Ordering::SeqCst));

    let dotted = ExportTarget::choose(root.join("2026.12.28"), |_| {
        prompted.store(true, Ordering::SeqCst);
        true
    })
    .unwrap()
    .unwrap();
    assert_eq!(dotted.path, root.join("2026.12.28.tiff"));
    assert!(!prompted.load(Ordering::SeqCst));

    let existing_tif = root.join("keep.TIF");
    fs::write(&existing_tif, b"existing").unwrap();
    let kept = ExportTarget::choose(existing_tif.clone(), |_| {
        prompted.store(true, Ordering::SeqCst);
        false
    })
    .unwrap()
    .unwrap();
    assert_eq!(kept.path, existing_tif);
    assert!(!prompted.load(Ordering::SeqCst));

    fs::write(root.join("2026.12.28.tiff"), b"existing").unwrap();
    let refused = ExportTarget::choose(root.join("2026.12.28"), |path| {
        prompted.store(true, Ordering::SeqCst);
        assert_eq!(path, root.join("2026.12.28.tiff"));
        false
    })
    .unwrap();
    assert!(prompted.load(Ordering::SeqCst));
    assert!(refused.is_none());

    prompted.store(false, Ordering::SeqCst);
    let confirmed = ExportTarget::choose(root.join("2026.12.28"), |_| {
        prompted.store(true, Ordering::SeqCst);
        true
    })
    .unwrap()
    .unwrap();
    assert!(prompted.load(Ordering::SeqCst));
    assert_eq!(confirmed.path, root.join("2026.12.28.tiff"));
}

#[test]
fn export_requires_single_use_grant_refuses_raw_sources_and_late_targets_and_gates_reveal() {
    let directory = Scratch::new();
    let root = directory.0.canonicalize().unwrap();
    let state = AppState::default();
    let (job_id, _) = lock(&state.0.jobs).enqueue().unwrap();
    lock(&state.0.jobs).finish(&job_id, Ok(completed()));

    let ungranted = root.join("ungranted.tiff");
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": ungranted}),
        state.clone(),
    ));
    assert!(res.is_err());

    let granted_path = root.join("granted.tiff");
    let target = ExportTarget::choose(granted_path.clone(), |_| false)
        .unwrap()
        .unwrap();
    lock(&state.0.exports).authorize(target);
    let wrong_path = root.join("other.tiff");
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": wrong_path}),
        state.clone(),
    ));
    assert!(res.is_err());
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": granted_path}),
        state.clone(),
    ));
    assert!(res.is_err());

    let late_path = root.join("late.tiff");
    let target = ExportTarget::choose(late_path.clone(), |_| false)
        .unwrap()
        .unwrap();
    lock(&state.0.exports).authorize(target);
    fs::write(&late_path, b"appeared after grant").unwrap();
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": late_path}),
        state.clone(),
    ));
    assert!(res.is_err());
    assert_eq!(fs::read(&late_path).unwrap(), b"appeared after grant");

    let source_tiff = root.join("source.tiff");
    fs::write(&source_tiff, b"raw source").unwrap();
    lock(&state.0.files)
        .register_source_for_test(source_tiff.clone());
    let target = ExportTarget::choose(source_tiff.clone(), |_| true)
        .unwrap()
        .unwrap();
    lock(&state.0.exports).authorize(target);
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": source_tiff}),
        state.clone(),
    ));
    assert!(res.is_err());
    assert_eq!(fs::read(&source_tiff).unwrap(), b"raw source");

    let ok_path = root.join("ok.tiff");
    let target = ExportTarget::choose(ok_path.clone(), |_| false)
        .unwrap()
        .unwrap();
    lock(&state.0.exports).authorize(target);
    let res = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": ok_path}),
        state.clone(),
    ))
    .unwrap();
    assert_eq!(res["output_path"], json!(ok_path));

    let second = tauri::async_runtime::block_on(export_state(
        json!({"job_id": job_id, "kind": "master", "output_path": ok_path}),
        state.clone(),
    ));
    assert!(second.is_err());

    let written = lock(&state.0.exports).written(&ok_path).unwrap();
    assert!(written.verify(&ok_path).is_ok());
    assert!(lock(&state.0.exports).written(&ungranted).is_err());
    fs::write(&ok_path, b"tampered").unwrap();
    assert!(written.verify(&ok_path).is_err());

    let mut access = ExportAccess::default();
    let t = ExportTarget::choose(root.join("clear.tiff"), |_| false)
        .unwrap()
        .unwrap();
    access.authorize(t);
    access.clear_target();
    assert!(access.take_target(&root.join("clear.tiff")).is_err());
}

#[test]
fn status_cancel_and_result_bypass_pending_quota_and_work_lock() {
    let state = AppState::default();
    let (done_id, _) = lock(&state.0.jobs).enqueue().unwrap();
    lock(&state.0.jobs).finish(&done_id, Ok(completed()));

    let (active_id, token) = lock(&state.0.jobs).enqueue().unwrap();
    lock(&state.0.jobs).start(&active_id).unwrap();

    tauri::async_runtime::block_on(async {
        let _work_guard = Arc::clone(&state.0.work).lock_owned().await;
        let _pending: Vec<_> = (0..MAX_PENDING_COMMANDS)
            .map(|_| Pending::acquire(state.clone()).unwrap())
            .collect();
        assert!(Pending::acquire(state.clone()).is_err());

        let status = job_status_state(json!({"job_id": active_id}), &state).unwrap();
        assert_eq!(status["state"], "running");

        let cancelled = cancel_state(json!({"job_id": active_id}), &state).unwrap();
        assert_eq!(cancelled["cancelled"], true);
        assert!(token.is_cancelled());

        let finished = result_state(json!({"job_id": done_id}), &state)
            .await
            .unwrap();
        assert_eq!(finished["view_transform"]["gamma"], 2.2);
        assert!(finished["images"]["fused"].is_string());
    });
}

#[test]
fn work_commands_return_busy_immediately_while_job_is_active() {
    let state = AppState::default();
    let (active_id, _) = lock(&state.0.jobs).enqueue().unwrap();
    lock(&state.0.jobs).start(&active_id).unwrap();

    tauri::async_runtime::block_on(async {
        let _work_guard = Arc::clone(&state.0.work).lock_owned().await;
        let err = with_work(state.clone(), |_| Ok(json!({"ok": true})))
            .await
            .unwrap_err();
        assert_eq!(err, "A process job is already running");
        assert_eq!(*lock(&state.0.pending), 0);
    });
}

#[test]
fn concurrent_renders_do_not_let_older_view_overwrite_newer_view() {
    let state = AppState::default();
    let (id, _) = lock(&state.0.jobs).enqueue().unwrap();
    lock(&state.0.jobs).finish(&id, Ok(completed()));

    let (rev1, _) = lock(&state.0.jobs).begin_render(&id).unwrap();
    let (rev2, _) = lock(&state.0.jobs).begin_render(&id).unwrap();
    assert!(lock(&state.0.jobs).check_render(&id, rev1).is_err());
    assert!(lock(&state.0.jobs).check_render(&id, rev2).is_ok());

    tauri::async_runtime::block_on(async {
        let guard = Arc::clone(&state.0.render_work).lock_owned().await;
        let older_state = state.clone();
        let older_id = id.clone();
        let older = tauri::async_runtime::spawn(async move {
            render_state(
                json!({"job_id": older_id, "view_transform": {"gamma": 1.5, "brightness": 0.0, "contrast": 1.0}}),
                older_state,
            )
            .await
        });
        while lock(&state.0.jobs).get(&id).unwrap().render_revision == rev2 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let newer_state = state.clone();
        let newer_id = id.clone();
        let newer = tauri::async_runtime::spawn(async move {
            render_state(
                json!({"job_id": newer_id, "view_transform": {"gamma": 3.0, "brightness": 0.2, "contrast": 1.5}}),
                newer_state,
            )
            .await
        });
        while lock(&state.0.jobs).get(&id).unwrap().render_revision == rev2 + 1 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(guard);

        let older_res = older.await.unwrap();
        let newer_res = newer.await.unwrap();
        assert!(older_res.is_err());
        assert!(newer_res.is_ok());

        let final_result = result_state(json!({"job_id": id}), &state).await.unwrap();
        assert_eq!(final_result["view_transform"]["gamma"], 3.0);
        assert_eq!(final_result["view_transform"]["brightness"], 0.2);
        assert_eq!(final_result["view_transform"]["contrast"], 1.5);
    });
}

#[test]
fn default_request_without_gpu_uses_one_drizzle_iteration() {
    let paths = fixture_paths();
    {
        let state = AppState::default();
        let (id, token) = lock(&state.0.jobs).enqueue().unwrap();
        let request = request(json!({
            "paths": paths,
            "use_opencl": false,
            "sr_ratio": 2.0,
            "target_roi": [9, 11, 64, 52]
        })).unwrap();
        let completed = run_job(&state, &id, &token, request).unwrap();
        let metrics = &completed.display.report["metrics"];
        assert_eq!(metrics["fusion"], "demosaic_drizzle");
        assert_eq!(metrics["ibp_iterations"], 1);
        assert_eq!(metrics["fusion_reason"], "auto: GPU disabled");
    }
}

#[test]
fn automatic_map_requires_hardware_and_memory_and_respects_explicit_solver() {
    let roi = raw_sr_engine::Roi { x: 0, y: 0, width: 64, height: 52 };
    let auto = request(json!({"paths": [], "fusion": "auto"})).unwrap();
    for (gpu, expected) in [
        (None, Solver::DrizzleIbp),
        (Some(false), Solver::DrizzleIbp),
        (Some(true), Solver::PreciseMap),
    ] {
        assert_eq!(select_solver(&auto, roi, 4, true, || gpu).0, expected);
    }
    assert_eq!(select_solver(&auto, roi, 10_000, true, || panic!()).0, Solver::DrizzleIbp);
    assert_eq!(select_solver(&auto, roi, 4, false, || panic!()).0, Solver::DrizzleIbp);
    for blocked in [json!({"paths": [], "use_opencl": false}), json!({"paths": [], "sr_ratio": 3.0})] {
        let blocked = request(blocked).unwrap();
        assert_eq!(select_solver(&blocked, roi, 4, true, || panic!()).0, Solver::DrizzleIbp);
    }
    for (fusion, expected) in [("map", Solver::PreciseMap), ("demosaic_drizzle", Solver::DrizzleIbp)] {
        let explicit = request(json!({"paths": [], "fusion": fusion})).unwrap();
        assert_eq!(select_solver(&explicit, roi, 4, true, || panic!()).0, expected);
    }
}

#[test]
fn only_automatic_map_retries_on_gpu_or_memory_failure() {
    let options = ProcessOptions::default();
    for error in [EngineError::Memory, EngineError::Gpu("device lost".into())] {
        let mut first_error = Some(error);
        let ((), solver, reason) = solve_with_fallback(options.clone(), true, "", |options| {
            if let Some(error) = first_error.take() {
                assert_eq!(options.acceleration, Acceleration::RequireGpu);
                return Err(error);
            }
            assert_eq!(options.acceleration, Acceleration::Cpu);
            assert_eq!(options.iterations, Some(1));
            Ok(())
        }).unwrap();
        assert_eq!(solver, Solver::DrizzleIbp);
        assert!(reason.contains("MAP failed"));
    }
    assert!(matches!(solve_with_fallback::<()>(options.clone(), false, "", |options| {
        assert_eq!(options.solver, Solver::PreciseMap);
        Err(EngineError::Memory)
    }), Err(EngineError::Memory)));
    assert!(matches!(solve_with_fallback::<()>(options, true, "", |_| Err(EngineError::Cancelled)),
        Err(EngineError::Cancelled)));
}

fn python_and_rust_difference(series: &str, fusion: &str) -> f32 {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let paths: Vec<_> = (0..4)
        .map(|i| root.join(format!("tests/fixtures/tauri_parity/{series}-{i}.dng")).to_string_lossy().into_owned())
        .collect();
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("python.f32");
    let result = std::process::Command::new(root.join("venv/bin/python"))
        .arg(root.join("scripts/compare_default_python.py"))
        .arg(fusion)
        .arg(&output)
        .args(&paths)
        .env("PYTHONPATH", &root)
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let expected: Vec<f32> = fs::read(output).unwrap().chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let state = AppState::default();
    let (id, token) = lock(&state.0.jobs).enqueue().unwrap();
    let request = request(json!({
        "paths": paths, "sr_ratio": 2.0, "target_roi": [9, 11, 64, 52], "fusion": fusion
    })).unwrap();
    let completed = run_job(&state, &id, &token, request).unwrap();
    let actual = completed.image.pixels.as_flattened();
    assert_eq!(actual.len(), expected.len());
    let max = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("{series} {fusion}: max linear RGB difference {max}");
    max
}

#[test]
#[ignore = "requires Python reference environment"]
fn drizzle_request_matches_python_drizzle_on_the_stable_burst() {
    assert!(python_and_rust_difference("textured", "demosaic_drizzle") <= 0.0015);
}

#[test]
#[ignore = "requires Python reference environment"]
fn measure_solver_and_burst_differences_from_python() {
    for series in ["capture", "textured"] {
        for fusion in ["demosaic_drizzle", "map"] {
            assert!(python_and_rust_difference(series, fusion).is_finite());
        }
    }
}

#[test]
#[ignore = "known quality gate; requires Python reference environment"]
fn default_request_improves_on_single_frame_against_analytic_scene() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let paths = fixture_paths();
    let temp = tempfile::tempdir().unwrap();
    let reference = std::process::Command::new(root.join("venv/bin/python"))
        .arg(root.join("scripts/measure_migration_quality.py"))
        .env("PYTHONPATH", &root)
        .env("RAW_SR_QUALITY_DIR", temp.path())
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
    let read = |name: &str| -> Vec<f32> {
        fs::read(temp.path().join(format!("{name}.f32"))).unwrap()
            .chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect()
    };
    let truth = read("truth");
    let baseline = read("bicubic");
    let state = AppState::default();
    let (id, token) = lock(&state.0.jobs).enqueue().unwrap();
    let request = request(json!({
        "paths": paths,
        "sr_ratio": 2.0,
        "target_roi": [9, 11, 64, 52]
    })).unwrap();
    let completed = run_job(&state, &id, &token, request).unwrap();
    let actual = completed.image.pixels.as_flattened();
    assert_eq!(actual.len(), truth.len());
    let mse = |image: &[f32]| -> f64 {
        let mut sum = 0.0;
        let mut count = 0;
        for y in 8..96 {
            for x in 8..120 {
                for c in 0..3 {
                    let i = (y * 128 + x) * 3 + c;
                    sum += (f64::from(image[i]) - f64::from(truth[i])).powi(2);
                    count += 1;
                }
            }
        }
        sum / count as f64
    };
    let (baseline_mse, rust_mse) = (mse(&baseline), mse(actual));
    eprintln!("analytic-scene PSNR bicubic {:.4} dB, Rust default {:.4} dB", -10.0 * baseline_mse.log10(), -10.0 * rust_mse.log10());
    assert!(rust_mse < baseline_mse, "default did not improve ground-truth MSE");
}

#[test]
fn processes_and_renders_the_four_real_dng_fixture_files() {
    let state = AppState::default();
    let paths = fixture_paths();
    let (id, token) = lock(&state.0.jobs).enqueue().unwrap();
    let completed = run_job(&state, &id, &token, options(&paths)).unwrap();
    lock(&state.0.jobs).finish(&id, Ok(completed));
    let mut jobs = lock(&state.0.jobs);
    let job = jobs.ready(&id).unwrap();
    let display = job.display.as_ref().unwrap();
    let images = job.images.as_ref().unwrap();
    let output = display.result(ViewSettings::default(), images);
    assert_eq!(output["report"]["hr_shape"], json!([104, 128, 3]));
    assert_eq!(output["report"]["total_frames"], 4);
    assert!(output["report"]["used_frames"].as_u64().unwrap() >= 2);
    assert_eq!(
        output["alignment"]["per_frame"].as_array().unwrap().len(),
        4
    );
    assert_eq!(output["view_transform"]["gamma"], 2.2);
    let rendered = display
        .render(request(json!({"brightness": -0.1, "gamma": 1.8})).unwrap())
        .unwrap();
    assert_ne!(rendered["fused"], output["images"]["fused"]);
    assert_ne!(rendered["before"], output["images"]["before"]);
    assert!(jobs.exportable(&id).is_ok());
}

#[test]
#[ignore = "requires a hardware GPU and a RAW burst directory in RAW_SR_BURST"]
fn default_request_uses_map_on_a_real_burst_with_hardware_gpu() {
    let mut paths: Vec<_> = fs::read_dir(std::env::var("RAW_SR_BURST").unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("dng")))
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    paths.sort();
    let state = AppState::default();
    let (id, token) = lock(&state.0.jobs).enqueue().unwrap();
    let request = request(json!({"paths": paths, "target_roi": [1936, 1024, 384, 384]})).unwrap();
    let completed = run_job(&state, &id, &token, request).unwrap();
    let metrics = &completed.display.report["metrics"];
    eprintln!("{}", serde_json::to_string_pretty(&completed.display.report).unwrap());
    assert_eq!(metrics["fusion"], "map");
    assert_eq!(metrics["fusion_reason"], "auto: 2x with hardware GPU");
    assert_eq!(metrics["backend"], "gpu");
    assert!(metrics["gpu_device"].is_string());
    let pixels = completed.image.pixels.len();
    lock(&state.0.jobs).finish(&id, Ok(completed));
    let directory = Scratch::new();
    let output = directory.0.canonicalize().unwrap().join("master.tiff");
    let target = ExportTarget::choose(output.clone(), |_| false).unwrap().unwrap();
    lock(&state.0.exports).authorize(target);
    tauri::async_runtime::block_on(export_state(
        json!({"job_id": id, "kind": "master", "output_path": output}),
        state,
    )).unwrap();
    assert_eq!(image::open(&output).unwrap().as_rgb16().unwrap().pixels().len(), pixels);
}

#[test]
fn capabilities_payload_reflects_usable_adapter_state() {
    let cpu = capabilities_payload(None);
    assert_eq!(cpu["wgpu"], false);
    assert_eq!(cpu["wgpu_device"], json!(null));
    assert_eq!(cpu["opencl"], false);
    assert_eq!(cpu["opencl_device"], json!(null));
    assert_eq!(cpu["engine_status"]["gate_decision"], "cpu");
    assert_eq!(cpu["engine_status"]["backend"], "cpu");
    assert_eq!(cpu["engine_status"]["gpu_device"], json!(null));

    let gpu = capabilities_payload(Some("NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)"));
    assert_eq!(gpu["wgpu"], true);
    assert_eq!(gpu["wgpu_device"], "NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)");
    assert_eq!(gpu["opencl"], true);
    assert_eq!(gpu["opencl_device"], "NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)");
    assert_eq!(gpu["engine_status"]["gate_decision"], "gpu");
    assert_eq!(gpu["engine_status"]["backend"], "wgpu");
    assert_eq!(gpu["engine_status"]["gpu_device"], "NVIDIA GeForce RTX 3050 Laptop GPU (Vulkan)");
}

#[test]
fn app_state_does_not_report_software_adapter_as_gpu() {
    if std::env::var_os("RAW_SR_TAURI_SOFTWARE_GPU_PROBE").is_some() {
        let state = AppState::default();
        assert_eq!(
            state.adapter(),
            None,
            "AppState must not expose a software adapter as a usable GPU"
        );
        let caps = tauri::async_runtime::block_on(capabilities_state(json!({}), state)).unwrap();
        assert_eq!(caps["wgpu"], false);
        assert_eq!(caps["opencl"], false);
        assert_eq!(caps["engine_status"]["gate_decision"], "cpu");
        assert_eq!(caps["engine_status"]["backend"], "cpu");
        assert_eq!(caps["engine_status"]["gpu_device"], json!(null));
        return;
    }
    let exe = std::env::current_exe().expect("test executable path");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "processing::tests::app_state_does_not_report_software_adapter_as_gpu",
            "--nocapture",
        ])
        .env("RAW_SR_TAURI_SOFTWARE_GPU_PROBE", "1")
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
