#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod menu_entry;
mod processing;

use tauri::Manager;

fn appimage_menu(app: &tauri::AppHandle) -> Result<Option<menu_entry::AppImageMenu>, String> {
    menu_entry::AppImageMenu::current(|| app.path().data_dir()).transpose()
}

#[tauri::command]
fn menu_entry_missing(app: tauri::AppHandle) -> Result<bool, String> {
    let Some(menu) = appimage_menu(&app)? else {
        return Ok(false);
    };
    menu.missing().map_err(|error| error.to_string())
}

#[tauri::command]
fn install_menu_entry(app: tauri::AppHandle) -> Result<(), String> {
    let menu = appimage_menu(&app)?.ok_or("Not running from an AppImage")?;
    menu.install().map_err(|error| error.to_string())
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg(target_os = "linux")]
fn disable_dmabuf_renderer() {
    const NAME: &str = "WEBKIT_DISABLE_DMABUF_RENDERER";
    if std::env::var_os(NAME).is_none() {
        std::env::set_var(NAME, "1");
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    disable_dmabuf_renderer();
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| show_main_window(app)))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(processing::AppState::default())
        .setup(|app| {
            let refresh = appimage_menu(app.handle()).and_then(|menu| {
                menu.map_or(Ok(()), |menu| menu.refresh().map_err(|e| e.to_string()))
            });
            if let Err(error) = refresh {
                eprintln!("Could not refresh the application menu entry: {error}");
            }
            let window = app.get_webview_window("main").expect("main window");
            #[cfg(not(target_os = "macos"))]
            window.set_decorations(false)?;
            window.show()?;
            Ok(())
        })
        .on_window_event(|_window, _event| {
            #[cfg(target_os = "macos")]
            if let tauri::WindowEvent::CloseRequested { api, .. } = _event {
                if _window.hide().is_ok() {
                    api.prevent_close();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            processing::health,
            processing::capabilities,
            processing::add_files,
            processing::analyze,
            processing::process,
            processing::job_status,
            processing::cancel,
            processing::result,
            processing::render,
            processing::choose_tiff,
            processing::export,
            processing::reveal_export,
            processing::quality,
            menu_entry_missing,
            install_menu_entry,
        ])
        .build(tauri::generate_context!())
        .expect("error while building raw-sr")
        .run(|_app, _event| {
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen { .. } = _event {
                show_main_window(_app);
            }
        });
}
