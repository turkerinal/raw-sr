use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

const MARKER: &str = "X-RawSr-AppImage=true";
const ICON: &[u8] = include_bytes!("../../resources/icon.png");

pub struct AppImageMenu {
    app_image: String,
    applications: PathBuf,
    entry: PathBuf,
    icon: PathBuf,
}

impl AppImageMenu {
    pub fn new(app_image: String, data_dir: &Path) -> Self {
        let applications = data_dir.join("applications");
        Self {
            app_image,
            entry: applications.join("raw-sr.desktop"),
            applications,
            icon: data_dir.join("icons/hicolor/512x512/apps/raw-sr.png"),
        }
    }

    pub fn current<E: std::fmt::Display>(
        data_dir: impl FnOnce() -> Result<PathBuf, E>,
    ) -> Option<Result<Self, String>> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        let app_image = env::var("APPIMAGE").ok()?;
        if !Path::new(&app_image).is_absolute() {
            return None;
        }
        Some(
            data_dir()
                .map(|data_dir| Self::new(app_image, &data_dir))
                .map_err(|error| error.to_string()),
        )
    }

    pub fn missing(&self) -> io::Result<bool> {
        if self.entry.try_exists()? {
            return Ok(false);
        }
        let entries = match fs::read_dir(&self.applications) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(true),
            Err(error) => return Err(error),
        };
        let exec = quote_exec(&self.app_image);
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("desktop") {
                continue;
            }
            if let Ok(text) = fs::read_to_string(path) {
                if text.lines().any(|line| {
                    line.starts_with("Exec=")
                        && (line.contains(&self.app_image) || line.contains(&exec))
                }) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub fn install(&self) -> io::Result<()> {
        fs::create_dir_all(&self.applications)?;
        let mut entry = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&self.entry)?;
        let result = self
            .write_icon()
            .and_then(|()| entry.write_all(self.entry_text().as_bytes()));
        if result.is_err() {
            drop(entry);
            let _ = fs::remove_file(&self.entry);
        }
        result
    }

    pub fn refresh(&self) -> io::Result<()> {
        let text = match fs::read_to_string(&self.entry) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        if text.lines().any(|line| line == MARKER) {
            let updated = self.entry_text();
            if text != updated || !self.icon.try_exists()? {
                self.write_icon()?;
                fs::write(&self.entry, updated)?;
            }
        }
        Ok(())
    }

    fn write_icon(&self) -> io::Result<()> {
        fs::create_dir_all(self.icon.parent().expect("icon directory"))?;
        fs::write(&self.icon, ICON)
    }

    fn entry_text(&self) -> String {
        [
            "[Desktop Entry]",
            "Type=Application",
            "Name=raw-sr",
            "GenericName=RAW Super-Resolution",
            "GenericName[tr]=RAW Süper Çözünürlük",
            "Comment=Multi-frame super-resolution for handheld RAW bursts",
            "Comment[tr]=Elde çekilmiş RAW serileri için çoklu kare süper çözünürlük",
            &format!("Exec={}", quote_exec(&self.app_image)),
            "Icon=raw-sr",
            "Terminal=false",
            "Categories=Graphics;Photography;",
            "Keywords=RAW;DNG;burst;upscale;denoise;",
            "StartupWMClass=raw-sr",
            MARKER,
            "",
        ]
        .join("\n")
    }
}

fn quote_exec(path: &str) -> String {
    let mut quoted = String::from("\"");
    for ch in path.chars() {
        match ch {
            '\\' => quoted.push_str(r"\\\\"),
            '"' | '`' | '$' => {
                quoted.push_str(r"\\");
                quoted.push(ch);
            }
            '%' => quoted.push_str("%%"),
            '\n' => quoted.push_str(r"\n"),
            '\r' => quoted.push_str(r"\r"),
            '\t' => quoted.push_str(r"\t"),
            _ => quoted.push(ch),
        }
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestData(PathBuf);

    impl TestData {
        fn new() -> Self {
            static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
            let path = env::temp_dir().join(format!(
                "raw-sr-menu-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestData {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn quotes_desktop_exec_path_as_one_argument() {
        assert_eq!(
            quote_exec("/Downloads/raw sr \"$%`\\.AppImage"),
            r#""/Downloads/raw sr \\"\\$%%\\`\\\\.AppImage""#
        );
    }

    #[test]
    fn installs_and_refreshes_owned_launcher_and_icon() {
        let data = TestData::new();
        let menu = AppImageMenu::new("/test/raw-sr.AppImage".into(), &data.0);
        assert!(menu.missing().unwrap());
        menu.install().unwrap();
        assert!(!menu.missing().unwrap());
        assert_eq!(fs::read(&menu.icon).unwrap(), ICON);

        let moved = AppImageMenu::new("/new path/raw-sr.AppImage".into(), &data.0);
        moved.refresh().unwrap();
        let entry = fs::read_to_string(moved.entry).unwrap();
        assert!(entry.contains(r#"Exec="/new path/raw-sr.AppImage""#));
        assert!(entry.lines().any(|line| line == MARKER));
    }

    #[test]
    fn leaves_existing_launchers_in_place() {
        let data = TestData::new();
        let menu = AppImageMenu::new("/test/raw sr.AppImage".into(), &data.0);
        fs::create_dir(&menu.applications).unwrap();
        let desktop = "[Desktop Entry]\nExec=\"/test/raw sr.AppImage\" %F\n";
        let managed = menu.applications.join("manager.desktop");
        fs::write(managed, desktop).unwrap();
        assert!(!menu.missing().unwrap());

        fs::write(&menu.entry, desktop).unwrap();
        assert_eq!(
            menu.install().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        menu.refresh().unwrap();
        assert_eq!(fs::read_to_string(menu.entry).unwrap(), desktop);
    }
}
