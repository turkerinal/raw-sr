pub mod alignment;
pub mod export;
pub mod raw;
pub mod sr;

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("operation cancelled")]
    Cancelled,
    #[error("requested image or burst exceeds the engine memory limit")]
    Memory,
    #[error("GPU error: {0}")]
    Gpu(String),
    #[error("{0}")]
    Invalid(String),
    #[error("RAW error: {0}")]
    Raw(String),
    #[error("image encoding error: {0}")]
    Encoding(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Clone, Default, Debug)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Decode,
    Align,
    Fuse,
    Refine,
    Solve,
    Complete,
}

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub fraction: f32,
    pub stage: Stage,
}

#[derive(Clone, Copy)]
pub struct Control<'a> {
    token: Option<&'a CancellationToken>,
    callback: Option<&'a (dyn Fn(Progress) + Sync)>,
    start: f32,
    end: f32,
}

impl Default for Control<'_> {
    fn default() -> Self {
        Self {
            token: None,
            callback: None,
            start: 0.0,
            end: 1.0,
        }
    }
}

impl<'a> Control<'a> {
    pub fn new(token: &'a CancellationToken, callback: &'a (impl Fn(Progress) + Sync)) -> Self {
        Self {
            token: Some(token),
            callback: Some(callback),
            ..Self::default()
        }
    }

    pub fn check(&self) -> Result<()> {
        if self.token.is_some_and(CancellationToken::is_cancelled) {
            return Err(EngineError::Cancelled);
        }
        Ok(())
    }

    pub(crate) fn report(&self, stage: Stage, fraction: f32) -> Result<()> {
        self.check()?;
        if let Some(callback) = self.callback {
            callback(Progress {
                fraction: self.start + (self.end - self.start) * fraction.clamp(0.0, 1.0),
                stage,
            });
        }
        self.check()
    }

    pub(crate) fn range(&self, start: f32, end: f32) -> Self {
        let span = self.end - self.start;
        Self {
            start: self.start + span * start,
            end: self.start + span * end,
            ..*self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Roi {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Roi {
    pub fn full(width: u32, height: u32) -> Self {
        Self { x: 0, y: 0, width, height }
    }

    pub fn intersect_image(self, width: u32, height: u32) -> Result<Self> {
        let width = self.width.min(width.saturating_sub(self.x));
        let height = self.height.min(height.saturating_sub(self.y));
        if width == 0 || height == 0 {
            return Err(EngineError::Invalid("ROI does not intersect the image".into()));
        }
        Ok(Self { width, height, ..self })
    }
}

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[f32; 3]>,
}

impl RgbImage {
    pub fn validate(&self) -> Result<()> {
        if self.width == 0
            || self.height == 0
            || self.width.checked_mul(self.height) != Some(self.pixels.len())
            || u32::try_from(self.width).is_err()
            || u32::try_from(self.height).is_err()
        {
            return Err(EngineError::Invalid("invalid RGB image dimensions".into()));
        }
        Ok(())
    }
}

pub use export::ViewTransform;
