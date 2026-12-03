use std::fmt::{Display, Formatter};

pub type Result<T> = std::result::Result<T, ColorPipeError>;

#[derive(Debug, Clone, PartialEq)]
pub enum ColorPipeError {
    InvalidConfig(String),
    InvalidPixel(String),
    InvalidImage(String),
    InvalidProfile(String),
    SingularMatrix,
    Decode(String),
    Encode(String),
    ResourceLimit { resource: &'static str, limit: usize, requested: usize },
    Render(String),
    InjectedFailure { tile_id: usize },
    StageFailure { stage: usize },
}

impl Display for ColorPipeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(v) => write!(f, "invalid configuration: {v}"),
            Self::InvalidPixel(v) => write!(f, "invalid pixel: {v}"),
            Self::InvalidImage(v) => write!(f, "invalid image: {v}"),
            Self::InvalidProfile(v) => write!(f, "invalid color profile: {v}"),
            Self::SingularMatrix => write!(f, "matrix is singular or numerically unstable"),
            Self::Decode(v) => write!(f, "decode error: {v}"),
            Self::Encode(v) => write!(f, "encode error: {v}"),
            Self::ResourceLimit { resource, limit, requested } => {
                write!(f, "resource limit exceeded for {resource}: {requested} > {limit}")
            }
            Self::Render(v) => write!(f, "render error: {v}"),
            Self::InjectedFailure { tile_id } => write!(f, "injected failure at tile {tile_id}"),
            Self::StageFailure { stage } => write!(f, "injected failure in filter stage {stage}"),
        }
    }
}

impl std::error::Error for ColorPipeError {}

