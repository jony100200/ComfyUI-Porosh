//! The one error type of the crate.

use std::fmt;

/// Why text could not be measured or drawn.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The font file could not be read or is not a font.
    Font(String),
    /// A size, colour or other argument that cannot be used.
    Invalid(String),
    /// An image operation refused its input.
    Image(porosh_image::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Font(problem) => write!(f, "font: {problem}"),
            Error::Invalid(problem) => write!(f, "invalid argument: {problem}"),
            Error::Image(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<porosh_image::Error> for Error {
    fn from(error: porosh_image::Error) -> Self {
        Error::Image(error)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn invalid<T>(problem: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(problem.into()))
}
