//! Error type shared by every operation in the crate.

use std::fmt;

/// Why an operation refused its input.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// A width, height or count that must be positive was zero.
    ZeroSize(&'static str),
    /// Two inputs that must share a size did not.
    SizeMismatch {
        what: &'static str,
        expected: (usize, usize),
        found: (usize, usize),
    },
    /// A pixel buffer whose length does not match its declared size.
    BufferLength { expected: usize, found: usize },
    /// An index or range outside a list or image.
    OutOfRange(String),
    /// Any other bad argument.
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ZeroSize(what) => write!(f, "{what} must not be zero"),
            Error::SizeMismatch {
                what,
                expected,
                found,
            } => write!(
                f,
                "{what}: expected {}x{}, found {}x{}",
                expected.0, expected.1, found.0, found.1
            ),
            Error::BufferLength { expected, found } => {
                write!(f, "pixel buffer has {found} values, expected {expected}")
            }
            Error::OutOfRange(msg) => write!(f, "out of range: {msg}"),
            Error::Invalid(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(msg.into()))
}

pub(crate) fn out_of_range<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::OutOfRange(msg.into()))
}

pub(crate) fn check_same(
    what: &'static str,
    expected: (usize, usize),
    found: (usize, usize),
) -> Result<()> {
    if expected == found {
        Ok(())
    } else {
        Err(Error::SizeMismatch {
            what,
            expected,
            found,
        })
    }
}
