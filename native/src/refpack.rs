use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

/// Bounded streaming SHA-256; no media decode or whole-file allocation.
#[pyfunction]
pub fn reference_digest(py: Python<'_>, path: String, limit: u64) -> PyResult<String> {
    py.allow_threads(|| {
        let mut reader = BufReader::with_capacity(256 * 1024, File::open(Path::new(&path))?);
        let mut hash = Sha256::new();
        let mut total = 0u64;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > limit {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Source exceeds byte budget",
                ));
            }
            hash.update(&buf[..n]);
        }
        Ok(format!("{:x}", hash.finalize()))
    })
}
