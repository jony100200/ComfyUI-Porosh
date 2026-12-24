//! Porosh native core: the CPU work of Porosh nodes in Rust, called from the ComfyUI node wrappers.
//! Pictures cross the boundary as packed little-endian f32 RGB/RGBA bytes (ComfyUI IMAGE layout, 0..1),
//! and the work runs with the Python interpreter lock released.
use porosh_image::layout::{grid_layout, GridParams};
use porosh_image::resample::{resize_image, Filter};
use porosh_image::{Channels, Image};
use porosh_text::{
    grid_label, grid_theme, labelled_grid, Font, LabelPlacement, LabelledGridParams,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
mod refpack;
mod video_masks;
mod rupokar_http;
use std::sync::{Arc, Mutex};

/// The last font used, kept so each sheet does not re-read and re-parse the file.
static FONT: Mutex<Option<(String, Arc<Font>)>> = Mutex::new(None);

fn font(path: &str) -> PyResult<Arc<Font>> {
    let mut slot = FONT.lock().map_err(err)?;
    if let Some((p, f)) = slot.as_ref() {
        if p == path {
            return Ok(f.clone());
        }
    }
    let f = Arc::new(Font::from_path(path).map_err(err)?);
    *slot = Some((path.to_string(), f.clone()));
    Ok(f)
}

/// The longest side of a finished sheet.
const MAX_SIDE: usize = 8192;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn to_image(bytes: &[u8], width: usize, height: usize, channels: usize) -> PyResult<Image> {
    let kind = match channels {
        3 => Channels::Rgb,
        4 => Channels::Rgba,
        n => return Err(err(format!("pictures need 3 or 4 channels, got {n}"))),
    };
    let n = width * height * channels;
    let data = if bytes.len() == n {
        // 8-bit pictures: a quarter of the bytes to cross the boundary.
        bytes.iter().map(|&b| f32::from(b) / 255.0).collect()
    } else if bytes.len() == n * 4 {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    } else {
        return Err(err(
            "picture bytes match neither u8 nor f32 width x height x channels",
        ));
    };
    Image::new(width, height, kind, data).map_err(err)
}

/// Labelled character sheet: every picture in a grid with its name below and an optional title.
/// pictures: list of (bytes, width, height, channels), bytes u8 or little-endian f32. Returns u8 (bytes, width, height, channels).
#[pyfunction]
#[pyo3(signature = (pictures, names, title, font_path, columns=0, cell_size=768, gap=8, background="grey"))]
#[allow(clippy::too_many_arguments)]
fn character_sheet(
    py: Python<'_>,
    pictures: Vec<(Vec<u8>, usize, usize, usize)>,
    names: Vec<String>,
    title: String,
    font_path: String,
    columns: usize,
    cell_size: usize,
    gap: usize,
    background: &str,
) -> PyResult<(Py<PyBytes>, usize, usize, usize)> {
    let (bg, text) =
        grid_theme(background).ok_or_else(|| err(format!("unknown background '{background}'")))?;
    let (data, w, h, c) = py.allow_threads(|| -> PyResult<(Vec<u8>, usize, usize, usize)> {
        if pictures.is_empty() {
            return Err(err("no pictures"));
        }
        let images = pictures
            .par_iter()
            .map(|(b, w, h, c)| to_image(b, *w, *h, *c))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = GridParams {
            columns,
            cell: cell_size.max(32),
            gap,
            background: bg,
            max_side: MAX_SIDE,
        };
        // Shrink every picture to its cell in parallel; the sheet then only places them.
        let sizes: Vec<(usize, usize)> = images.iter().map(Image::size).collect();
        let cell = grid_layout(&sizes, &grid).map_err(err)?;
        let images = images
            .into_par_iter()
            .map(|img| {
                let (iw, ih) = img.size();
                let k = (cell.cell_width as f64 / iw as f64)
                    .min(cell.cell_height as f64 / ih as f64)
                    .min(1.0);
                let tw = ((iw as f64 * k).round() as usize).clamp(1, cell.cell_width);
                let th = ((ih as f64 * k).round() as usize).clamp(1, cell.cell_height);
                resize_image(&img, tw, th, Filter::Lanczos)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(err)?;
        let labels: Vec<String> = (0..images.len())
            .map(|i| grid_label(names.get(i).map(String::as_str), i, 0, 1))
            .collect();
        let font = font(&font_path)?;
        let params = LabelledGridParams {
            grid,
            labels: LabelPlacement::Below,
            title: title.trim().to_string(),
            text_color: text,
        };
        let (sheet, _) = labelled_grid(&images, &labels, &font, &params).map_err(err)?;
        let (w, h) = sheet.size();
        let c = sheet.channels().count();
        // 8-bit out: the sheet is a finished picture.
        let out: Vec<u8> = sheet
            .data()
            .par_iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((out, w, h, c))
    })?;
    Ok((PyBytes::new(py, &data).unbind(), w, h, c))
}

#[pymodule]
fn porosh_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(character_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(refpack::reference_digest, m)?)?;
    m.add_function(wrap_pyfunction!(video_masks::h3_mask_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(rupokar_http::rupokar_http, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
