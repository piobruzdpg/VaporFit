pub mod omnic;
pub mod opus;
pub mod spc;

use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SpectrumData {
    pub wavenumbers: Vec<f64>,
    pub intensities: Vec<f64>,
    pub name: String,
    pub file_path: String,
    #[allow(dead_code)]
    pub file_type: String,
}

pub fn sanitize_and_sort(x: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut pairs: Vec<(f64, f64)> = x
        .iter()
        .copied()
        .zip(y.iter().copied())
        .filter(|(xv, yv)| xv.is_finite() && yv.is_finite())
        .collect();

    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let x_clean = pairs.iter().map(|p| p.0).collect();
    let y_clean = pairs.iter().map(|p| p.1).collect();
    (x_clean, y_clean)
}

pub fn linspace(start: f64, end: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (end - start) / ((num - 1) as f64);
    (0..num).map(|i| start + (i as f64) * step).collect()
}

pub fn read_spectrum_file<P: AsRef<Path>>(path: P) -> Result<Vec<SpectrumData>, String> {
    let path_ref = path.as_ref();
    let path_str = path_ref.to_string_lossy().into_owned();
    let ext = path_ref
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let is_opus_ext = ext == "opus" || (!ext.is_empty() && ext.chars().all(|c| c.is_ascii_digit()));

    if is_opus_ext {
        opus::read_opus(path_ref)
    } else if ext == "spc" {
        spc::read_spc(path_ref)
    } else if ext == "spa" || ext == "spg" {
        omnic::read_omnic(path_ref)
    } else {
        read_ascii_table(path_ref, &path_str, &ext)
    }
}

fn read_ascii_table(path: &Path, path_str: &str, ext: &str) -> Result<Vec<SpectrumData>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read text file '{}': {e}", path.display()))?;

    let mut x_raw = Vec::new();
    let mut y_raw = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('"') {
            continue;
        }

        let parts: Vec<&str> = if trimmed.contains(';') {
            trimmed.split(';').collect()
        } else if trimmed.contains('\t') {
            trimmed.split('\t').collect()
        } else if trimmed.contains(',') {
            trimmed.split(',').collect()
        } else {
            trimmed.split_whitespace().collect()
        };

        if parts.len() < 2 {
            continue;
        }

        let x_str = parts[0].trim().replace(',', ".");
        let y_str = parts[1].trim().replace(',', ".");

        if let (Ok(xv), Ok(yv)) = (x_str.parse::<f64>(), y_str.parse::<f64>()) {
            x_raw.push(xv);
            y_raw.push(yv);
        }
    }

    if x_raw.len() < 2 {
        return Err(format!(
            "File '{}' does not contain valid numeric X, Y data.",
            path.display()
        ));
    }

    let (x_clean, y_clean) = sanitize_and_sort(&x_raw, &y_raw);
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spectrum")
        .to_string();

    Ok(vec![SpectrumData {
        wavenumbers: x_clean,
        intensities: y_clean,
        name,
        file_path: path_str.to_string(),
        file_type: if ext.is_empty() {
            "ascii".into()
        } else {
            ext.to_string()
        },
    }])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_and_sort_orders_descending_and_drops_nan() {
        let x = [400.0, f64::NAN, 1000.0, 700.0];
        let y = [1.0, 2.0, 3.0, f64::INFINITY];
        let (xs, ys) = sanitize_and_sort(&x, &y);
        assert_eq!(xs, vec![1000.0, 400.0]);
        assert_eq!(ys, vec![3.0, 1.0]);
    }

    #[test]
    fn ascii_reader_parses_semicolon_polish_decimal_and_headers() {
        let dir = std::env::temp_dir().join("vaporfit_test_ascii.dpt");
        std::fs::write(&dir, "Wavenumber;Absorbance\n# comment\n400,5;0,12\n401,5;0,25\n").unwrap();
        let specs = read_spectrum_file(&dir).unwrap();
        std::fs::remove_file(&dir).ok();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].wavenumbers, vec![401.5, 400.5]);
        assert_eq!(specs[0].intensities, vec![0.25, 0.12]);
    }
}