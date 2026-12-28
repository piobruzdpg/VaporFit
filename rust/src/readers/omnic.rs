use std::fs;
use std::path::Path;

use super::{linspace, sanitize_and_sort, SpectrumData};

struct OmnicHeaderInfo {
    firstx: f64,
    lastx: f64,
}

fn parse_omnic_header(content: &[u8], pos: usize) -> OmnicHeaderInfo {
    let mut info = OmnicHeaderInfo {
        firstx: 4000.0,
        lastx: 400.0,
    };
    if pos + 208 <= content.len() {
        let firstx = f32::from_le_bytes(content[pos + 16..pos + 20].try_into().unwrap()) as f64;
        let lastx = f32::from_le_bytes(content[pos + 20..pos + 24].try_into().unwrap()) as f64;
        if firstx.is_finite() && lastx.is_finite() {
            info.firstx = firstx;
            info.lastx = lastx;
        }
    }
    info
}

pub fn read_omnic(path: &Path) -> Result<Vec<SpectrumData>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "spa" => read_spa(path),
        "spg" => read_spg(path),
        _ => Err(format!("Unsupported OMNIC file extension: .{ext}")),
    }
}

fn read_spa(path: &Path) -> Result<Vec<SpectrumData>, String> {
    let content = fs::read(path).map_err(|e| format!("Failed to open .spa file: {e}"))?;
    if content.len() < 300 {
        return Err(format!("Corrupted .spa file: {}", path.display()));
    }

    let mut pos = 304usize;
    let mut info: Option<OmnicHeaderInfo> = None;
    let mut y_raw: Option<Vec<f64>> = None;

    while pos + 10 <= content.len() {
        let key = content[pos];
        if (key == 0 || key == 1) && pos > 304 {
            break;
        }
        if key == 2 {
            let pos_header = u32::from_le_bytes(content[pos + 2..pos + 6].try_into().unwrap()) as usize;
            if pos_header > 0 && pos_header < content.len() {
                info = Some(parse_omnic_header(&content, pos_header));
            }
        } else if key == 3 {
            let pos_y = u32::from_le_bytes(content[pos + 2..pos + 6].try_into().unwrap()) as usize;
            let size_y = u32::from_le_bytes(content[pos + 6..pos + 10].try_into().unwrap()) as usize;
            if pos_y > 0 && pos_y < content.len() && size_y > 0 {
                let end_y = (pos_y + size_y).min(content.len());
                let chunk = &content[pos_y..end_y];
                let n_floats = chunk.len() / 4;
                let mut ys = Vec::with_capacity(n_floats);
                for i in 0..n_floats {
                    let off = i * 4;
                    ys.push(f32::from_le_bytes(chunk[off..off + 4].try_into().unwrap()) as f64);
                }
                y_raw = Some(ys);
            }
        }
        pos += 16;
    }

    let y_vals = y_raw.ok_or_else(|| format!("No Y data found in .spa file: {}", path.display()))?;
    let (firstx, lastx) = info.map(|i| (i.firstx, i.lastx)).unwrap_or((4000.0, 400.0));
    let x_raw = linspace(firstx, lastx, y_vals.len());
    let (x_clean, y_clean) = sanitize_and_sort(&x_raw, &y_vals);

    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spa_spectrum")
        .to_string();

    Ok(vec![SpectrumData {
        wavenumbers: x_clean,
        intensities: y_clean,
        name,
        file_path: path.to_string_lossy().into_owned(),
        file_type: "spa".into(),
    }])
}

fn read_spg(path: &Path) -> Result<Vec<SpectrumData>, String> {
    let content = fs::read(path).map_err(|e| format!("Failed to open .spg file: {e}"))?;
    if content.len() < 304 {
        return Err(format!(".spg file is too short: {}", path.display()));
    }

    let mut nlines = u16::from_le_bytes([content[294], content[295]]) as usize;
    if nlines == 0 {
        nlines = (content.len() - 304) / 16;
    }

    let mut keys = Vec::with_capacity(nlines);
    let mut pos = 304usize;
    for _ in 0..nlines {
        if pos + 10 > content.len() {
            break;
        }
        keys.push(content[pos]);
        pos += 16;
    }

    let idx_02: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k == 2 { Some(i) } else { None })
        .collect();
    let idx_03: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k == 3 { Some(i) } else { None })
        .collect();

    let nspec = idx_02.len().min(idx_03.len());
    let base_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spg_spectrum")
        .to_string();
    let path_str = path.to_string_lossy().into_owned();
    let mut spectra = Vec::with_capacity(nspec);

    for i in 0..nspec {
        let pos_02 = 304 + 16 * idx_02[i];
        if pos_02 + 6 > content.len() {
            continue;
        }
        let pos_header = u32::from_le_bytes(content[pos_02 + 2..pos_02 + 6].try_into().unwrap()) as usize;
        let info = parse_omnic_header(&content, pos_header);

        let pos_03 = 304 + 16 * idx_03[i];
        if pos_03 + 10 > content.len() {
            continue;
        }
        let pos_y = u32::from_le_bytes(content[pos_03 + 2..pos_03 + 6].try_into().unwrap()) as usize;
        let size_y = u32::from_le_bytes(content[pos_03 + 6..pos_03 + 10].try_into().unwrap()) as usize;

        if pos_y >= content.len() || size_y == 0 {
            continue;
        }
        let end_y = (pos_y + size_y).min(content.len());
        let chunk = &content[pos_y..end_y];
        let n_floats = chunk.len() / 4;
        let mut y_raw = Vec::with_capacity(n_floats);
        for k in 0..n_floats {
            let off = k * 4;
            y_raw.push(f32::from_le_bytes(chunk[off..off + 4].try_into().unwrap()) as f64);
        }

        let x_raw = linspace(info.firstx, info.lastx, y_raw.len());
        let (x_clean, y_clean) = sanitize_and_sort(&x_raw, &y_raw);

        spectra.push(SpectrumData {
            wavenumbers: x_clean,
            intensities: y_clean,
            name: format!("{}_{:02}", base_name, i + 1),
            file_path: path_str.clone(),
            file_type: "spg".into(),
        });
    }

    Ok(spectra)
}