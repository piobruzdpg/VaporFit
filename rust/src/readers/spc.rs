use std::fs;
use std::path::Path;

use super::{linspace, sanitize_and_sort, SpectrumData};

fn read_i16_le(buf: &[u8], off: usize) -> Result<i16, String> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or("Unexpected end of SPC file (i16)")?
        .try_into()
        .unwrap();
    Ok(i16::from_le_bytes(b))
}

fn read_i32_le(buf: &[u8], off: usize) -> Result<i32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or("Unexpected end of SPC file (i32)")?
        .try_into()
        .unwrap();
    Ok(i32::from_le_bytes(b))
}

fn read_f32_le(buf: &[u8], off: usize) -> Result<f32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or("Unexpected end of SPC file (f32)")?
        .try_into()
        .unwrap();
    Ok(f32::from_le_bytes(b))
}

fn read_f64_le(buf: &[u8], off: usize) -> Result<f64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or("Unexpected end of SPC file (f64)")?
        .try_into()
        .unwrap();
    Ok(f64::from_le_bytes(b))
}

pub fn read_spc(path: &Path) -> Result<Vec<SpectrumData>, String> {
    let content = fs::read(path).map_err(|e| format!("Failed to open SPC file: {e}"))?;
    if content.len() < 512 {
        return Err(format!(
            "SPC file too small for a valid header ({} B)",
            content.len()
        ));
    }

    let ftflgs = content[0];
    let fversn = content[1];

    match fversn {
        0x4B => parse_new_spc(&content, path, ftflgs),
        0x4D => parse_old_spc(&content, path),
        _ => Err(format!("Unsupported SPC format: 0x{:02X}", fversn)),
    }
}

fn parse_new_spc(content: &[u8], path: &Path, ftflgs: u8) -> Result<Vec<SpectrumData>, String> {
    let fexp = content[2] as i8;
    let fnpts = read_i32_le(content, 4)?.max(0) as usize;
    let ffirst = read_f64_le(content, 8)?;
    let flast = read_f64_le(content, 16)?;
    let fnsub = read_i32_le(content, 24)?.max(0) as usize;
    let ffactor = read_f32_le(content, 260)?;
    let multiplier = if ffactor != 0.0 { ffactor as f64 } else { 1.0 };

    let tsprec = (ftflgs & 0x01) != 0;
    let txyxys = (ftflgs & 0x40) != 0;
    let txvals = (ftflgs & 0x80) != 0;

    let mut sub_pos = 512usize;
    let global_x = if !txyxys {
        if txvals {
            let mut x_vec = Vec::with_capacity(fnpts);
            for i in 0..fnpts {
                x_vec.push(read_f32_le(content, 512 + 4 * i)? as f64);
            }
            sub_pos = 512 + 4 * fnpts;
            Some(x_vec)
        } else {
            Some(linspace(ffirst, flast, fnpts))
        }
    } else {
        None
    };

    let base_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spc_spectrum")
        .to_string();
    let path_str = path.to_string_lossy().into_owned();
    let mut spectra_list = Vec::with_capacity(fnsub);

    for sub_idx in 0..fnsub {
        if sub_pos + 32 > content.len() {
            break;
        }

        let sub_exp = content[sub_pos + 1] as i8;
        let sub_npts_raw = read_i32_le(content, sub_pos + 16)?;
        let sub_npts = if sub_npts_raw > 0 {
            sub_npts_raw as usize
        } else {
            fnpts
        };
        let mut dat_pos = sub_pos + 32;

        let is_float = sub_exp == -128 || fexp == -128;
        let exp_val = if sub_exp != 0 {
            sub_exp as i32
        } else {
            fexp as i32
        };

        let mut cur_x = if txyxys {
            let mut x_vec = Vec::with_capacity(sub_npts);
            let scale = 2.0_f64.powi(exp_val - 32);
            for _ in 0..sub_npts {
                x_vec.push((read_i32_le(content, dat_pos)? as f64) * scale);
                dat_pos += 4;
            }
            x_vec
        } else {
            global_x.clone().unwrap_or_default()
        };

        let mut cur_y = Vec::with_capacity(sub_npts);
        if is_float {
            for _ in 0..sub_npts {
                cur_y.push(read_f32_le(content, dat_pos)? as f64);
                dat_pos += 4;
            }
        } else if tsprec {
            let scale = 2.0_f64.powi(exp_val - 16);
            for _ in 0..sub_npts {
                cur_y.push((read_i16_le(content, dat_pos)? as f64) * scale);
                dat_pos += 2;
            }
        } else {
            let scale = 2.0_f64.powi(exp_val - 32);
            for _ in 0..sub_npts {
                cur_y.push((read_i32_le(content, dat_pos)? as f64) * scale);
                dat_pos += 4;
            }
        }

        if multiplier != 1.0 {
            for yv in &mut cur_y {
                *yv *= multiplier;
            }
        }

        sub_pos = dat_pos;
        let spec_name = if fnsub == 1 {
            base_name.clone()
        } else {
            format!("{}_sub{}", base_name, sub_idx + 1)
        };

        if cur_x.len() >= 2 && cur_x[0] < cur_x[cur_x.len() - 1] {
            cur_x.reverse();
            cur_y.reverse();
        }
        let (x_clean, y_clean) = sanitize_and_sort(&cur_x, &cur_y);

        spectra_list.push(SpectrumData {
            wavenumbers: x_clean,
            intensities: y_clean,
            name: spec_name,
            file_path: path_str.clone(),
            file_type: "spc".into(),
        });
    }

    Ok(spectra_list)
}

fn parse_old_spc(content: &[u8], path: &Path) -> Result<Vec<SpectrumData>, String> {
    let oexp = content[2] as i8;
    let onpts = read_f32_le(content, 4)?.max(0.0) as usize;
    let ofirst = read_f32_le(content, 8)? as f64;
    let olast = read_f32_le(content, 12)? as f64;

    let base_x = linspace(ofirst, olast, onpts);
    let mut sub_pos = 256usize;
    let base_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("spc_old")
        .to_string();
    let path_str = path.to_string_lossy().into_owned();
    let mut spectra_list = Vec::new();
    let mut sub_idx = 0usize;

    while sub_pos + 32 < content.len() {
        let sub_exp = content[sub_pos + 1] as i8;
        let sub_npts_raw = read_i32_le(content, sub_pos + 16)?;
        let pts = if sub_npts_raw > 0 {
            sub_npts_raw as usize
        } else {
            onpts
        };

        let dat_pos = sub_pos + 32;
        let y_bytes = 4 * pts;
        if dat_pos + y_bytes > content.len() {
            break;
        }

        let exp = if sub_exp != 0 && sub_exp != -128 {
            sub_exp as i32
        } else {
            oexp as i32
        };

        let mut cur_y = Vec::with_capacity(pts);
        if sub_exp == -128 {
            for i in 0..pts {
                cur_y.push(read_f32_le(content, dat_pos + 4 * i)? as f64);
            }
        } else {
            let scale = 2.0_f64.powi(32 - exp);
            for i in 0..pts {
                let off = dat_pos + 4 * i;
                let signed_val = i32::from_be_bytes([
                    content[off + 1],
                    content[off],
                    content[off + 3],
                    content[off + 2],
                ]);
                cur_y.push((signed_val as f64) / scale);
            }
        }

        sub_pos = dat_pos + y_bytes;
        sub_idx += 1;
        let spec_name = if sub_pos >= content.len() && sub_idx == 1 {
            base_name.clone()
        } else {
            format!("{}_sub{}", base_name, sub_idx)
        };

        let (x_clean, y_clean) = sanitize_and_sort(&base_x, &cur_y);
        spectra_list.push(SpectrumData {
            wavenumbers: x_clean,
            intensities: y_clean,
            name: spec_name,
            file_path: path_str.clone(),
            file_type: "spc".into(),
        });
    }

    Ok(spectra_list)
}