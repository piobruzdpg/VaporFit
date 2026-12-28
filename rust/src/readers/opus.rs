use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::{linspace, sanitize_and_sort, SpectrumData};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockType(u8, u8, u8, u8, u8, u8);

impl BlockType {
    fn from_u32(t: u32) -> Self {
        Self(
            (t & 0x03) as u8,
            ((t >> 2) & 0x03) as u8,
            ((t >> 4) & 0x3F) as u8,
            ((t >> 10) & 0x7F) as u8,
            ((t >> 17) & 0x03) as u8,
            ((t >> 19) & 0x07) as u8,
        )
    }

    fn is_data_status(&self) -> bool {
        self.2 == 1
    }

    fn is_param(&self) -> bool {
        self.2 > 0 || *self == BlockType(0, 0, 0, 0, 0, 1)
    }

    fn is_data(&self) -> bool {
        self.2 == 0 && self.3 != 0 && self.3 != 13 && self.5 != 2 && self.5 != 5
    }

    fn get_data_key(&self) -> Option<String> {
        if !self.is_data() {
            return None;
        }
        let channels = (self.3 / 32) + 1;
        let type_idx = self.3 % 32;
        let base = match type_idx {
            0 | 1 => "",
            2 => "ig",
            3 => "ph",
            4 => "a",
            5 => "t",
            6 => "km",
            7 => "tr",
            8 => "gcig",
            9 => "gcsc",
            10 => "ra",
            11 => "e",
            12 => "r",
            13 => "dir",
            14 => "pw",
            15 => "logr",
            16 => "atr",
            17 => "pas",
            18 => "arit",
            19 => "aria",
            22 => "match",
            other => return Some(format!("_{}", other)),
        };

        let mut key = base.to_string();
        if self.1 == 1 {
            key.push_str("sm");
        } else if self.1 == 2 {
            key.push_str("rf");
        } else if self.1 > 3 {
            key.push_str(&format!("_{}", self.1));
        }
        if channels > 1 {
            key.push_str(&format!("_{}ch", channels));
        }
        if self.5 == 4 {
            key.push_str("_c");
        }
        Some(key)
    }
}

#[derive(Debug, Clone)]
enum ParamVal {
    Int(i32),
    Float(f64),
    Str(String),
}

impl ParamVal {
    fn as_f64(&self) -> Option<f64> {
        match self {
            ParamVal::Float(v) => Some(*v),
            ParamVal::Int(v) => Some(*v as f64),
            ParamVal::Str(s) => s.trim().parse::<f64>().ok(),
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            ParamVal::Int(v) if *v >= 0 => Some(*v as usize),
            ParamVal::Float(v) if *v >= 0.0 => Some(*v as usize),
            _ => None,
        }
    }
}

fn parse_params(bytes: &[u8]) -> HashMap<String, ParamVal> {
    let mut loc = 0usize;
    let mut params = HashMap::new();

    while loc + 8 <= bytes.len() {
        let key = String::from_utf8_lossy(&bytes[loc..loc + 3]).to_ascii_lowercase();
        if key == "end" {
            break;
        }
        let dtype_code = i16::from_le_bytes([bytes[loc + 4], bytes[loc + 5]]);
        let val_words = i16::from_le_bytes([bytes[loc + 6], bytes[loc + 7]]).max(0) as usize;
        let val_size = val_words * 2;
        let data_start = loc + 8;

        if data_start + val_size > bytes.len() {
            break;
        }

        let val = match dtype_code {
            0 if val_size >= 4 => {
                let v = i32::from_le_bytes(bytes[data_start..data_start + 4].try_into().unwrap());
                Some(ParamVal::Int(v))
            }
            1 if val_size >= 8 => {
                let v = f64::from_le_bytes(bytes[data_start..data_start + 8].try_into().unwrap());
                Some(ParamVal::Float(v))
            }
            _ => {
                let slice = &bytes[data_start..data_start + val_size];
                let s: String = slice
                    .iter()
                    .take_while(|&&b| b != 0)
                    .map(|&b| b as char)
                    .collect();
                Some(ParamVal::Str(s))
            }
        };

        if let Some(v) = val {
            params.insert(key, v);
        }
        loc += val_size + 8;
    }

    params
}

fn parse_f32_vec(bytes: &[u8]) -> Vec<f64> {
    let count = bytes.len() / 4;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * 4;
        let v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        out.push(v as f64);
    }
    out
}

pub fn read_opus(path: &Path) -> Result<Vec<SpectrumData>, String> {
    let filebytes = fs::read(path).map_err(|e| format!("Failed to open OPUS file: {e}"))?;

    if filebytes.len() < 500 || &filebytes[0..4] != b"\n\n\xfe\xfe" {
        return Err(format!(
            "File '{}' is not a valid Bruker OPUS binary file.",
            path.display()
        ));
    }

    let dir_start = i32::from_le_bytes(filebytes[12..16].try_into().unwrap()).max(0) as usize;
    let max_blocks = i32::from_le_bytes(filebytes[16..20].try_into().unwrap()).max(0) as usize;
    let dir_end = (dir_start + max_blocks * 12).min(filebytes.len());

    let mut raw_blocks = Vec::new();
    let mut loc = dir_start;
    while loc + 12 <= dir_end {
        let t_int = u32::from_le_bytes(filebytes[loc..loc + 4].try_into().unwrap());
        let s_int = i32::from_le_bytes(filebytes[loc + 4..loc + 8].try_into().unwrap()).max(0) as usize;
        let start = i32::from_le_bytes(filebytes[loc + 8..loc + 12].try_into().unwrap()).max(0) as usize;
        loc += 12;

        if start > 0 {
            let size = s_int * 4;
            if start + size <= filebytes.len() {
                raw_blocks.push((BlockType::from_u32(t_int), &filebytes[start..start + size]));
            }
        } else {
            break;
        }
    }

    let mut status_blocks: Vec<(BlockType, HashMap<String, ParamVal>)> = Vec::new();
    let mut data_blocks: Vec<(BlockType, Vec<f64>)> = Vec::new();

    for (btype, bslice) in raw_blocks {
        if btype.is_data_status() {
            status_blocks.push((btype, parse_params(bslice)));
        } else if btype.is_param() {
            let _ = parse_params(bslice);
        } else if btype.is_data() {
            data_blocks.push((btype, parse_f32_vec(bslice)));
        }
    }

    let mut matched: HashMap<String, (Vec<f64>, HashMap<String, ParamVal>)> = HashMap::new();
    for (dtype, dvec) in data_blocks {
        if let Some((_, sparams)) = status_blocks.iter().find(|(stype, _)| {
            stype.0 == dtype.0
                && stype.1 == dtype.1
                && stype.3 == dtype.3
                && stype.4 == dtype.4
                && stype.5 == dtype.5
        }) {
            if let Some(key) = dtype.get_data_key() {
                matched.insert(key, (dvec, sparams.clone()));
            }
        }
    }

    let preferred_keys = [
        "a", "ab", "atr", "tr", "re", "rf", "sc", "sm", "a_2", "atr_2", "tr_2", "r", "km",
    ];

    let chosen_key = preferred_keys
        .iter()
        .find(|&&k| matched.contains_key(k))
        .map(|&s| s.to_string())
        .or_else(|| matched.keys().next().cloned())
        .ok_or_else(|| format!("No spectral data blocks found in OPUS file: {}", path.display()))?;

    let (d_data, s_params) = matched.remove(&chosen_key).unwrap();
    let npt = s_params
        .get("npt")
        .and_then(|v| v.as_usize())
        .unwrap_or(d_data.len())
        .min(d_data.len());
    let fxv = s_params
        .get("fxv")
        .and_then(|v| v.as_f64())
        .unwrap_or(4000.0);
    let lxv = s_params
        .get("lxv")
        .and_then(|v| v.as_f64())
        .unwrap_or(400.0);
    let csf = s_params.get("csf").and_then(|v| v.as_f64()).unwrap_or(1.0);

    let y_raw: Vec<f64> = d_data[..npt].iter().map(|&v| v * csf).collect();
    let x_raw = linspace(fxv, lxv, npt);
    let (x_clean, y_clean) = sanitize_and_sort(&x_raw, &y_raw);

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("opus_spectrum")
        .to_string();

    Ok(vec![SpectrumData {
        wavenumbers: x_clean,
        intensities: y_clean,
        name,
        file_path: path.to_string_lossy().into_owned(),
        file_type: "opus".into(),
    }])
}