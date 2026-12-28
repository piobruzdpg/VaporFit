#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod math;
mod readers;

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use chrono::Local;
use eframe::egui;
use egui_plot::{Corner, Legend, Line, LineStyle, Plot, PlotPoints, Points};
use rfd::FileDialog;

use math::{
    compute_pca, normalize_vec, smoothness_variance, spectral_smoothness_index,
    std_after_smoothing, PcaResult, PreparedAtm,
};
use readers::{read_spectrum_file, SpectrumData};

struct OptimumResult {
    param_list: Vec<usize>,
    std_norm: Vec<f64>,
    cv_norm: Vec<f64>,
    ssi_norm: Vec<f64>,
    min_std: usize,
    min_cv: usize,
    min_ssi: usize,
    sg_poly: usize,
}

struct VaporFitApp {
    // Raw data
    wavenumbers: Option<Vec<f64>>,
    spectra: Vec<SpectrumData>,
    atm_spectra: Vec<SpectrumData>,

    // Filtered and corrected data
    wavenb_filtered: Option<Vec<f64>>,
    spectra_filtered: Vec<Vec<f64>>,
    atm_filtered: Vec<Vec<f64>>,
    corr_spectra: Vec<Vec<f64>>,
    fit_params: Vec<Vec<f64>>, // [spec_idx][atm_idx]

    // Additional analysis results
    optimum_result: Option<OptimumResult>,
    pca_raw: Option<PcaResult>,
    pca_cor: Option<PcaResult>,

    // GUI parameters
    sg_poly_str: String,
    sg_points_str: String,
    min_wavenb_str: String,
    max_wavenb_str: String,
    pc_count_str: String,

    // Window and plot flags
    show_optimum_win: bool,
    show_params_win: bool,
    show_pca_win: bool,
    show_about_win: bool,
    reset_main_plots: bool,
    dark_mode: bool,

    status_msg: String,
    error_msg: Option<String>,
    info_msg: Option<(String, String)>, // (title, body)
}

impl Default for VaporFitApp {
    fn default() -> Self {
        Self {
            wavenumbers: None,
            spectra: Vec::new(),
            atm_spectra: Vec::new(),
            wavenb_filtered: None,
            spectra_filtered: Vec::new(),
            atm_filtered: Vec::new(),
            corr_spectra: Vec::new(),
            fit_params: Vec::new(),
            optimum_result: None,
            pca_raw: None,
            pca_cor: None,
            sg_poly_str: "3".into(),
            sg_points_str: "11".into(),
            min_wavenb_str: "1000".into(),
            max_wavenb_str: "2000".into(),
            pc_count_str: "2".into(),
            show_optimum_win: false,
            show_params_win: false,
            show_pca_win: false,
            show_about_win: false,
            reset_main_plots: false,
            dark_mode: true,
            status_msg: "Ready. Load sample spectra and atmospheric (ATM) reference spectra."
                .into(),
            error_msg: None,
            info_msg: None,
        }
    }
}

impl VaporFitApp {
    fn load_paths(&mut self, paths: Vec<PathBuf>, is_atm: bool) {
        if paths.is_empty() {
            return;
        }
        let mut loaded: Vec<SpectrumData> = Vec::new();
        // When loading new sample spectra, reset the reference X axis so a different
        // wavenumber range/resolution can be loaded without restarting the app.
        let mut ref_x: Option<Vec<f64>> = if is_atm {
            self.wavenumbers.clone()
        } else {
            None
        };

        for path in paths {
            match read_spectrum_file(&path) {
                Ok(specs) => {
                    for spec in specs {
                        if let Some(ref rx) = ref_x {
                            let same_len = spec.wavenumbers.len() == rx.len();
                            let close_vals = same_len
                                && spec
                                    .wavenumbers
                                    .iter()
                                    .zip(rx.iter())
                                    .all(|(a, b)| (a - b).abs() <= 1e-2);
                            if !close_vals {
                                self.error_msg = Some(format!(
                                    "Wavenumber mismatch in file: {}\nAll spectra must have identical range and resolution.",
                                    spec.name
                                ));
                                return;
                            }
                        } else {
                            ref_x = Some(spec.wavenumbers.clone());
                        }
                        loaded.push(spec);
                    }
                }
                Err(e) => {
                    self.error_msg = Some(e);
                    return;
                }
            }
        }

        self.wavenumbers = ref_x;
        self.wavenb_filtered = None;
        self.spectra_filtered.clear();
        self.atm_filtered.clear();
        self.corr_spectra.clear();
        self.fit_params.clear();
        self.pca_raw = None;
        self.pca_cor = None;
        self.reset_main_plots = true;

        if !is_atm {
            self.spectra = loaded;
            self.atm_spectra.clear();
            self.status_msg = format!("Loaded {} sample spectra.", self.spectra.len());
        } else {
            self.atm_spectra = loaded;
            self.status_msg = format!("Loaded {} atmospheric (ATM) spectra.", self.atm_spectra.len());
        }
    }

    fn open_files_dialog(&mut self, is_atm: bool) {
        let files = FileDialog::new()
            .add_filter(
                "FTIR Spectra",
                &[
                    "csv", "CSV", "dpt", "DPT", "spc", "SPC", "opus", "OPUS", "0", "1", "2", "3",
                    "spa", "SPA", "spg", "SPG", "txt", "TXT",
                ],
            )
            .add_filter("All Files", &["*"])
            .pick_files();

        if let Some(mut paths) = files {
            paths.sort();
            self.load_paths(paths, is_atm);
        }
    }

    fn open_folder_dialog(&mut self, is_atm: bool) {
        if let Some(folder) = FileDialog::new().pick_folder() {
            let allowed = [
                "csv", "dpt", "spc", "opus", "spa", "spg", "txt", "0", "1", "2", "3", "4", "5",
            ];
            let mut paths = Vec::new();
            if let Ok(entries) = fs::read_dir(folder) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_file() {
                        let ext = p
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if allowed.contains(&ext.as_str()) {
                            paths.push(p);
                        }
                    }
                }
            }
            paths.sort();
            self.load_paths(paths, is_atm);
        }
    }

    fn get_wavenumber_bounds(&self, wavenb: &[f64]) -> (f64, f64) {
        let min_data = wavenb.iter().copied().fold(f64::INFINITY, f64::min);
        let max_data = wavenb.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let v1 = self.min_wavenb_str.trim().parse::<f64>().unwrap_or(min_data);
        let v2 = self.max_wavenb_str.trim().parse::<f64>().unwrap_or(max_data);
        (v1.min(v2), v1.max(v2))
    }

    fn filter_range(&self) -> Result<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>), String> {
        let wavenb = self
            .wavenumbers
            .as_ref()
            .ok_or("Please load sample spectra first.")?;
        if self.spectra.is_empty() {
            return Err("No sample spectra loaded.".into());
        }
        if self.atm_spectra.is_empty() {
            return Err("Please load atmospheric (ATM) spectra first.".into());
        }

        let (min_wn, max_wn) = self.get_wavenumber_bounds(wavenb);
        let indices: Vec<usize> = wavenb
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| if w >= min_wn && w <= max_wn { Some(i) } else { None })
            .collect();

        if indices.len() < 5 {
            return Err("Selected wavenumber range contains too few data points.".into());
        }

        let wn_f: Vec<f64> = indices.iter().map(|&i| wavenb[i]).collect();
        let spec_f: Vec<Vec<f64>> = self
            .spectra
            .iter()
            .map(|s| indices.iter().map(|&i| s.intensities[i]).collect())
            .collect();
        let atm_f: Vec<Vec<f64>> = self
            .atm_spectra
            .iter()
            .map(|s| indices.iter().map(|&i| s.intensities[i]).collect())
            .collect();

        Ok((wn_f, spec_f, atm_f))
    }

    fn perform_correction(&mut self) {
        let sg_poly: usize = match self.sg_poly_str.trim().parse() {
            Ok(v) => v,
            Err(_) => {
                self.error_msg = Some("Invalid SG polynomial value.".into());
                return;
            }
        };
        let sg_points: usize = match self.sg_points_str.trim().parse() {
            Ok(v) => v,
            Err(_) => {
                self.error_msg = Some("Invalid SG points value.".into());
                return;
            }
        };

        let (wn_f, spec_f, atm_f) = match self.filter_range() {
            Ok(res) => res,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };

        let prepared = match PreparedAtm::new(&atm_f, sg_poly, sg_points) {
            Ok(p) => p,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };

        let mut corr_all = Vec::with_capacity(spec_f.len());
        let mut params_all = Vec::with_capacity(spec_f.len());

        for spec in &spec_f {
            match prepared.fit_and_subtract(spec) {
                Ok(out) => {
                    corr_all.push(out.corrected);
                    params_all.push(out.params);
                }
                Err(e) => {
                    self.error_msg = Some(e);
                    return;
                }
            }
        }

        self.wavenb_filtered = Some(wn_f);
        self.spectra_filtered = spec_f;
        self.atm_filtered = atm_f;
        self.corr_spectra = corr_all;
        self.fit_params = params_all;
        self.pca_raw = None;
        self.pca_cor = None;
        self.reset_main_plots = true;
        self.status_msg = format!(
            "Correction completed for {} spectra (SG poly={}, points={}).",
            self.corr_spectra.len(),
            sg_poly,
            sg_points
        );
    }

    fn find_optimal_sg(&mut self) {
        let sg_poly: usize = match self.sg_poly_str.trim().parse() {
            Ok(v) => v,
            Err(_) => {
                self.error_msg = Some("Invalid SG polynomial value.".into());
                return;
            }
        };
        let sg_points: isize = match self.sg_points_str.trim().parse() {
            Ok(v) => v,
            Err(_) => {
                self.error_msg = Some("Invalid SG points value.".into());
                return;
            }
        };

        let (wn_f, spec_f, atm_f) = match self.filter_range() {
            Ok(res) => res,
            Err(e) => {
                self.error_msg = Some(e);
                return;
            }
        };

        let min_valid = (sg_poly + 2) as isize;
        let mut param_list: Vec<usize> = (-4..=4)
            .map(|i| sg_points + i * 2)
            .filter(|&v| v >= min_valid && v % 2 == 1)
            .map(|v| v as usize)
            .collect();

        if param_list.is_empty() {
            let start = if min_valid % 2 == 1 {
                min_valid as usize
            } else {
                (min_valid + 1) as usize
            };
            param_list.push(start);
        }
        while param_list.len() < 11 {
            param_list.push(param_list.last().unwrap() + 2);
        }

        let mut ssi_sums = Vec::with_capacity(param_list.len());
        let mut cv_sums = Vec::with_capacity(param_list.len());
        let mut std_sums = Vec::with_capacity(param_list.len());

        for &win in &param_list {
            let prepared = match PreparedAtm::new(&atm_f, sg_poly, win) {
                Ok(p) => p,
                Err(e) => {
                    self.error_msg = Some(e);
                    return;
                }
            };
            let mut ssi_acc = 0.0;
            let mut cv_acc = 0.0;
            let mut std_acc = 0.0;

            for spec in &spec_f {
                match prepared.fit_and_subtract(spec) {
                    Ok(out) => {
                        ssi_acc += spectral_smoothness_index(&out.corrected);
                        cv_acc += smoothness_variance(&wn_f, &out.corrected);
                        match std_after_smoothing(&out.corrected) {
                            Ok(sd) => std_acc += sd,
                            Err(e) => {
                                self.error_msg = Some(e);
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        self.error_msg = Some(e);
                        return;
                    }
                }
            }
            ssi_sums.push(ssi_acc);
            cv_sums.push(cv_acc);
            std_sums.push(std_acc);
        }

        let min_idx = |vals: &[f64]| -> usize {
            vals.iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let min_std = param_list[min_idx(&std_sums)];
        let min_cv = param_list[min_idx(&cv_sums)];
        let min_ssi = param_list[min_idx(&ssi_sums)];

        self.optimum_result = Some(OptimumResult {
            param_list,
            std_norm: normalize_vec(&std_sums),
            cv_norm: normalize_vec(&cv_sums),
            ssi_norm: normalize_vec(&ssi_sums),
            min_std,
            min_cv,
            min_ssi,
            sg_poly,
        });
        self.show_optimum_win = true;
    }

    fn run_pca(&mut self) {
        if self.corr_spectra.is_empty() || self.spectra_filtered.is_empty() {
            self.error_msg = Some("Please run spectrum correction first (click Correct!).".into());
            return;
        }
        let pcs: usize = match self.pc_count_str.trim().parse() {
            Ok(v) if v >= 1 => v,
            _ => {
                self.error_msg = Some("PC count must be an integer >= 1.".into());
                return;
            }
        };

        match (
            compute_pca(&self.spectra_filtered, pcs),
            compute_pca(&self.corr_spectra, pcs),
        ) {
            (Ok(raw), Ok(cor)) => {
                self.pca_raw = Some(raw);
                self.pca_cor = Some(cor);
                self.show_pca_win = true;
            }
            (Err(e), _) | (_, Err(e)) => {
                self.error_msg = Some(e);
            }
        }
    }

    fn save_report(&mut self) {
        if self.corr_spectra.is_empty() || self.wavenb_filtered.is_none() {
            self.error_msg = Some("No correction results available to save.".into());
            return;
        }

        let Some(save_path) = FileDialog::new()
            .add_filter("CSV Files", &["csv"])
            .set_file_name("vaporfit_report.csv")
            .save_file()
        else {
            return;
        };

        let stem = save_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("report");
        let parent = save_path.parent().unwrap_or_else(|| Path::new("."));
        let base = parent.join(stem);
        let base_str = base.to_string_lossy();

        let wn = self.wavenb_filtered.as_ref().unwrap();

        let write_all = || -> Result<(), String> {
            // 1. Information.csv
            {
                let f = File::create(format!("{base_str}_Information.csv"))
                    .map_err(|e| e.to_string())?;
                let mut w = BufWriter::new(f);
                writeln!(w, "Date,{}", Local::now().format("%Y-%m-%d %H:%M:%S"))
                    .map_err(|e| e.to_string())?;
                writeln!(w, "Spectra count,{}", self.spectra_filtered.len())
                    .map_err(|e| e.to_string())?;
                writeln!(w, "ATM spectra count,{}", self.atm_filtered.len())
                    .map_err(|e| e.to_string())?;
                writeln!(w, "Min wavenumber,{}", self.min_wavenb_str.trim())
                    .map_err(|e| e.to_string())?;
                writeln!(w, "Max wavenumber,{}", self.max_wavenb_str.trim())
                    .map_err(|e| e.to_string())?;
                writeln!(w, "SG Poly,{}", self.sg_poly_str.trim()).map_err(|e| e.to_string())?;
                writeln!(w, "SG Points,{}", self.sg_points_str.trim())
                    .map_err(|e| e.to_string())?;
                writeln!(w, ",").map_err(|e| e.to_string())?;
                writeln!(w, "Spectra Files,").map_err(|e| e.to_string())?;
                for (i, s) in self.spectra.iter().enumerate() {
                    writeln!(w, "Spectrum {},{}", i + 1, csv_escape(&s.file_path))
                        .map_err(|e| e.to_string())?;
                }
                writeln!(w, ",").map_err(|e| e.to_string())?;
                writeln!(w, "ATM Spectra Files,").map_err(|e| e.to_string())?;
                for (i, s) in self.atm_spectra.iter().enumerate() {
                    writeln!(w, "ATM Spectrum {},{}", i + 1, csv_escape(&s.file_path))
                        .map_err(|e| e.to_string())?;
                }
            }

            // 2. Spectral matrices
            write_spectra_matrix(
                &format!("{base_str}_Corrected_spectra.csv"),
                wn,
                &self.corr_spectra,
                "Spectrum",
            )?;
            write_spectra_matrix(
                &format!("{base_str}_Original_spectra.csv"),
                wn,
                &self.spectra_filtered,
                "Spectrum",
            )?;
            write_spectra_matrix(
                &format!("{base_str}_ATM_spectra.csv"),
                wn,
                &self.atm_filtered,
                "ATM Spectrum",
            )?;

            // 3. Correction_parameters.csv
            if !self.fit_params.is_empty() {
                let f = File::create(format!("{base_str}_Correction_parameters.csv"))
                    .map_err(|e| e.to_string())?;
                let mut w = BufWriter::new(f);
                let n_atm = self.fit_params[0].len();
                let header: Vec<String> = (0..n_atm).map(|i| format!("ATM {}", i + 1)).collect();
                writeln!(w, ",{}", header.join(",")).map_err(|e| e.to_string())?;
                for (i, row) in self.fit_params.iter().enumerate() {
                    let vals: Vec<String> = row.iter().map(|v| format!("{v:.8}")).collect();
                    writeln!(w, "Spectrum {},{}", i + 1, vals.join(","))
                        .map_err(|e| e.to_string())?;
                }
            }

            // 4. PCA
            if let (Some(raw), Some(cor)) = (&self.pca_raw, &self.pca_cor) {
                let f =
                    File::create(format!("{base_str}_PCA_EV.csv")).map_err(|e| e.to_string())?;
                let mut w = BufWriter::new(f);
                writeln!(w, "Component,EV Before Correction,EV After Correction")
                    .map_err(|e| e.to_string())?;
                for i in 0..raw.explained_variance.len().min(cor.explained_variance.len()) {
                    writeln!(
                        w,
                        "{},{:.8e},{:.8e}",
                        i + 1,
                        raw.explained_variance[i],
                        cor.explained_variance[i]
                    )
                    .map_err(|e| e.to_string())?;
                }

                let fc = File::create(format!("{base_str}_PCA_Components.csv"))
                    .map_err(|e| e.to_string())?;
                let mut wc = BufWriter::new(fc);
                let mut hdr = vec!["Wavenumbers / cm-1".to_string()];
                for i in 0..raw.components.len() {
                    hdr.push(format!("PC{} Before Correction", i + 1));
                }
                for i in 0..cor.components.len() {
                    hdr.push(format!("PC{} After Correction", i + 1));
                }
                writeln!(wc, "{}", hdr.join(",")).map_err(|e| e.to_string())?;
                for (p, &xval) in wn.iter().enumerate() {
                    let mut row = vec![format!("{xval:.6}")];
                    for comp in &raw.components {
                        row.push(format!("{:.8}", comp[p]));
                    }
                    for comp in &cor.components {
                        row.push(format!("{:.8}", comp[p]));
                    }
                    writeln!(wc, "{}", row.join(",")).map_err(|e| e.to_string())?;
                }
            }

            Ok(())
        };

        match write_all() {
            Ok(()) => {
                let msg = format!(
                    "Report files ({}_*.csv) were successfully saved in:\n{}",
                    stem,
                    parent.display()
                );
                self.status_msg = "CSV report saved successfully.".into();
                self.info_msg = Some(("Report Saved".into(), msg));
            }
            Err(e) => self.error_msg = Some(format!("Report save error: {e}")),
        }
    }

    fn save_corrected_spectra(&mut self) {
        if self.corr_spectra.is_empty() || self.wavenb_filtered.is_none() {
            self.error_msg = Some("No corrected spectra available to save.".into());
            return;
        }
        let wn = self.wavenb_filtered.as_ref().unwrap();
        let mut target_dirs = BTreeSet::new();

        for (i, spec_meta) in self.spectra.iter().enumerate() {
            let orig_path = Path::new(&spec_meta.file_path);
            let dir = orig_path.parent().unwrap_or_else(|| Path::new("."));
            target_dirs.insert(dir.display().to_string());

            let out_name = format!("corr_{}.csv", spec_meta.name);
            let out_path = dir.join(out_name);

            let f = match File::create(&out_path) {
                Ok(file) => file,
                Err(e) => {
                    self.error_msg =
                        Some(format!("Cannot create file {}: {e}", out_path.display()));
                    return;
                }
            };
            let mut w = BufWriter::new(f);
            for (&x, &y) in wn.iter().zip(self.corr_spectra[i].iter()) {
                if let Err(e) = writeln!(w, "{x:.6},{y:.6}") {
                    self.error_msg = Some(format!("Error writing {}: {e}", out_path.display()));
                    return;
                }
            }
        }

        let dirs_str = target_dirs.into_iter().collect::<Vec<_>>().join("\n");
        let count = self.corr_spectra.len();
        self.status_msg = format!(
            "Saved {} files with the \"corr_\" prefix in the original directory.",
            count
        );
        self.info_msg = Some((
            "Spectra Saved".into(),
            format!(
                "Corrected spectra ({} files) were saved as CSV files with the \"corr_\" prefix in the original directory:\n{}",
                count, dirs_str
            ),
        ));
    }
}

fn csv_escape(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn write_spectra_matrix(
    path: &str,
    wn: &[f64],
    cols: &[Vec<f64>],
    col_prefix: &str,
) -> Result<(), String> {
    if cols.is_empty() {
        return Ok(());
    }
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    let mut hdr = vec!["Wavenumbers / cm-1".to_string()];
    for i in 0..cols.len() {
        hdr.push(format!("{col_prefix} {}", i + 1));
    }
    writeln!(w, "{}", hdr.join(",")).map_err(|e| e.to_string())?;
    for (p, &xval) in wn.iter().enumerate() {
        let mut row = vec![format!("{xval:.6}")];
        for col in cols {
            row.push(format!("{:.8}", col[p]));
        }
        writeln!(w, "{}", row.join(",")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn apply_theme(ctx: &egui::Context, dark_mode: bool) {
    let mut visuals = if dark_mode {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    if dark_mode {
        visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(54, 61, 71);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(54, 61, 71);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(86, 96, 112));
        visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(68, 78, 92);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(68, 78, 92);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(125, 140, 160));
    } else {
        visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(212, 220, 229);
        visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(212, 220, 229);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(148, 163, 180));
        visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(192, 204, 217);
        visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(192, 204, 217);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(112, 130, 150));
    }
    ctx.set_visuals(visuals);
}

fn spectroscopic_plot<'a>(id: &'a str, reset: bool, y_label: &'a str) -> Plot<'a> {
    let mut p = Plot::new(id)
        .legend(Legend::default().position(Corner::LeftTop))
        .x_axis_label("Wavenumber [cm⁻¹]")
        .y_axis_label(y_label)
        .y_axis_min_width(54.0)
        .x_axis_formatter(|mark, _range| format!("{:.0}", -mark.value))
        .label_formatter(|name, value| {
            if name.is_empty() {
                format!("ν = {:.2} cm⁻¹\nA = {:.5}", -value.x, value.y)
            } else {
                format!("{}\nν = {:.2} cm⁻¹\nA = {:.5}", name, -value.x, value.y)
            }
        });
    if reset {
        p = p.reset();
    }
    p
}

impl eframe::App for VaporFitApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Error modal dialog
        if let Some(err) = self.error_msg.clone() {
            egui::Window::new("Error")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(&err);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.error_msg = None;
                    }
                });
        }

        // Info confirmation modal dialog
        if let Some((title, msg)) = self.info_msg.clone() {
            egui::Window::new(&title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(&msg);
                    ui.add_space(10.0);
                    if ui.button("OK").clicked() {
                        self.info_msg = None;
                    }
                });
        }

        // Bottom status bar + theme switcher
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let theme_label = if self.dark_mode { "Light" } else { "Dark" };
                    if ui.small_button(theme_label).clicked() {
                        self.dark_mode = !self.dark_mode;
                        apply_theme(ctx, self.dark_mode);
                    }
                    if ui.small_button("About").clicked() {
                        self.show_about_win = true;
                    }
                });
            });
        });

        // Left control panel
        egui::SidePanel::left("control_panel")
            .resizable(false)
            .exact_width(210.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(4.0);
                    ui.heading("VaporFit 2.0.1");
                    ui.label(
                        egui::RichText::new("FTIR atmospheric vapor correction")
                            .small()
                            .weak(),
                    );
                    ui.separator();

                    let btn_size = egui::vec2(188.0, 26.0);

                    ui.label(egui::RichText::new("1. Data Loading").strong());
                    if ui
                        .add_sized(btn_size, egui::Button::new("Load Sample Spectra..."))
                        .on_hover_text("Load sample FTIR spectra (*.csv, *.dpt, *.spc, *.opus, *.spa, *.spg, *.txt)")
                        .clicked()
                    {
                        self.open_files_dialog(false);
                    }
                    if ui
                        .add_sized(btn_size, egui::Button::new("Load Sample Folder..."))
                        .on_hover_text("Load all compatible spectra from a selected folder")
                        .clicked()
                    {
                        self.open_folder_dialog(false);
                    }

                    ui.add_space(4.0);
                    if ui
                        .add_sized(btn_size, egui::Button::new("Load ATM Files..."))
                        .on_hover_text("Load atmospheric water vapor / CO₂ reference spectra for subtraction")
                        .clicked()
                    {
                        self.open_files_dialog(true);
                    }
                    if ui
                        .add_sized(btn_size, egui::Button::new("Load ATM Folder..."))
                        .on_hover_text("Load all atmospheric reference spectra from a selected folder")
                        .clicked()
                    {
                        self.open_folder_dialog(true);
                    }

                    ui.label(
                        egui::RichText::new(format!(
                            "Loaded: {} sample · {} ATM",
                            self.spectra.len(),
                            self.atm_spectra.len()
                        ))
                        .small()
                        .weak(),
                    );

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(egui::RichText::new("2. Parameters").strong());

                    egui::Grid::new("params_grid")
                        .num_columns(2)
                        .spacing([8.0, 5.0])
                        .show(ui, |ui| {
                            ui.label("SG polynomial:")
                                .on_hover_text("Polynomial order of the Savitzky–Golay smoothing filter (typically 3)");
                            ui.add(egui::TextEdit::singleline(&mut self.sg_poly_str).desired_width(56.0));
                            ui.end_row();

                            ui.label("SG points:")
                                .on_hover_text("Odd window width (number of data points) for Savitzky–Golay residual extraction");
                            ui.add(egui::TextEdit::singleline(&mut self.sg_points_str).desired_width(56.0));
                            ui.end_row();

                            ui.label("Min ν [cm⁻¹]:")
                                .on_hover_text("Lower wavenumber boundary for correction and analysis");
                            ui.add(egui::TextEdit::singleline(&mut self.min_wavenb_str).desired_width(56.0));
                            ui.end_row();

                            ui.label("Max ν [cm⁻¹]:")
                                .on_hover_text("Upper wavenumber boundary for correction and analysis");
                            ui.add(egui::TextEdit::singleline(&mut self.max_wavenb_str).desired_width(56.0));
                            ui.end_row();

                            ui.label("PC count:")
                                .on_hover_text("Number of principal components computed in PCA diagnostics");
                            ui.add(egui::TextEdit::singleline(&mut self.pc_count_str).desired_width(56.0));
                            ui.end_row();
                        });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(egui::RichText::new("3. Correction & Analysis").strong());

                    if ui
                        .add_sized(
                            btn_size,
                            egui::Button::new(egui::RichText::new("Correct!").strong()),
                        )
                        .on_hover_text("Fit and subtract ATM reference spectra using analytical OLS on SG high-pass residuals")
                        .clicked()
                    {
                        self.perform_correction();
                    }

                    if ui
                        .add_sized(btn_size, egui::Button::new("Find Optimum SG"))
                        .on_hover_text("Sweep SG window widths using SD, SDV, and SSI smoothness metrics")
                        .clicked()
                    {
                        self.find_optimal_sg();
                    }

                    if ui
                        .add_sized(btn_size, egui::Button::new("Subtraction Params"))
                        .on_hover_text("Plot fitted subtraction coefficients for every ATM reference spectrum")
                        .clicked()
                    {
                        if self.fit_params.is_empty() {
                            self.error_msg = Some("Please run spectrum correction first.".into());
                        } else {
                            self.show_params_win = true;
                        }
                    }

                    if ui
                        .add_sized(btn_size, egui::Button::new("PCA Diagnostics"))
                        .on_hover_text("Compare Principal Component Analysis before and after vapor correction")
                        .clicked()
                    {
                        self.run_pca();
                    }

                    ui.add_space(6.0);
                    ui.separator();
                    ui.label(egui::RichText::new("4. Export").strong());

                    if ui
                        .add_sized(btn_size, egui::Button::new("Save Report (CSV)"))
                        .on_hover_text("Export metadata, original/ATM/corrected matrices, coefficients, and PCA CSVs")
                        .clicked()
                    {
                        self.save_report();
                    }

                    if ui
                        .add_sized(btn_size, egui::Button::new("Save Corrected CSV"))
                        .on_hover_text("Save individual corrected spectra (corr_*.csv) next to the source files")
                        .clicked()
                    {
                        self.save_corrected_spectra();
                    }
                });
            });

        // Main plot area (header + 2 top panels + 1 bottom panel)
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(
                        "Workflow: 1) Load Sample  ->  2) Load ATM  ->  3) Set ν range / SG  ->  4) Correct!",
                    )
                    .small()
                    .weak(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Reset Zoom").clicked() {
                        self.reset_main_plots = true;
                    }
                    ui.label(
                        egui::RichText::new("Scroll: Zoom · Drag: Pan · Dbl-Click: Reset")
                            .small()
                            .weak(),
                    );
                });
            });
            ui.separator();

            let avail = ui.available_size();
            let hdr_h = 18.0;
            let top_h = ((avail.y - hdr_h * 2.0 - 14.0) * 0.40).max(150.0);
            let bot_h = (avail.y - top_h - hdr_h * 2.0 - 14.0).max(190.0);
            let half_w = (avail.x * 0.5 - 6.0).max(150.0);

            let (plot_wn, plot_raw, plot_atm) = if let Some(ref wn_f) = self.wavenb_filtered {
                (
                    wn_f.as_slice(),
                    self.spectra_filtered.as_slice(),
                    self.atm_filtered.as_slice(),
                )
            } else if let Some(ref wn_raw) = self.wavenumbers {
                (wn_raw.as_slice(), &[][..], &[][..])
            } else {
                (&[][..], &[][..], &[][..])
            };

            ui.horizontal(|ui| {
                // Top left: Sample spectra
                ui.vertical(|ui| {
                    ui.set_width(half_w);
                    ui.label(
                        egui::RichText::new(format!("Original Sample Spectra ({})", self.spectra.len()))
                            .strong(),
                    );
                    ui.allocate_ui(egui::vec2(half_w, top_h), |ui| {
                        spectroscopic_plot("raw_spectra_plot", self.reset_main_plots, "Absorbance [a.u.]")
                            .show(ui, |plot_ui| {
                                if !plot_raw.is_empty() {
                                    for (i, y_vec) in plot_raw.iter().enumerate() {
                                        let pts: PlotPoints = plot_wn
                                            .iter()
                                            .zip(y_vec.iter())
                                            .map(|(&x, &y)| [-x, y])
                                            .collect();
                                        let label = self
                                            .spectra
                                            .get(i)
                                            .map(|s| s.name.clone())
                                            .unwrap_or_else(|| format!("Spectrum {}", i + 1));
                                        plot_ui.line(Line::new(pts).name(label).width(1.2_f32));
                                    }
                                } else if let Some(ref wn) = self.wavenumbers {
                                    for s in &self.spectra {
                                        let pts: PlotPoints = wn
                                            .iter()
                                            .zip(s.intensities.iter())
                                            .map(|(&x, &y)| [-x, y])
                                            .collect();
                                        plot_ui.line(Line::new(pts).name(&s.name).width(1.2_f32));
                                    }
                                }
                            });
                    });
                });

                // Top right: Atmospheric spectra (ATM)
                ui.vertical(|ui| {
                    ui.set_width(half_w);
                    ui.label(
                        egui::RichText::new(format!(
                            "Atmospheric Reference Spectra — ATM ({})",
                            self.atm_spectra.len()
                        ))
                        .strong(),
                    );
                    ui.allocate_ui(egui::vec2(half_w, top_h), |ui| {
                        spectroscopic_plot("atm_spectra_plot", self.reset_main_plots, "Absorbance [a.u.]")
                            .show(ui, |plot_ui| {
                                if !plot_atm.is_empty() {
                                    for (i, y_vec) in plot_atm.iter().enumerate() {
                                        let pts: PlotPoints = plot_wn
                                            .iter()
                                            .zip(y_vec.iter())
                                            .map(|(&x, &y)| [-x, y])
                                            .collect();
                                        let label = self
                                            .atm_spectra
                                            .get(i)
                                            .map(|s| s.name.clone())
                                            .unwrap_or_else(|| format!("ATM {}", i + 1));
                                        plot_ui.line(Line::new(pts).name(label).width(1.2_f32));
                                    }
                                } else if let Some(ref wn) = self.wavenumbers {
                                    for s in &self.atm_spectra {
                                        let pts: PlotPoints = wn
                                            .iter()
                                            .zip(s.intensities.iter())
                                            .map(|(&x, &y)| [-x, y])
                                            .collect();
                                        plot_ui.line(Line::new(pts).name(&s.name).width(1.2_f32));
                                    }
                                }
                            });
                    });
                });
            });

            ui.add_space(4.0);

            // Bottom plot: Corrected spectra + dashed raw spectra
            let corr_title = if self.corr_spectra.is_empty() {
                "Corrected Spectra (solid) vs. Original (dashed) — run Correct! to compute".to_string()
            } else {
                format!(
                    "Corrected Spectra ({}) — solid vs. original dashed",
                    self.corr_spectra.len()
                )
            };
            ui.label(egui::RichText::new(corr_title).strong());
            ui.allocate_ui(egui::vec2(avail.x, bot_h), |ui| {
                spectroscopic_plot(
                    "corrected_spectra_plot",
                    self.reset_main_plots,
                    "Absorbance [a.u.]",
                )
                .show(ui, |plot_ui| {
                    if !self.corr_spectra.is_empty() {
                        for (i, corr_y) in self.corr_spectra.iter().enumerate() {
                            let label = self
                                .spectra
                                .get(i)
                                .map(|s| format!("Corr: {}", s.name))
                                .unwrap_or_else(|| format!("Corrected {}", i + 1));
                            let corr_pts: PlotPoints = plot_wn
                                .iter()
                                .zip(corr_y.iter())
                                .map(|(&x, &y)| [-x, y])
                                .collect();
                            plot_ui.line(Line::new(corr_pts).name(label).width(1.6_f32));

                            if let Some(raw_y) = plot_raw.get(i) {
                                let raw_pts: PlotPoints = plot_wn
                                    .iter()
                                    .zip(raw_y.iter())
                                    .map(|(&x, &y)| [-x, y])
                                    .collect();
                                let mut raw_line = Line::new(raw_pts)
                                    .width(0.9_f32)
                                    .color(egui::Color32::from_gray(140))
                                    .style(LineStyle::Dashed { length: 4.0 });
                                if i == 0 {
                                    raw_line = raw_line.name("Original (dashed)");
                                }
                                plot_ui.line(raw_line);
                            }
                        }
                    }
                });
            });

            self.reset_main_plots = false;
        });

        // Separate window: Optimum SG search
        if self.show_optimum_win {
            if let Some(ref opt) = self.optimum_result {
                ctx.show_viewport_immediate(
                    egui::ViewportId::from_hash_of("optimum_sg_viewport"),
                    egui::ViewportBuilder::default()
                        .with_title(format!("Optimum SG points search (SG poly={})", opt.sg_poly))
                        .with_inner_size([720.0, 500.0]),
                    |ctx, _class| {
                        if ctx.input(|i| i.viewport().close_requested()) {
                            self.show_optimum_win = false;
                        }
                        egui::CentralPanel::default().show(ctx, |ui| {
                            ui.label(
                                egui::RichText::new("Minimum marks optimal Savitzky–Golay window width (SD = std after smoothing, SDV = derivative variance, SSI = smoothness index).")
                                    .small()
                                    .weak(),
                            );
                            Plot::new("optimum_sg_plot")
                                .legend(Legend::default().position(Corner::LeftTop))
                                .x_axis_label("Window width (SG points)")
                                .y_axis_label("Normalized metric")
                                .y_axis_min_width(50.0)
                                .show(ui, |plot_ui| {
                                    let make_pts = |ys: &[f64]| -> PlotPoints {
                                        opt.param_list
                                            .iter()
                                            .zip(ys.iter())
                                            .map(|(&x, &y)| [x as f64, y])
                                            .collect()
                                    };
                                    plot_ui.line(
                                        Line::new(make_pts(&opt.std_norm))
                                            .name(format!("SD min = {}", opt.min_std))
                                            .width(2.0_f32),
                                    );
                                    plot_ui.line(
                                        Line::new(make_pts(&opt.cv_norm))
                                            .name(format!("SDV min = {}", opt.min_cv))
                                            .style(LineStyle::Dashed { length: 5.0 }),
                                    );
                                    plot_ui.line(
                                        Line::new(make_pts(&opt.ssi_norm))
                                            .name(format!("SSI min = {}", opt.min_ssi))
                                            .style(LineStyle::Dashed { length: 3.0 }),
                                    );
                                });
                        });
                    },
                );
            }
        }

        // Separate window: Subtraction parameters
        if self.show_params_win && !self.fit_params.is_empty() {
            ctx.show_viewport_immediate(
                egui::ViewportId::from_hash_of("subtraction_params_viewport"),
                egui::ViewportBuilder::default()
                    .with_title("Subtraction Parameters")
                    .with_inner_size([720.0, 500.0]),
                |ctx, _class| {
                    if ctx.input(|i| i.viewport().close_requested()) {
                        self.show_params_win = false;
                    }
                    egui::CentralPanel::default().show(ctx, |ui| {
                        Plot::new("subtraction_params_plot")
                            .legend(Legend::default().position(Corner::LeftTop))
                            .x_axis_label("Spectrum index")
                            .y_axis_label("Subtraction coefficient")
                            .y_axis_min_width(50.0)
                            .show(ui, |plot_ui| {
                                let n_atm = self.fit_params[0].len();
                                for a in 0..n_atm {
                                    let pts: PlotPoints = self
                                        .fit_params
                                        .iter()
                                        .enumerate()
                                        .map(|(i, row)| [(i + 1) as f64, row[a]])
                                        .collect();
                                    let label = self
                                        .atm_spectra
                                        .get(a)
                                        .map(|s| format!("a.s. {}: {}", a + 1, s.name))
                                        .unwrap_or_else(|| format!("a.s. {}", a + 1));
                                    plot_ui.points(Points::new(pts).name(label).radius(4.0_f32));
                                }
                            });
                    });
                },
            );
        }

        // Separate window: PCA Analysis (2x2)
        if self.show_pca_win {
            if let (Some(ref raw), Some(ref cor), Some(ref wn)) =
                (&self.pca_raw, &self.pca_cor, &self.wavenb_filtered)
            {
                ctx.show_viewport_immediate(
                    egui::ViewportId::from_hash_of("pca_analysis_viewport"),
                    egui::ViewportBuilder::default()
                        .with_title("PCA Analysis")
                        .with_inner_size([1020.0, 620.0]),
                    |ctx, _class| {
                        if ctx.input(|i| i.viewport().close_requested()) {
                            self.show_pca_win = false;
                        }
                        egui::CentralPanel::default().show(ctx, |ui| {
                            let avail = ui.available_size();
                            let top_h = avail.y * 0.36;
                            let bot_h = avail.y * 0.60;
                            let half_w = avail.x * 0.5 - 6.0;

                            ui.horizontal(|ui| {
                                ui.allocate_ui(egui::vec2(half_w, top_h), |ui| {
                                    Plot::new("pca_ev_before")
                                        .legend(Legend::default().position(Corner::LeftTop))
                                        .x_axis_label("PC number")
                                        .y_axis_label("Explained variance")
                                        .y_axis_min_width(54.0)
                                        .show(ui, |plot_ui| {
                                            let n =
                                                raw.explained_variance.len().saturating_sub(2).max(1);
                                            let pts: PlotPoints = raw.explained_variance[..n]
                                                .iter()
                                                .enumerate()
                                                .map(|(i, &v)| [(i + 1) as f64, v])
                                                .collect();
                                            plot_ui.line(Line::new(pts).name("Before correction"));
                                        });
                                });

                                ui.allocate_ui(egui::vec2(half_w, top_h), |ui| {
                                    Plot::new("pca_ev_after")
                                        .legend(Legend::default().position(Corner::LeftTop))
                                        .x_axis_label("PC number")
                                        .y_axis_label("Explained variance")
                                        .y_axis_min_width(54.0)
                                        .show(ui, |plot_ui| {
                                            let n =
                                                cor.explained_variance.len().saturating_sub(2).max(1);
                                            let pts: PlotPoints = cor.explained_variance[..n]
                                                .iter()
                                                .enumerate()
                                                .map(|(i, &v)| [(i + 1) as f64, v])
                                                .collect();
                                            plot_ui.line(Line::new(pts).name("After correction"));
                                        });
                                });
                            });

                            ui.add_space(4.0);

                            ui.horizontal(|ui| {
                                ui.allocate_ui(egui::vec2(half_w, bot_h), |ui| {
                                    spectroscopic_plot("pca_pc_before", false, "Loading [a.u.]").show(
                                        ui,
                                        |plot_ui| {
                                            for (k, comp) in raw.components.iter().enumerate() {
                                                let pts: PlotPoints = wn
                                                    .iter()
                                                    .zip(comp.iter())
                                                    .map(|(&x, &y)| [-x, y])
                                                    .collect();
                                                plot_ui.line(
                                                    Line::new(pts).name(format!("PC{} (before)", k + 1)),
                                                );
                                            }
                                        },
                                    );
                                });

                                ui.allocate_ui(egui::vec2(half_w, bot_h), |ui| {
                                    spectroscopic_plot("pca_pc_after", false, "Loading [a.u.]").show(
                                        ui,
                                        |plot_ui| {
                                            for (k, comp) in cor.components.iter().enumerate() {
                                                let pts: PlotPoints = wn
                                                    .iter()
                                                    .zip(comp.iter())
                                                    .map(|(&x, &y)| [-x, y])
                                                    .collect();
                                                plot_ui.line(
                                                    Line::new(pts).name(format!("PC{} (after)", k + 1)),
                                                );
                                            }
                                        },
                                    );
                                });
                            });
                        });
                    },
                );
            }
        }

        // About window
        if self.show_about_win {
            egui::Window::new("About VaporFit 2.0")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(egui::RichText::new("VaporFit v2.0.1 (Rust Edition)").strong());
                    ui.label("Automated Atmospheric Correction in FTIR Spectroscopy");
                    ui.add_space(4.0);
                    ui.label("Authors: Przemysław Pastwa, Piotr Bruździak");
                    ui.label("Gdańsk University of Technology, Dept. of Physical Chemistry");
                    ui.label("Contact: piotr.bruzdziak@pg.edu.pl");
                    ui.add_space(6.0);
                    ui.label("References:");
                    ui.label("• Phys. Chem. Chem. Phys., 2025, DOI: 10.1039/D5CP01007A");
                    ui.label("• Spectrochim. Acta Part A, 2019, 223, 1–4");
                    ui.label("• Archived v1.0 (Zenodo): record 15411176");
                    ui.add_space(8.0);
                    if ui.button("Close").clicked() {
                        self.show_about_win = false;
                    }
                });
        }
    }
}

fn load_app_icon() -> egui::IconData {
    egui::IconData {
        rgba: include_bytes!("../assets/icon_64.rgba").to_vec(),
        width: 64,
        height: 64,
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("VaporFit 2.0.1 — FTIR Atmospheric Correction")
            .with_icon(load_app_icon()),
        ..Default::default()
    };

    eframe::run_native(
        "VaporFit 2.0.1",
        options,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx, true);
            Ok(Box::new(VaporFitApp::default()))
        }),
    )
}