use nalgebra::{DMatrix, DVector, SVD};

pub fn savgol_filter(data: &[f64], window_length: usize, polyorder: usize) -> Result<Vec<f64>, String> {
    if window_length % 2 == 0 || window_length < 3 {
        return Err("SG points must be an odd integer >= 3".into());
    }
    if polyorder >= window_length {
        return Err("SG polynomial must be less than SG points".into());
    }
    let n = data.len();
    if n < window_length {
        return Err("Spectrum length is smaller than the SG filter window".into());
    }

    let half = (window_length / 2) as isize;
    let cols = polyorder + 1;

    let j_mat = DMatrix::from_fn(window_length, cols, |r, c| {
        let x = (r as isize - half) as f64;
        x.powi(c as i32)
    });

    let jt = j_mat.transpose();
    let jtj_inv = (jt.clone() * &j_mat)
        .try_inverse()
        .ok_or("Singular matrix in Savitzky-Golay filter")?;
    let coeffs = jtj_inv * jt;

    let center_weights = coeffs.row(0);
    let mut out = vec![0.0; n];

    let left_win = DVector::from_column_slice(&data[0..window_length]);
    let left_poly = &coeffs * left_win;
    for i in 0..(half as usize) {
        let x = (i as isize - half) as f64;
        let mut val = 0.0;
        for c in 0..cols {
            val += left_poly[c] * x.powi(c as i32);
        }
        out[i] = val;
    }

    for i in (half as usize)..(n - half as usize) {
        let start = i - half as usize;
        let mut sum = 0.0;
        for k in 0..window_length {
            sum += center_weights[k] * data[start + k];
        }
        out[i] = sum;
    }

    let right_win = DVector::from_column_slice(&data[(n - window_length)..n]);
    let right_poly = &coeffs * right_win;
    for i in (n - half as usize)..n {
        let offset = (i - (n - window_length)) as isize - half;
        let x = offset as f64;
        let mut val = 0.0;
        for c in 0..cols {
            val += right_poly[c] * x.powi(c as i32);
        }
        out[i] = val;
    }

    Ok(out)
}

pub struct FitOutput {
    pub params: Vec<f64>,
    pub corrected: Vec<f64>,
}

/// Precomputed Savitzky-Golay high-pass decomposition of atmospheric reference spectra.
/// Allows solving an entire batch of sample spectra via analytical OLS with a single SVD.
pub struct PreparedAtm<'a> {
    atm_spectra: &'a [Vec<f64>],
    n_pts: usize,
    sg_poly: usize,
    sg_points: usize,
    svd: SVD<f64, nalgebra::Dyn, nalgebra::Dyn>,
    rel_tol: f64,
}

impl<'a> PreparedAtm<'a> {
    pub fn new(atm_spectra: &'a [Vec<f64>], sg_poly: usize, sg_points: usize) -> Result<Self, String> {
        let n_atm = atm_spectra.len();
        if n_atm == 0 {
            return Err("No atmospheric reference spectra (ATM) loaded".into());
        }
        let n_pts = atm_spectra[0].len();
        if n_pts == 0 {
            return Err("Atmospheric spectra are empty".into());
        }

        let mut a_cols = Vec::with_capacity(n_pts * n_atm);
        for atm in atm_spectra {
            if atm.len() != n_pts {
                return Err("Point count mismatch between atmospheric reference spectra".into());
            }
            let sg_atm = savgol_filter(atm, sg_points, sg_poly)?;
            for i in 0..n_pts {
                a_cols.push(sg_atm[i] - atm[i]);
            }
        }
        let a_mat = DMatrix::from_column_slice(n_pts, n_atm, &a_cols);
        let svd = a_mat.svd(true, true);

        // Relative threshold matching numpy.linalg.lstsq(..., rcond=None)
        let max_sv = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        let rel_tol = max_sv * (n_pts.max(n_atm) as f64) * f64::EPSILON;

        Ok(Self {
            atm_spectra,
            n_pts,
            sg_poly,
            sg_points,
            svd,
            rel_tol,
        })
    }

    pub fn fit_and_subtract(&self, spectrum: &[f64]) -> Result<FitOutput, String> {
        if spectrum.len() != self.n_pts {
            return Err("Point count mismatch between sample spectrum and ATM spectrum".into());
        }

        let sg_spec = savgol_filter(spectrum, self.sg_points, self.sg_poly)?;
        let b_vec = DVector::from_fn(self.n_pts, |i, _| sg_spec[i] - spectrum[i]);

        let params_vec = self
            .svd
            .solve(&b_vec, self.rel_tol)
            .map_err(|e| format!("SVD solver error: {e}"))?;

        let params: Vec<f64> = params_vec.iter().copied().collect();
        let mut corrected = vec![0.0; self.n_pts];
        for i in 0..self.n_pts {
            let mut atm_sum = 0.0;
            for (j, p) in params.iter().enumerate() {
                atm_sum += p * self.atm_spectra[j][i];
            }
            corrected[i] = spectrum[i] - atm_sum;
        }

        Ok(FitOutput { params, corrected })
    }
}

#[allow(dead_code)]
pub fn fit_and_subtract_atmosphere(
    spectrum: &[f64],
    atm_spectra: &[Vec<f64>],
    sg_poly: usize,
    sg_points: usize,
) -> Result<FitOutput, String> {
    let prepared = PreparedAtm::new(atm_spectra, sg_poly, sg_points)?;
    prepared.fit_and_subtract(spectrum)
}

pub fn spectral_smoothness_index(spectrum: &[f64]) -> f64 {
    let diff_sq_sum: f64 = spectrum.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let energy: f64 = spectrum.iter().map(|v| v * v).sum();
    if energy > 0.0 {
        diff_sq_sum / energy
    } else {
        0.0
    }
}

fn safe_div(num: f64, den: f64) -> f64 {
    if den.abs() > 1e-12 {
        num / den
    } else {
        0.0
    }
}

pub fn smoothness_variance(wavenumbers: &[f64], spectrum: &[f64]) -> f64 {
    let n = spectrum.len();
    if n < 3 || wavenumbers.len() != n {
        return 0.0;
    }
    let gradient = |y: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0; n];
        g[0] = safe_div(y[1] - y[0], wavenumbers[1] - wavenumbers[0]);
        for i in 1..(n - 1) {
            g[i] = safe_div(y[i + 1] - y[i - 1], wavenumbers[i + 1] - wavenumbers[i - 1]);
        }
        g[n - 1] = safe_div(y[n - 1] - y[n - 2], wavenumbers[n - 1] - wavenumbers[n - 2]);
        g
    };

    let d1 = gradient(spectrum);
    let d2 = gradient(&d1);
    let mean = d2.iter().sum::<f64>() / (n as f64);
    d2.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64)
}

pub fn std_after_smoothing(spectrum: &[f64]) -> Result<f64, String> {
    let len = spectrum.len();
    if len < 5 {
        return Ok(0.0);
    }
    let win = if len >= 11 {
        11
    } else if len % 2 == 1 {
        len
    } else {
        len - 1
    };
    let poly = 3.min(win - 1);
    let smoothed = savgol_filter(spectrum, win, poly)?;
    let n = len as f64;
    let residues: Vec<f64> = spectrum
        .iter()
        .zip(smoothed.iter())
        .map(|(a, b)| a - b)
        .collect();
    let mean = residues.iter().sum::<f64>() / n;
    let var = residues.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    Ok(var.sqrt())
}

pub fn normalize_vec(v: &[f64]) -> Vec<f64> {
    let min_v = v.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max_v - min_v;
    if span.abs() < 1e-18 {
        vec![0.0; v.len()]
    } else {
        v.iter().map(|x| (x - min_v) / span).collect()
    }
}

pub struct PcaResult {
    pub explained_variance: Vec<f64>,
    pub components: Vec<Vec<f64>>,
}

pub fn compute_pca(spectra: &[Vec<f64>], n_components: usize) -> Result<PcaResult, String> {
    let n_samples = spectra.len();
    if n_samples < 2 {
        return Err("PCA analysis requires at least 2 spectra".into());
    }
    let n_pts = spectra[0].len();
    if n_pts == 0 {
        return Err("Spectra are empty".into());
    }
    if spectra.iter().any(|s| s.len() != n_pts) {
        return Err("All spectra must have the same number of points for PCA".into());
    }

    let mut centered_data = vec![0.0; n_samples * n_pts];
    for p in 0..n_pts {
        let mean = spectra.iter().map(|s| s[p]).sum::<f64>() / (n_samples as f64);
        for s in 0..n_samples {
            centered_data[s * n_pts + p] = spectra[s][p] - mean;
        }
    }

    let x_mat = DMatrix::from_row_slice(n_samples, n_pts, &centered_data);
    let svd = x_mat.svd(false, true);
    let v_t = svd.v_t.ok_or("SVD did not return the V^T matrix")?;

    let explained_variance: Vec<f64> = svd
        .singular_values
        .iter()
        .map(|s| (s * s) / ((n_samples - 1) as f64))
        .collect();

    let k = n_components.min(v_t.nrows());
    let mut components = Vec::with_capacity(k);
    for r in 0..k {
        components.push(v_t.row(r).iter().copied().collect());
    }

    Ok(PcaResult {
        explained_variance,
        components,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn savgol_preserves_cubic_polynomial() {
        let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&t| 0.5 * t.powi(3) - 1.2 * t.powi(2) + 2.0 * t - 0.7)
            .collect();
        let smoothed = savgol_filter(&y, 11, 3).unwrap();
        for (a, b) in y.iter().zip(smoothed.iter()) {
            assert!((a - b).abs() < 1e-10, "Mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn ols_recovers_exact_coefficients_even_at_small_scale() {
        let n = 200;
        let x: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64) / (n as f64)).collect();
        // Cubic background is exactly preserved by Savitzky-Golay (polyorder=3)
        let clean: Vec<f64> = x
            .iter()
            .map(|&t| 0.3 * t.powi(3) - 0.5 * t.powi(2) + 0.8 * t + 0.2)
            .collect();
        let atm1: Vec<f64> = (0..n).map(|i| 1e-13 * (i as f64 * 0.7).sin()).collect();
        let atm2: Vec<f64> = (0..n).map(|i| 1e-13 * (i as f64 * 1.13).cos()).collect();
        let c1 = 2.5;
        let c2 = -1.3;
        let contaminated: Vec<f64> = (0..n)
            .map(|i| clean[i] + c1 * atm1[i] + c2 * atm2[i])
            .collect();

        let atm_vec = vec![atm1, atm2];
        let out = fit_and_subtract_atmosphere(&contaminated, &atm_vec, 3, 11).unwrap();
        assert!((out.params[0] - c1).abs() < 1e-2, "c1 got {}", out.params[0]);
        assert!((out.params[1] - c2).abs() < 1e-2, "c2 got {}", out.params[1]);
    }

    #[test]
    fn smoothness_variance_handles_duplicate_wavenumbers() {
        let wn = vec![1000.0, 1002.0, 1002.0, 1004.0, 1006.0];
        let y = vec![0.1, 0.2, 0.25, 0.3, 0.4];
        let v = smoothness_variance(&wn, &y);
        assert!(v.is_finite());
    }

    #[test]
    fn std_after_smoothing_handles_short_spectra() {
        let short = vec![0.1, 0.2, 0.15, 0.3, 0.25, 0.2, 0.18];
        let val = std_after_smoothing(&short).unwrap();
        assert!(val.is_finite() && val >= 0.0);
        assert_eq!(std_after_smoothing(&[0.1, 0.2, 0.3]).unwrap(), 0.0);
    }

    #[test]
    fn pca_computes_expected_shapes() {
        let s1 = vec![1.0, 2.0, 3.0, 4.0];
        let s2 = vec![2.0, 3.0, 5.0, 7.0];
        let s3 = vec![3.0, 5.0, 6.0, 9.0];
        let res = compute_pca(&[s1, s2, s3], 2).unwrap();
        assert_eq!(res.components.len(), 2);
        assert_eq!(res.components[0].len(), 4);
        assert!(res.explained_variance[0] >= res.explained_variance[1]);
    }
}
