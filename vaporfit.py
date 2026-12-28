"""
VaporFit: Software for Automated Atmospheric Correction in FTIR Spectroscopy
Version: 2.0.0
Authors: Przemysław Pastwa, Piotr Bruździak
Affiliation: Gdańsk University of Technology, Department of Physical Chemistry
Contact: piotr.bruzdziak@pg.edu.pl
License: GNU GPL v.3.0 + Citation Requirement

Description:
VaporFit is an open-source, standalone software tool designed for automated
atmospheric correction in FTIR spectroscopy. Version 2.0 replaces iterative
least-squares optimization with exact analytical Ordinary Least Squares (OLS)
on Savitzky-Golay high-pass residuals (same formulation as SpectroHub 2.0 and
the Rust edition of VaporFit 2.0), adds Bruker OPUS support, robust ASCII/DPT
parsing, and fixes PCA zoom/reset handling.

References:
- Pastwa P., Bruździak P., Phys. Chem. Chem. Phys., 2025, DOI: 10.1039/D5CP01007A
- Bruździak P., Spectrochim. Acta Part A, 2019, 223, 1-4, DOI: 10.1016/j.saa.2019.117373
- Archived v1.0 (Zenodo): https://zenodo.org/records/15411176
"""

import csv
from datetime import datetime
import os
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from scipy.linalg import svd
from scipy.signal import savgol_filter

VERSION = "2.0.0"

# Optional local SPC reader module
try:
    import spc
    SPC_AVAILABLE = True
except ImportError:
    SPC_AVAILABLE = False

# Optional Bruker OPUS reader package
try:
    from brukeropus import read_opus
    BRUKEROPUS_AVAILABLE = True
except ImportError:
    BRUKEROPUS_AVAILABLE = False


############################################# Core numerical engine ####################################################
def validate_sg_params(sg_points, sg_poly, n_points):
    """Validate Savitzky-Golay window width and polynomial order."""
    if sg_points < 3 or sg_points % 2 == 0:
        raise ValueError("SG points must be an odd integer >= 3.")
    if sg_poly < 0 or sg_poly >= sg_points:
        raise ValueError("SG polynomial must be an integer smaller than SG points.")
    if n_points < sg_points:
        raise ValueError(
            f"Spectrum length ({n_points} pts) is smaller than the SG filter window ({sg_points} pts)."
        )


def fit_and_subtract_batch(spectra_matrix, atm_matrix, sg_poly=3, sg_points=11):
    """Analytical OLS atmospheric correction for a batch of spectra.

    Exploits linearity of the Savitzky-Golay filter:
        SG(y - A c) - (y - A c) = (SG(y) - y) - (SG(A) - A) c
    Solving via SVD-based OLS (numpy.linalg.lstsq, rcond=None) produces the
    mathematically identical optimum without iterative optimization.

    Parameters
    ----------
    spectra_matrix : ndarray, shape (W,) or (W, N)
    atm_matrix : ndarray, shape (W,) or (W, K)
    sg_poly : int
    sg_points : int

    Returns
    -------
    corrected : ndarray, shape matching spectra_matrix
    coeffs : ndarray, shape (K,) for 1D input or (N, K) for 2D input
    """
    y_arr = np.asarray(spectra_matrix, dtype=np.float64)
    a_arr = np.asarray(atm_matrix, dtype=np.float64)

    is_1d = y_arr.ndim == 1
    if is_1d:
        y_arr = y_arr[:, np.newaxis]
    if a_arr.ndim == 1:
        a_arr = a_arr[:, np.newaxis]

    if a_arr.shape[1] == 0:
        raise ValueError("No atmospheric reference spectra (ATM) loaded.")
    if y_arr.shape[0] != a_arr.shape[0]:
        raise ValueError("Point count mismatch between sample spectra and ATM spectra.")

    validate_sg_params(sg_points, sg_poly, y_arr.shape[0])

    # High-pass Savitzky-Golay residuals for all columns in one vectorized pass
    y_sharp = savgol_filter(y_arr, window_length=sg_points, polyorder=sg_poly, axis=0) - y_arr
    a_sharp = savgol_filter(a_arr, window_length=sg_points, polyorder=sg_poly, axis=0) - a_arr

    coeffs, _, _, _ = np.linalg.lstsq(a_sharp, y_sharp, rcond=None)  # shape (K, N)
    corrected = y_arr - (a_arr @ coeffs)

    if is_1d:
        return corrected.ravel(), coeffs.ravel()
    return corrected, coeffs.T  # (W, N), (N, K)


class AtmFitParams:
    """Backward-compatible wrapper around analytical OLS atmospheric fitting."""

    def __init__(self, wavenb, spectrum, atm_spectra, sg_poly=3, sg_points=11):
        self.wavenb = np.asarray(wavenb, dtype=np.float64)
        self.spectrum = np.asarray(spectrum, dtype=np.float64)
        self.atm_spectra = np.asarray(atm_spectra, dtype=np.float64)
        if self.atm_spectra.ndim == 1:
            self.atm_spectra = self.atm_spectra[:, np.newaxis]
        self.sg_poly = int(sg_poly)
        self.sg_points = int(sg_points)
        self._cached_result = None

    def _solve(self):
        if self._cached_result is None:
            self._cached_result = fit_and_subtract_batch(
                self.spectrum, self.atm_spectra, sg_poly=self.sg_poly, sg_points=self.sg_points
            )
        return self._cached_result

    def fit(self):
        _, coeffs = self._solve()
        return coeffs

    def atm_subtract(self):
        corrected, _ = self._solve()
        return corrected


def filter_wavenumber_range(wavenb, spectra, min_wavenb, max_wavenb):
    """Filter wavenumbers and spectra matrix to [min_wavenb, max_wavenb]."""
    lo, hi = min(min_wavenb, max_wavenb), max(min_wavenb, max_wavenb)
    mask = (wavenb >= lo) & (wavenb <= hi)
    return np.asarray(wavenb[mask]), np.asarray(spectra[mask, :])


def calculate_spectral_smoothness(spectrum):
    """Spectral Smoothness Index (SSI). Lower value indicates a smoother spectrum."""
    diff_sq_sum = float(np.sum(np.diff(spectrum) ** 2))
    energy = float(np.sum(spectrum ** 2))
    return diff_sq_sum / energy if energy > 0 else 0.0


def _safe_gradient(y, x):
    """Finite-difference gradient guarded against duplicate X values."""
    n = len(y)
    g = np.zeros(n, dtype=np.float64)
    if n < 2:
        return g
    dx0 = x[1] - x[0]
    g[0] = (y[1] - y[0]) / dx0 if abs(dx0) > 1e-12 else 0.0
    if n > 2:
        dx_mid = x[2:] - x[:-2]
        mask = np.abs(dx_mid) > 1e-12
        g[1:-1] = np.where(mask, (y[2:] - y[:-2]) / np.where(mask, dx_mid, 1.0), 0.0)
    dx_end = x[-1] - x[-2]
    g[-1] = (y[-1] - y[-2]) / dx_end if abs(dx_end) > 1e-12 else 0.0
    return g


def calculate_smoothness_variance(wavenumbers, spectrum):
    """Variance of the second derivative (SDV). Lower value indicates a smoother spectrum."""
    if len(spectrum) < 3 or len(wavenumbers) != len(spectrum):
        return 0.0
    d1 = _safe_gradient(spectrum, wavenumbers)
    d2 = _safe_gradient(d1, wavenumbers)
    return float(np.var(d2))


def calculate_std_after_smoothing(spectrum):
    """Standard deviation of residual after SG smoothing (adapts window on short ranges)."""
    n = len(spectrum)
    if n < 5:
        return 0.0
    win = 11 if n >= 11 else (n if n % 2 == 1 else n - 1)
    poly = min(3, win - 1)
    smoothed = savgol_filter(spectrum, window_length=win, polyorder=poly)
    return float(np.std(spectrum - smoothed))


def normalize(y):
    """Normalize a 1D array to [0, 1], returning zeros if constant."""
    arr = np.asarray(y, dtype=np.float64)
    span = np.max(arr) - np.min(arr)
    if abs(span) < 1e-18:
        return np.zeros_like(arr)
    return (arr - np.min(arr)) / span


def compute_pca(spectra_matrix, n_components):
    """Compute PCA via SVD on spectra matrix of shape (W, N)."""
    if spectra_matrix.shape[1] < 2:
        raise ValueError("PCA analysis requires at least 2 spectra.")
    n_samples = spectra_matrix.shape[1]
    mean = np.mean(spectra_matrix, axis=1, keepdims=True)
    centered = spectra_matrix - mean
    _, s_vals, vt = svd(centered.T, full_matrices=False)
    explained_variance = (s_vals ** 2) / (n_samples - 1)
    k = min(n_components, vt.shape[0])
    components = vt[:k].T
    return explained_variance, components


############################################# File parsing #############################################################
def _sanitize_and_sort(x_vals, y_vals):
    """Remove non-finite points and sort by descending wavenumber."""
    x_arr = np.asarray(x_vals, dtype=np.float64)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    order = np.argsort(x_arr)[::-1]
    return x_arr[order], y_arr[order]


def read_ascii_table(file_path):
    """Read two-column ASCII spectrum (CSV, DPT, TXT) with auto-detected separator."""
    x_raw, y_raw = [], []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith('"'):
                continue
            if ";" in stripped:
                parts = stripped.split(";")
            elif "\t" in stripped:
                parts = stripped.split("\t")
            elif "," in stripped:
                parts = stripped.split(",")
            else:
                parts = stripped.split()
            if len(parts) < 2:
                continue
            try:
                xv = float(parts[0].strip().replace(",", "."))
                yv = float(parts[1].strip().replace(",", "."))
            except ValueError:
                continue
            x_raw.append(xv)
            y_raw.append(yv)

    if len(x_raw) < 2:
        raise ValueError(f"File '{os.path.basename(file_path)}' does not contain valid numeric X, Y data.")
    return _sanitize_and_sort(x_raw, y_raw)


def read_spectrum_file(file_path):
    """Load a single spectrum file (CSV, DPT, TXT, SPC, Bruker OPUS)."""
    ext = os.path.splitext(file_path)[1].lower()
    is_opus_ext = ext == ".opus" or (len(ext) > 1 and ext[1:].isdigit())

    if is_opus_ext:
        if not BRUKEROPUS_AVAILABLE:
            raise ImportError(
                "brukeropus module not found.\nPlease install it via: pip install brukeropus"
            )
        opus = read_opus(file_path)
        preferred_keys = ["a", "ab", "atr", "tr", "re", "rf", "sc", "sm"]
        block = None
        for key in preferred_keys:
            if key in opus.data_keys:
                block = getattr(opus, key)
                break
        if block is None:
            for key in opus.data_keys:
                candidate = getattr(opus, key, None)
                if hasattr(candidate, "x") and hasattr(candidate, "y"):
                    block = candidate
                    break
        if block is None:
            raise ValueError(f"No data blocks with X/Y vectors found. Available: {opus.data_keys}")
        return _sanitize_and_sort(block.x, block.y)

    if ext == ".spc":
        if not SPC_AVAILABLE:
            raise ImportError(
                "SPC module not found.\nEnsure the 'spc' folder is next to vaporfit.py."
            )
        f = spc.File(file_path)
        if hasattr(f, "x") and len(f.sub) > 0:
            return _sanitize_and_sort(f.x, f.sub[0].y)
        raise ValueError("Invalid SPC file structure.")

    return read_ascii_table(file_path)


############################################# GUI ToolTip ##############################################################
class ToolTip:
    """Tooltip helper for Tkinter widgets."""

    def __init__(self, widget, text, delay=1000):
        self.widget = widget
        self.text = text
        self.tooltip_window = None
        self.delay = delay
        self.after_id = None
        self.widget.bind("<Enter>", self.schedule_tooltip)
        self.widget.bind("<Leave>", self.hide_tooltip)

    def schedule_tooltip(self, event=None):
        self.after_id = self.widget.after(self.delay, self.show_tooltip)

    def show_tooltip(self):
        if self.tooltip_window or not self.widget.winfo_ismapped():
            return
        bbox = self.widget.bbox("insert")
        if bbox:
            x, y, _, _ = bbox
        else:
            x, y = 0, 0
        x += self.widget.winfo_rootx() + 20
        y += self.widget.winfo_rooty() + 20

        self.tooltip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            tw, text=self.text, justify="left", background="lightyellow", relief="solid", borderwidth=1
        )
        label.pack(ipadx=5, ipady=2)

    def hide_tooltip(self, event=None):
        if self.after_id:
            self.widget.after_cancel(self.after_id)
            self.after_id = None
        if self.tooltip_window:
            self.tooltip_window.destroy()
            self.tooltip_window = None


############################################# Application ##############################################################
class VaporFitGUI:
    def __init__(self, root):
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.gridspec import GridSpec
        from matplotlib.patches import Rectangle

        self.plt = plt
        self.FigureCanvasTkAgg = FigureCanvasTkAgg
        self.GridSpec = GridSpec
        self.Rectangle = Rectangle

        self.root = root
        self.root.title(f"VaporFit {VERSION} — FTIR Atmospheric Correction")
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.geometry(f"{int(screen_width * 0.8)}x{int(screen_height * 0.8)}")

        # State
        self.file_paths = None
        self.atm_file_paths = None
        self.wavenb = None
        self.spectrum_data = None
        self.atmosphere_data = None
        self.wavenb_filtered = None
        self.spectra_filtered = None
        self.atm_spectra_filtered = None
        self.corr_spectra = None
        self.fit_params_for_plot = None
        self.p_components_raw = None
        self.p_components_cor = None
        self.explained_variance_raw = None
        self.explained_variance_cor = None

        self._build_ui()

    def _build_ui(self):
        menu_bar = tk.Menu(self.root)
        about_menu = tk.Menu(menu_bar, tearoff=0)
        about_menu.add_command(label="About VaporFit", command=self.display_about_info)
        menu_bar.add_cascade(label="About", menu=about_menu)
        self.root.config(menu=menu_bar)

        frame = tk.Frame(self.root)
        frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsw")
        buttons = [
            (
                "Load\nSpectra",
                self.load_spectra_files,
                "Load sample spectra (*.csv, *.dpt, *.txt, *.spc, *.opus).\nAll spectra must share the same wavenumber axis.",
            ),
            (
                "Load\nATM Files",
                self.load_atmospheric_spectra_files,
                "Load atmospheric reference spectra (*.csv, *.dpt, *.txt, *.spc, *.opus).\nMust match the sample wavenumber axis.",
            ),
            ("Correct!\n", self.perform_correction, "Apply analytical OLS atmospheric correction."),
            (
                "Find\nOptimum",
                self.find_optimal_sg_parameters,
                "Evaluate smoothness metrics (SD, SDV, SSI) across SG window widths.",
            ),
            (
                "Correction\nParameters",
                self.display_parameters_plot,
                "Plot subtraction coefficients for each atmospheric reference spectrum.",
            ),
            (
                "PCA\n",
                self.perform_pca_analysis,
                "Compare explained variance and principal components before and after correction.",
            ),
            (
                "Save\nreport",
                self.save_analysis_report,
                "Export report to CSV files (metadata, spectra, coefficients, PCA).",
            ),
            (
                "Save\nspectra",
                self.save_corrected_spectra_as_csv,
                "Export corrected spectra (corr_*.csv) next to the original files.",
            ),
            ("Close\n", self.exit_application, "Close application."),
        ]
        for i, (text, command, tooltip) in enumerate(buttons):
            btn = tk.Button(frame, text=text, command=command)
            btn.grid(row=i, column=0, padx=5, pady=5, sticky="ew")
            ToolTip(btn, tooltip, delay=1000)

        settings_frame = tk.Frame(self.root)
        settings_frame.grid(row=1, column=0, padx=10, pady=10, sticky="sew")
        labels_entries = [
            ("SG polynomial:", "3"),
            ("SG points:", "11"),
            ("Min wavenumber:", "1000"),
            ("Max wavenumber:", "2000"),
            ("PC count:", "2"),
        ]
        tooltips = {
            "SG polynomial:": "Degree of the polynomial used in Savitzky-Golay filter.",
            "SG points:": "Odd window width (number of points) for Savitzky-Golay filter.",
            "Min wavenumber:": "Minimum wavenumber for analysis (leave blank for full range).",
            "Max wavenumber:": "Maximum wavenumber for analysis (leave blank for full range).",
            "PC count:": "Number of principal components to display (run correction first).",
        }
        self.entry_widgets = {}
        for i, (label_text, default_value) in enumerate(labels_entries):
            tk.Label(settings_frame, text=label_text).grid(row=i, column=0, padx=5, pady=5, sticky="w")
            entry = tk.Entry(settings_frame, width=7)
            entry.insert(0, default_value)
            entry.grid(row=i, column=1, padx=5, pady=5, sticky="e")
            self.entry_widgets[label_text] = entry
            ToolTip(entry, tooltips[label_text], delay=1000)

        self.plot_frame = tk.Frame(self.root)
        self.plot_frame.grid(row=0, column=1, rowspan=2, padx=5, pady=5, sticky="nsew")

        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)

    def _clear_results(self):
        self.wavenb_filtered = None
        self.spectra_filtered = None
        self.atm_spectra_filtered = None
        self.corr_spectra = None
        self.fit_params_for_plot = None
        self.p_components_raw = None
        self.p_components_cor = None
        self.explained_variance_raw = None
        self.explained_variance_cor = None

    def _get_wavenumber_bounds(self):
        min_data = float(np.min(self.wavenb))
        max_data = float(np.max(self.wavenb))
        raw_min = self.entry_widgets["Min wavenumber:"].get().strip()
        raw_max = self.entry_widgets["Max wavenumber:"].get().strip()
        try:
            v1 = float(raw_min) if raw_min else min_data
        except ValueError:
            raise ValueError("Invalid 'Min wavenumber' value.")
        try:
            v2 = float(raw_max) if raw_max else max_data
        except ValueError:
            raise ValueError("Invalid 'Max wavenumber' value.")
        return min(v1, v2), max(v1, v2)

    def _load_files(self, atm=False):
        file_types = [
            ("FTIR Spectra", "*.csv *.CSV *.dpt *.DPT *.txt *.TXT *.spc *.SPC *.opus *.OPUS *"),
            ("ASCII (CSV/DPT/TXT)", "*.csv *.CSV *.dpt *.DPT *.txt *.TXT"),
            ("SPC files", "*.spc *.SPC"),
            ("Bruker OPUS / All files", "*.opus *.OPUS *"),
        ]
        selected = filedialog.askopenfilenames(filetypes=file_types)
        if not selected:
            return None, None, None

        try:
            reference_x = self.wavenb if atm else None
            loaded_spectra = []
            for file_path in selected:
                x_vals, y_vals = read_spectrum_file(file_path)
                if reference_x is None:
                    reference_x = x_vals
                else:
                    if len(x_vals) != len(reference_x) or not np.allclose(x_vals, reference_x, atol=1e-2):
                        messagebox.showerror(
                            "Error",
                            f"Wavenumber mismatch in file: {os.path.basename(file_path)}\n"
                            "All spectra must have identical range and resolution.",
                        )
                        return None, None, None
                loaded_spectra.append(y_vals)

            return reference_x, np.column_stack(loaded_spectra), selected
        except Exception as exc:
            messagebox.showerror("Error", f"Error loading files:\n{exc}")
            return None, None, None

    def load_spectra_files(self):
        wn, data, paths = self._load_files(atm=False)
        if data is None:
            return
        self.wavenb = wn
        self.spectrum_data = data
        self.file_paths = paths
        self.atmosphere_data = None
        self.atm_file_paths = None
        self._clear_results()
        self.plot_spectral_data(self.wavenb, None, self.spectrum_data, None)

    def load_atmospheric_spectra_files(self):
        if self.spectrum_data is None:
            messagebox.showwarning("Warning", "Please load sample spectra first.")
            return
        _, data, paths = self._load_files(atm=True)
        if data is None:
            return
        self.atmosphere_data = data
        self.atm_file_paths = paths
        self._clear_results()
        self.plot_spectral_data(self.wavenb, None, self.spectrum_data, self.atmosphere_data)

    def _get_filtered_data(self):
        if self.spectrum_data is None or self.wavenb is None:
            raise ValueError("Please load sample spectra first.")
        if self.atmosphere_data is None:
            raise ValueError("Please load atmospheric (ATM) spectra first.")
        min_wn, max_wn = self._get_wavenumber_bounds()
        wn_f, spec_f = filter_wavenumber_range(self.wavenb, self.spectrum_data, min_wn, max_wn)
        _, atm_f = filter_wavenumber_range(self.wavenb, self.atmosphere_data, min_wn, max_wn)
        if len(wn_f) < 5:
            raise ValueError("Selected wavenumber range contains too few data points.")
        return wn_f, spec_f, atm_f

    def perform_correction(self):
        try:
            self.plt.close("all")
            sg_poly = int(self.entry_widgets["SG polynomial:"].get())
            sg_points = int(self.entry_widgets["SG points:"].get())
            wn_f, spec_f, atm_f = self._get_filtered_data()

            corr, coeffs = fit_and_subtract_batch(spec_f, atm_f, sg_poly=sg_poly, sg_points=sg_points)

            self.wavenb_filtered = wn_f
            self.spectra_filtered = spec_f
            self.atm_spectra_filtered = atm_f
            self.corr_spectra = corr
            self.fit_params_for_plot = coeffs
            self.p_components_raw = None
            self.p_components_cor = None
            self.explained_variance_raw = None
            self.explained_variance_cor = None

            self.plot_spectral_data(wn_f, corr, spec_f, atm_f)
        except Exception as exc:
            messagebox.showerror("Error", f"An error occurred:\n{exc}")

    def find_optimal_sg_parameters(self):
        try:
            sg_poly = int(self.entry_widgets["SG polynomial:"].get())
            sg_points = int(self.entry_widgets["SG points:"].get())
            wn_f, spec_f, atm_f = self._get_filtered_data()

            min_valid = sg_poly + 2
            param_list = [sg_points + i * 2 for i in range(-4, 5)]
            param_list = [val for val in param_list if val >= min_valid and val % 2 == 1]
            if not param_list:
                start = min_valid if min_valid % 2 == 1 else min_valid + 1
                param_list = [start]
            while len(param_list) < 11:
                param_list.append(param_list[-1] + 2)

            ssi_sums, cv_sums, std_sums = [], [], []
            valid_params = []
            for param in param_list:
                if param > len(wn_f):
                    continue
                corr, _ = fit_and_subtract_batch(spec_f, atm_f, sg_poly=sg_poly, sg_points=param)
                n_spec = corr.shape[1]
                ssi_sums.append(sum(calculate_spectral_smoothness(corr[:, i]) for i in range(n_spec)))
                cv_sums.append(sum(calculate_smoothness_variance(wn_f, corr[:, i]) for i in range(n_spec)))
                std_sums.append(sum(calculate_std_after_smoothing(corr[:, i]) for i in range(n_spec)))
                valid_params.append(param)

            if not valid_params:
                raise ValueError("No valid SG window sizes fit inside the selected wavenumber range.")

            min_std_param = valid_params[int(np.argmin(std_sums))]
            min_cv_param = valid_params[int(np.argmin(cv_sums))]
            min_ssi_param = valid_params[int(np.argmin(ssi_sums))]

            plot_window = tk.Toplevel(self.root)
            plot_window.title(f"Optimum SG points search (SG poly={sg_poly})")
            plot_window.geometry("700x500")
            fig, ax1 = self.plt.subplots(dpi=80)
            ax1.plot(valid_params, normalize(std_sums), "r-", linewidth=2, label=f"SD min = {min_std_param}")
            ax1.plot(valid_params, normalize(cv_sums), "b--", linewidth=0.8, label=f"SDV min = {min_cv_param}")
            ax1.plot(valid_params, normalize(ssi_sums), "g--", linewidth=0.8, label=f"SSI min = {min_ssi_param}")
            ax1.legend(loc="best")
            ax1.set_xlabel("Window width (SG points)")
            ax1.set_ylabel("Normalized metric")
            ax1.set_title(f"Optimum SG points search for SG poly={sg_poly}")
            fig.tight_layout()

            canvas = self.FigureCanvasTkAgg(fig, master=plot_window)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception as exc:
            messagebox.showerror("Error", f"An error occurred:\n{exc}")

    def perform_pca_analysis(self):
        if self.corr_spectra is None or self.spectra_filtered is None:
            messagebox.showinfo("Error", "Please run correction first.")
            return
        try:
            pcs = int(self.entry_widgets["PC count:"].get())
            if pcs < 1:
                raise ValueError("PC count must be >= 1.")

            ev_raw, comp_raw = compute_pca(self.spectra_filtered, pcs)
            ev_cor, comp_cor = compute_pca(self.corr_spectra, pcs)
            self.explained_variance_raw = ev_raw
            self.explained_variance_cor = ev_cor
            self.p_components_raw = comp_raw
            self.p_components_cor = comp_cor

            plot_window = tk.Toplevel(self.root)
            plot_window.title("PCA")
            plot_window.geometry("1000x520")

            n_ev = max(1, len(ev_raw) - 2)
            x_values = np.arange(1, n_ev + 1)

            fig, ax = self.plt.subplots(2, 2, dpi=80, gridspec_kw={"height_ratios": [1, 2]})
            ax[0, 0].set_xlabel("PC number")
            ax[0, 0].set_ylabel("Explained variance")
            ax[0, 0].set_title("Before correction")
            ax[0, 0].plot(x_values, ev_raw[:n_ev], "o-", color="r", label="before")
            ax[0, 0].legend(loc="best")

            ax[0, 1].set_xlabel("PC number")
            ax[0, 1].set_ylabel("Explained variance")
            ax[0, 1].set_title("After correction")
            ax[0, 1].plot(x_values, ev_cor[:n_ev], "o-", color="r", label="after")
            ax[0, 1].legend(loc="best")

            initial_xlim = (float(np.max(self.wavenb_filtered)), float(np.min(self.wavenb_filtered)))
            ax[1, 0].set_xlabel("Wavenumber ($cm^{-1}$)")
            ax[1, 0].plot(self.wavenb_filtered, comp_raw, label=f"before, {comp_raw.shape[1]} PC")
            ax[1, 0].set_xlim(*initial_xlim)
            ax[1, 0].legend(loc="best")

            ax[1, 1].set_xlabel("Wavenumber ($cm^{-1}$)")
            ax[1, 1].plot(self.wavenb_filtered, comp_cor, label=f"after, {comp_cor.shape[1]} PC")
            ax[1, 1].set_xlim(*initial_xlim)
            ax[1, 1].legend(loc="best")
            fig.tight_layout()

            ax_bottom_left, ax_bottom_right = ax[1, 0], ax[1, 1]
            bottom_axes = [ax_bottom_left, ax_bottom_right]
            initial_ylim = {ax_b: ax_b.get_ylim() for ax_b in bottom_axes}
            zoom_rects = {}
            zoom_start = {}

            canvas = self.FigureCanvasTkAgg(fig, master=plot_window)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            def on_button_press(event):
                target = event.inaxes
                if target not in bottom_axes or event.xdata is None or event.ydata is None:
                    return
                if event.button == 1:
                    zoom_start[target] = (event.xdata, event.ydata)
                    if target not in zoom_rects:
                        zoom_rects[target] = self.Rectangle(
                            (event.xdata, event.ydata),
                            0,
                            0,
                            linewidth=1,
                            edgecolor="black",
                            linestyle="dashed",
                            facecolor="none",
                        )
                        target.add_patch(zoom_rects[target])
                elif event.button in (2, 3):
                    ax_bottom_left.set_xlim(*initial_xlim)
                    ax_bottom_right.set_xlim(*initial_xlim)
                    ax_bottom_left.set_ylim(*initial_ylim[ax_bottom_left])
                    ax_bottom_right.set_ylim(*initial_ylim[ax_bottom_right])
                    canvas.draw()

            def on_motion(event):
                target = event.inaxes
                if target not in bottom_axes or target not in zoom_start:
                    return
                if event.xdata is None or event.ydata is None:
                    return
                x0, y0 = zoom_start[target]
                zoom_rects[target].set_width(event.xdata - x0)
                zoom_rects[target].set_height(event.ydata - y0)
                zoom_rects[target].set_xy((x0, y0))
                canvas.draw()

            def on_button_release(event):
                target = event.inaxes
                if target not in bottom_axes or target not in zoom_rects or event.button != 1:
                    return
                x0, y0 = zoom_start[target]
                x1, y1 = event.xdata, event.ydata
                if x1 is not None and y1 is not None and abs(x1 - x0) > 1e-6 and abs(y1 - y0) > 1e-6:
                    new_xlim = (max(x0, x1), min(x0, x1))
                    new_ylim = (min(y0, y1), max(y0, y1))
                    ax_bottom_left.set_xlim(new_xlim)
                    ax_bottom_right.set_xlim(new_xlim)
                    ax_bottom_left.set_ylim(new_ylim)
                    ax_bottom_right.set_ylim(new_ylim)
                zoom_rects[target].remove()
                del zoom_rects[target]
                del zoom_start[target]
                canvas.draw()

            fig.canvas.mpl_connect("button_press_event", on_button_press)
            fig.canvas.mpl_connect("motion_notify_event", on_motion)
            fig.canvas.mpl_connect("button_release_event", on_button_release)
        except Exception as exc:
            messagebox.showerror("Error", f"An error occurred:\n{exc}")

    def display_parameters_plot(self):
        if self.fit_params_for_plot is None:
            messagebox.showinfo("Error", "Correction not yet completed.")
            return
        plot_window = tk.Toplevel(self.root)
        plot_window.title("Subtraction parameters")
        plot_window.geometry("700x500")

        x_values = np.arange(1, self.fit_params_for_plot.shape[0] + 1)
        fig, ax = self.plt.subplots(dpi=80)
        for i in range(self.fit_params_for_plot.shape[1]):
            ax.scatter(x_values, self.fit_params_for_plot[:, i], label=f"a.s. {i + 1}")
        ax.set_title("Subtraction parameters")
        ax.set_xlabel("Spectrum index")
        ax.set_ylabel("Subtraction coefficient")
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.0)
        fig.tight_layout()

        canvas = self.FigureCanvasTkAgg(fig, master=plot_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def plot_spectral_data(self, wavenb, corr_spectra=None, spectra_filtered=None, atmosphere=None):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        fig = self.plt.figure(dpi=80)
        gs = self.GridSpec(2, 2, width_ratios=[1, 1], height_ratios=[1, 2])
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        ax3 = fig.add_subplot(gs[2:])

        initial_xlim = (float(np.max(wavenb)), float(np.min(wavenb)))
        for ax in (ax1, ax2, ax3):
            ax.set_xlim(*initial_xlim)

        if spectra_filtered is not None:
            for i in range(spectra_filtered.shape[1]):
                ax1.plot(wavenb, spectra_filtered[:, i], linewidth=1, label=f"Spectrum {i + 1}")
            ax1.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)

        if atmosphere is not None:
            for i in range(atmosphere.shape[1]):
                ax2.plot(wavenb, atmosphere[:, i], linewidth=1, label=f"Vapor spec. {i + 1}")
            ax2.tick_params(
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
                right=True,
                labelright=True,
                left=False,
                labelleft=False,
            )

        if corr_spectra is not None and spectra_filtered is not None:
            for i in range(corr_spectra.shape[1]):
                ax3.plot(wavenb, corr_spectra[:, i], linewidth=1.5, label=f"Spectrum {i + 1}")
                ax3.plot(wavenb, spectra_filtered[:, i], "k--", linewidth=0.5)
            ax3.set_xlabel("Wavenumber ($cm^{-1}$)")

        initial_ylim = {ax: ax.get_ylim() for ax in (ax1, ax2, ax3)}
        fig.subplots_adjust(left=0.07, right=0.93, top=0.93, bottom=0.07, hspace=0.1, wspace=0.1)

        zoom_rects = {}
        zoom_start = {}
        canvas = self.FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        def on_button_press(event):
            ax = event.inaxes
            if ax is None or event.xdata is None or event.ydata is None:
                return
            if event.button == 1:
                zoom_start[ax] = (event.xdata, event.ydata)
                if ax not in zoom_rects:
                    zoom_rects[ax] = self.Rectangle(
                        (event.xdata, event.ydata),
                        0,
                        0,
                        linewidth=1,
                        edgecolor="black",
                        linestyle="dashed",
                        facecolor="none",
                    )
                    ax.add_patch(zoom_rects[ax])
            elif event.button in (2, 3):
                ax.set_xlim(*initial_xlim)
                ax.set_ylim(*initial_ylim[ax])
                canvas.draw()

        def on_motion(event):
            ax = event.inaxes
            if ax is None or ax not in zoom_start or event.xdata is None or event.ydata is None:
                return
            x0, y0 = zoom_start[ax]
            zoom_rects[ax].set_width(event.xdata - x0)
            zoom_rects[ax].set_height(event.ydata - y0)
            zoom_rects[ax].set_xy((x0, y0))
            canvas.draw()

        def on_button_release(event):
            ax = event.inaxes
            if ax is None or ax not in zoom_rects or event.button != 1:
                return
            x0, y0 = zoom_start[ax]
            x1, y1 = event.xdata, event.ydata
            if x1 is not None and y1 is not None and abs(x1 - x0) > 1e-6 and abs(y1 - y0) > 1e-6:
                ax.set_xlim(max(x0, x1), min(x0, x1))
                ax.set_ylim(min(y0, y1), max(y0, y1))
            zoom_rects[ax].remove()
            del zoom_rects[ax]
            del zoom_start[ax]
            canvas.draw()

        fig.canvas.mpl_connect("button_press_event", on_button_press)
        fig.canvas.mpl_connect("motion_notify_event", on_motion)
        fig.canvas.mpl_connect("button_release_event", on_button_release)

    def save_analysis_report(self):
        if self.corr_spectra is None or self.wavenb_filtered is None:
            messagebox.showwarning("Warning", "No correction results available to save.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            title="Save CSV Report Files",
        )
        if not file_path:
            return
        try:
            base_path = file_path.rsplit(".", 1)[0]
            min_wn, max_wn = self._get_wavenumber_bounds()
            sg_poly = int(self.entry_widgets["SG polynomial:"].get())
            sg_points = int(self.entry_widgets["SG points:"].get())

            with open(f"{base_path}_Information.csv", "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Version", VERSION])
                writer.writerow(["Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(["Spectra count", self.spectra_filtered.shape[1]])
                writer.writerow(["ATM spectra count", self.atm_spectra_filtered.shape[1]])
                writer.writerow(["Min wavenumber", min_wn])
                writer.writerow(["Max wavenumber", max_wn])
                writer.writerow(["SG Poly", sg_poly])
                writer.writerow(["SG Points", sg_points])
                writer.writerow([])
                writer.writerow(["Spectra Files", ""])
                for i, path in enumerate(self.file_paths or []):
                    writer.writerow([f"Spectrum {i + 1}", path])
                writer.writerow([])
                writer.writerow(["ATM Spectra Files", ""])
                for i, path in enumerate(self.atm_file_paths or []):
                    writer.writerow([f"ATM Spectrum {i + 1}", path])

            corr_data = np.column_stack((self.wavenb_filtered, self.corr_spectra))
            corr_hdr = "Wavenumbers / cm-1," + ",".join(
                f"Spectrum {i + 1}" for i in range(self.corr_spectra.shape[1])
            )
            np.savetxt(f"{base_path}_Corrected_spectra.csv", corr_data, delimiter=",", header=corr_hdr, comments="")

            orig_data = np.column_stack((self.wavenb_filtered, self.spectra_filtered))
            np.savetxt(f"{base_path}_Original_spectra.csv", orig_data, delimiter=",", header=corr_hdr, comments="")

            atm_data = np.column_stack((self.wavenb_filtered, self.atm_spectra_filtered))
            atm_hdr = "Wavenumbers / cm-1," + ",".join(
                f"ATM Spectrum {i + 1}" for i in range(self.atm_spectra_filtered.shape[1])
            )
            np.savetxt(f"{base_path}_ATM_spectra.csv", atm_data, delimiter=",", header=atm_hdr, comments="")

            if self.fit_params_for_plot is not None:
                with open(f"{base_path}_Correction_parameters.csv", "w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow([""] + [f"ATM {i + 1}" for i in range(self.fit_params_for_plot.shape[1])])
                    for i, row in enumerate(self.fit_params_for_plot):
                        writer.writerow([f"Spectrum {i + 1}"] + [f"{v:.8f}" for v in row])

            if self.explained_variance_raw is not None and self.explained_variance_cor is not None:
                pca_ev = np.column_stack(
                    (
                        np.arange(1, len(self.explained_variance_raw) + 1),
                        self.explained_variance_raw,
                        self.explained_variance_cor,
                    )
                )
                np.savetxt(
                    f"{base_path}_PCA_EV.csv",
                    pca_ev,
                    delimiter=",",
                    header="Component,EV Before Correction,EV After Correction",
                    comments="",
                )

            if self.p_components_raw is not None and self.p_components_cor is not None:
                pca_comp = np.column_stack((self.wavenb_filtered, self.p_components_raw, self.p_components_cor))
                hdr = (
                    "Wavenumbers / cm-1,"
                    + ",".join(f"PC{i + 1} Before Correction" for i in range(self.p_components_raw.shape[1]))
                    + ","
                    + ",".join(f"PC{i + 1} After Correction" for i in range(self.p_components_cor.shape[1]))
                )
                np.savetxt(f"{base_path}_PCA_Components.csv", pca_comp, delimiter=",", header=hdr, comments="")

            messagebox.showinfo("Success", "CSV report saved successfully.")
        except Exception as exc:
            messagebox.showerror("Error", f"Report save error:\n{exc}")

    def save_corrected_spectra_as_csv(self):
        if self.corr_spectra is None or self.wavenb_filtered is None or not self.file_paths:
            messagebox.showwarning("Warning", "No corrected spectra available to save.")
            return
        try:
            for i, file_path in enumerate(self.file_paths):
                dir_path = os.path.dirname(file_path)
                base_name = os.path.splitext(os.path.basename(file_path))[0]
                output_path = os.path.join(dir_path, f"corr_{base_name}.csv")
                data = np.column_stack((self.wavenb_filtered, self.corr_spectra[:, i]))
                np.savetxt(output_path, data, delimiter=",", fmt="%.6f")
            messagebox.showinfo(
                "Success",
                "CSV files saved successfully\nin the same directory as the imported spectra.",
            )
        except Exception as exc:
            messagebox.showerror("Error", f"An error occurred:\n{exc}")

    def display_about_info(self):
        messagebox.showinfo(
            "About",
            f"VaporFit v{VERSION} (Python Edition)\n"
            "Automated atmospheric correction of FTIR spectra (analytical OLS).\n\n"
            "Authors: Przemysław Pastwa, Piotr Bruździak\n"
            "Gdańsk University of Technology\n"
            "Contact: piotr.bruzdziak@pg.edu.pl\n\n"
            "References:\n"
            "• Phys. Chem. Chem. Phys., 2025, DOI: 10.1039/D5CP01007A\n"
            "• Spectrochim. Acta Part A, 2019, 223, 1–4\n"
            "• Archived v1.0 (Zenodo): record 15411176",
        )

    def exit_application(self):
        self.root.destroy()
        self.root.quit()


def main():
    root = tk.Tk()
    VaporFitGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
