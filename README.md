# VaporFit 2.0: Automated Atmospheric Correction in FTIR Spectroscopy

**VaporFit** is an open-source, standalone software tool for automated water vapor and CO₂ atmospheric correction in FTIR spectroscopy.  
It uses an exact least-squares formulation on Savitzky–Golay high-pass residuals to dynamically optimize subtraction coefficients for multiple reference atmospheric spectra.

> **Version 1.0 (Publication Archive):**  
> The version used in *Phys. Chem. Chem. Phys.* **2025** ([DOI: 10.1039/D5CP01007A](https://doi.org/10.1039/D5CP01007A)) is permanently archived without changes at:
> - **Zenodo record (v1.0):** https://zenodo.org/records/15411176
> - **GitHub Release (v1.0):** https://github.com/piobruzdpg/VaporFit/releases/tag/v1.0
>
> *(Note: In the original v1.0 release, internal script/file names carried the label `0.1`. Starting with **v2.0.0**, version numbering is unified across both the Python and Rust editions.)*

---

## Authors

**Przemysław Pastwa** and **Piotr Bruździak**  
Department of Physical Chemistry, Gdańsk University of Technology  
Narutowicza 11-12, 80-233 Gdańsk, Poland  
Contact: *piotr.bruzdziak@pg.edu.pl*

---

## What's New in VaporFit 2.0

- **Unified versioning (`2.0.0`)** across source code, UI, reports, and GitHub Releases.
- **Exact analytical OLS solver** (`SG(y) - y` vs. `SG(A) - A`), replacing iterative `scipy.optimize.least_squares` (same mathematical optimum as v1.0 and SpectroHub 2.0, ~9–70× faster in Python; single SVD factorization per batch/window in Rust).
- **Expanded spectral format support**:
  - **Python edition (`vaporfit.py`)**: CSV, DPT, TXT (auto-detected delimiter `;`, tab, `,`, whitespace, Polish decimal comma), SPC (via local `spc/`), and **Bruker OPUS** (`.opus` and numeric extensions via `brukeropus`).
  - **Rust edition (`rust/`)**: zero-dependency native GUI supporting CSV, DPT, TXT, **SPC** (new & old formats), **Bruker OPUS**, and **Thermo OMNIC (`.spa`, `.spg`)**, plus folder loading and dark/light theme.
- **Separate native macOS builds** (available on the [Releases](https://github.com/piobruzdpg/VaporFit/releases) page, no longer committed directly into the git tree):
  - `VaporFit_2.0.0_macOS_AppleSilicon_arm64.zip` (M1–M4 and newer)
  - `VaporFit_2.0.0_macOS_Intel_x86_64.zip` (Intel-based Macs)
- **Bug fixes & numerical safeguards**:
  - Fixed reloading a second sample dataset with a different wavenumber grid in the Rust edition.
  - Switched Rust SVD solver tolerance to a relative threshold matching `numpy.linalg.lstsq(..., rcond=None)`.
  - Fixed PCA zoom/right-click reset behavior in the Python edition.
  - Guarded derivative smoothness (SDV) against duplicate wavenumbers, adapted smoothing window (SD) on short spectral ranges, added bounds checking for `.spg` files, and properly escaped file paths in CSV reports.

---

## Repository Contents

| Path | Description |
|---|---|
| `vaporfit.py` | Standalone Python 3.11+ edition (Tkinter, NumPy, SciPy, Matplotlib) |
| `spc/` | Bundled SPC binary reader used by `vaporfit.py` |
| `requirements.txt` | Python dependencies |
| `rust/` | Native Rust edition (`vaporfit_rs` 2.0.0: `eframe`/`egui_plot`, `nalgebra`) |
| `test_data_betaine_set.zip` | 29 spectra of glycine betaine solutions + 2 atmospheric spectra |
| `test_data_D2O-H2O_set.zip` | 11 spectra of D₂O/H₂O mixtures + 3 atmospheric spectra |
| `test_data_urea_evaporation_set.zip` | 20 spectra of evaporating urea solution + 2 atmospheric spectra |
| `VaporFit_0_1_User_Guide.pdf` | User guide (workflow applies directly to v2.0) |
| `LICENSE.pdf` | GNU GPL v3.0 + citation requirement |

*(Legacy v1.0 compiled binaries for Windows and macOS M4 remain preserved in the `v1.0` GitHub Release and Zenodo archive.)*

---

## Quick Start

### 1. Precompiled macOS Apps (Rust Edition)
Download the matching archive from [Releases](https://github.com/piobruzdpg/VaporFit/releases):
- **Apple Silicon (M1–M4):** `VaporFit_2.0.0_macOS_AppleSilicon_arm64.zip`
- **Intel Mac:** `VaporFit_2.0.0_macOS_Intel_x86_64.zip`

Because the apps are ad-hoc signed rather than notarized with an Apple Developer certificate, macOS Gatekeeper may block the first launch. If that happens, run:
```bash
xattr -cr /path/to/VaporFit.app
```

### 2. Run from Source (Python)
```bash
pip install -r requirements.txt
python3 vaporfit.py
```

### 3. Build from Source (Rust)
```bash
cd rust
cargo test
cargo build --release
```

---

## References (Citation Requirement)

If you use VaporFit in your research, please cite:

- Pastwa P., Bruździak P., *VaporFit: An Open-Source Software for Accurate Atmospheric Correction of FTIR Spectra*, *Physical Chemistry Chemical Physics*, **2025**, DOI: [10.1039/D5CP01007A](https://doi.org/10.1039/D5CP01007A)
- Bruździak P., *Vapor correction of FTIR spectra – A simple automatic least squares approach*, *Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy*, **2019**, *223*, 1–4, DOI: [10.1016/j.saa.2019.117373](https://doi.org/10.1016/j.saa.2019.117373)
