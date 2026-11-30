# Device Data Agent

**Open the app:** <https://device-data-agent.streamlit.app> · **User manual:** [docs/USER_GUIDE.md](docs/USER_GUIDE.md) ([PDF](docs/Device%20Data%20Agent%20-%20User%20Manual.pdf))

From raw parameter-analyzer files to extracted device parameters and publication-ready figures, in one tool.
Built for the device research group workflow (ECE 8803 *AI for Semiconductors*, Fall 2026 final project).

**Before:** Excel → MATLAB/Python scripts (rewritten whenever the export format changes) → Origin.
**Now:** upload → the agent identifies the format and measurement → you confirm, add geometry, screen devices, pick parameters → export figures (PNG/SVG/PDF or straight into Origin).

## What it does

| Step | What happens |
|---|---|
| 1. Upload & identify | Reads CSV/TXT/XLS/XLSX. Detects Keysight B1500 (EasyEXPERT CSV), Keithley 4200A-SCS (Clarius/KITE, incl. CVU `*_AB` columns) and generic tables; maps columns to canonical quantities with units; guesses **C–V / Id–Vg / Id–Vd / Other**. You confirm or edit. Unknown layouts: edit the mapping (or ask the AI), then **Save as template** so the next file of that layout is recognised automatically. |
| 2. Geometry | Planar (W, L), FinFET (W_eff = N_fin·(2H_fin + W_fin)), GAA nanosheet (W_eff = N_sheet·2·(W + T)); capacitor area; semiconductor permittivity. Per-device overrides. |
| 3. Screen | Overlaid raw curves; physics checks (no turn-on, poor Ion/Ioff, gate leakage, weak C modulation, high dissipation), statistical outliers (modified z-score) and curve-shape anomalies (leave-one-out PCA). Flagged devices start unticked. |
| 4. Extract | Id–Vg: Vth (max-gm, constant current), SS, gm,max, Ion, Ioff, Ion/Ioff, DIBL, memory window / hysteresis. Id–Vd: Ron, Id,sat, gds. C–V: C/A, CET, Cmin/Cacc, doping, V_FB, hysteresis, frequency dispersion. Other: P–V loops (2Pr, Vc, Ec) and I–V leakage. Only parameters the sweeps support are offered. Every number has a method log. CSV/Excel export. |
| 5. Publish | Journal-style figures (inward ticks, Arial, 600 dpi PNG, vector SVG/PDF with embedded fonts), colour-blind-safe palette, parameter distributions. Origin-ready CSV, or direct export into Origin via `originpro` when run on Windows with Origin installed. |

The LLM never produces numbers: it only proposes column mappings and analysis plans (JSON-schema constrained), which you confirm; deterministic code computes everything.

## Run locally

Windows: double-click **`Run locally.bat`** (installs the packages on first start). Or:

```bash
git clone https://github.com/eknathsarkar/device-data-agent.git
cd device-data-agent
pip install -r requirements.txt
streamlit run app.py
```

Optional AI features: put `ANTHROPIC_API_KEY = "sk-..."` in `.streamlit/secrets.toml` (never commit it), set it as an environment variable, or paste it in the sidebar.

Origin export: Windows + Origin 2021 or later, `pip install originpro` (included in requirements on Windows). Output goes to `~/DeviceDataAgent/`.

## Shared deployment

The app is hosted on Streamlit Community Cloud from this repository (<https://device-data-agent.streamlit.app>). Community Cloud watches the repo, so every `git push` to `main` updates the shared app; group members just reload the link. On Windows, **`Publish update.bat`** runs the tests, commits and pushes in one step. Files uploaded to the hosted app are processed on the server; for unpublished data, run it locally (same code, `git pull` to update).

## Tests

```bash
python tests/test_extraction.py   # every extracted parameter vs. the exact answer from the generating physics model
python tests/test_app.py          # headless UI run of the full demo flow
```

`sample_data/` holds synthetic, physics-based files in real analyzer layouts (EKV transistor model; exact Poisson-solution MOS capacitor), used by the tests and the **Load demo data** button.

## Methods (summary)

- **Vth (max-gm)**: linear-extrapolation at peak gm, minus |Vd|/2 (linear region); √Id extrapolation (saturation). **Vth (cc)**: Vg at Id = I0·W/L (I0 default 100 nA).
- **SS**: min dVg/dlog10(Id) from local fits spanning ≥ 50 mV, between 100× noise floor and the Vth current; SS_1dec = smallest Vg span per decade.
- **DIBL** = ΔVth,cc/ΔVd. **Memory window** = Vth,cc(off→on) − Vth,cc(on→off).
- **Ron**: slope at Vd → 0 from a quadratic fit over |Vd| ≤ 0.1 V (includes contact resistance).
- **CET** = ε0·3.9·A/Cacc (an EOT needs quantum-mechanical correction). **Doping** from the depletion slope of 1/C². **V_FB** at the flat-band capacitance (Debye length from the doping).
- **Outliers**: modified z-score |M| > 3.5. **Curve shape**: leave-one-out PCA reconstruction error.

References: D. K. Schroder, *Semiconductor Material and Device Characterization*, 3rd ed. (Wiley, 2006); A. Ortiz-Conde et al., *Microelectron. Reliab.* 42, 583 (2002); E. H. Nicollian and J. R. Brews, *MOS Physics and Technology* (Wiley, 1982); B. Iglewicz and D. Hoaglin, *How to Detect and Handle Outliers* (ASQC, 1993).

## Project layout

```
app.py                 Streamlit interface
dda/io.py              file reading, format detection, header mapping, sweep splitting, templates
dda/extract_idvg.py    transfer-curve parameters
dda/extract_idvd.py    output-curve parameters
dda/extract_cv.py      C–V parameters
dda/extract_other.py   P–V loops, I–V leakage
dda/screen.py          outlier statistics and curve-shape anomaly
dda/pipeline.py        geometry, extraction and screening glue
dda/plots.py           interactive and publication figures
dda/origin.py          Origin-ready CSV and originpro automation
dda/llm.py             optional LLM proposals (mapping, analysis plan)
dda/synth.py           physics-based synthetic data and demo files
templates/             saved file-layout templates (commit them to share with the group)
```
