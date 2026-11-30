# Device Data Agent: user guide

Device Data Agent takes the raw files from a parameter analyzer (Keysight B1500, Keithley 4200A-SCS, or
any CSV/Excel table) and returns extracted device parameters and publication-ready figures, in one place.
It replaces the Excel → MATLAB/Python → Origin routine.

- **Hosted app (no install):** <https://device-data-agent.streamlit.app>
- **Code and issues:** <https://github.com/eknathsarkar/device-data-agent>

> **Data privacy.** Files you upload to the hosted app are processed on Streamlit Community Cloud's servers
> and are not stored after your session ends. For unpublished or NDA-covered data, run the app on your own PC
> (section 7): it is the same program, and nothing leaves your computer.

---

## 1. The five steps at a glance

| Step (tab) | What you do | What the agent does |
|---|---|---|
| 1 · Upload & identify | Drop files; confirm the measurement type | Recognises the analyzer format, maps columns to Vg, Vd, Id, C, f …, merges runs, reads biases from the Keithley *Settings* sheet |
| 2 · Geometry | Check W, L, area; set structure and material | Reads W, L, fin width and pad size from file names; computes W_eff |
| 3 · Screen | Untick devices you do not want | Flags broken devices and statistical outliers; flagged devices start unticked |
| 4 · Extract | Choose parameters | Extracts them with textbook methods and logs how each number was obtained |
| 5 · Publish | Choose devices, sweeps and size | Draws journal-style figures (PNG 600 dpi, SVG, PDF) and an Origin-ready file |

The **Agent log** tab records every decision the agent made and every confirmation you gave.

![Upload and identify](img/tab1.png)

---

## 2. Step 1: Upload & identify

1. Drag your files into the upload box (CSV, TXT, DAT, XLS, XLSX; up to 200 MB each). You can drop a whole
   batch at once, for example 20 transfer-curve files from one die.
2. Files with the same column layout are grouped. For each group check:
   - **Measurement type**: Id–Vg (transfer), Id–Vd (output), C–V, or *Other (describe in words)*.
     The agent's guess and its reason are shown under the choice.
   - **Column mapping**: each column of the file and what it was mapped to (Vg, Vd, Id, Ig, C, G, f …) with its
     unit. Change a row if it is wrong. Columns mapped to *ignore* are not used (for example Keithley's own
     GM, IDLIN and VT columns).
   - **Numbered column groups** (e.g. `DrainI(1) … DrainI(26)` in a Keithley output-curve export): choose whether they
     are bias steps of one device (usual) or separate devices.
3. **Save as template** remembers the mapping for this layout; the next file with the same headers is
   recognised automatically. Commit the `templates/` folder to share layouts with the group.

**Keithley 4200 workbooks.** Sheets named `Run####` or `Data`, `Append1`, `Append2` … are runs of one device
(for example Vd = 0.05 V and 1 V, or 22 frequencies). They are merged into one device. When a file has no
drain-voltage column, the agent reads Vd from the *Settings* sheet. If Settings does not record it for some
runs, a small table asks you for those values; what you enter applies to every file of that layout.

**Other measurements.** Choose *Other* and describe the measurement in words (for example "P–V loop of a
10 nm HZO capacitor at 1 kHz"). With an API key (section 6) the assistant proposes which columns to plot
and which analysis to run; without one you pick them yourself in step 3. Built in: P–V loops (2Pr, Vc,
imprint, Ec) and two-terminal I–V leakage (J at a chosen bias).

---

## 3. Step 2: Geometry

![Geometry](img/tab2.png)

- The table lists every device with **W, L, fin width and area read from its file name** (for example
  `IdVg_W=10um_L=500nm_FinW=50nm`, `vgs-id#1_B1_L400nm_W5um`, `CV 1MHz 20x20um`, `Cgg_W=20um_L=10um`).
  The *From file name* column shows what was found. Edit any cell to correct it.
- **Structure** per device: *Planar* (W_eff = W), *FinFET* (W_eff = N_fin·(2·H_fin + W_fin) with
  N_fin = ⌊W/pitch⌋; enter fin height and pitch above the table), or *GAA nanosheet*
  (W_eff = N_sheet·2·(W_sheet + T_sheet)). Currents are reported per µm of W_eff.
- **Material** for capacitors: Si, Ge, GaAs (bulk analysis: doping and V_FB) or *AOS / thin film*
  (no bulk depletion analysis; V_mid, C/A, CET, hysteresis and frequency dispersion are reported).
- **Bulk edit:** type part of a name (e.g. `vgs-id`, `Cgg`), pick a structure or material and press **Apply**.

---

## 4. Step 3: Screen

![Screen](img/tab3.png)

All curves of a batch are overlaid; blue passed the checks, red was flagged. A device is flagged when:

| Check | Rule |
|---|---|
| No turn-on / no turn-off | Id never reaches the Vth criterion, or never drops below it, within the sweep |
| Poor switching | Ion/Ioff below the threshold in the sidebar (default 10³) |
| Gate leakage | max \|Ig\| above 1 % of Ion |
| Weak C modulation | Cmin/Cacc above 0.8 (leaky or shorted capacitor) |
| High dissipation | D = G/(ωC) above 0.1 in accumulation |
| Statistical outlier | modified z-score \|M\| > 3.5 for Vth, SS, Ion (or C/A, V_FB) within the batch |
| Unusual curve shape | leave-one-out PCA reconstruction error is an outlier within the batch |

Flagged devices start **unticked**; tick them back if you disagree. The decision is yours.

---

## 5. Step 4: Extract

![Extract](img/tab4.png)

Pick the parameters to report. Only parameters the sweeps support are offered (DIBL needs two drain biases,
memory window needs a double sweep, dispersion needs two frequencies). Each batch shows a table, statistics over the
kept devices, the per-sweep values and a **methods log**. Download as CSV or Excel (summary, per-sweep values, methods).

| Parameter | Method |
|---|---|
| Vth (max-gm) | tangent at peak gm extrapolated to Id = 0, minus \|Vd\|/2 (linear region); √Id extrapolation (saturation) |
| Vth (cc) | Vg at Id = I0·W_eff/L (I0 = 100 nA by default, sidebar) |
| SS | minimum dVg/dlog Id from local fits (≥ 50 mV) where log Id rises straight and monotonically, between the current floor and the Vth current; SS_1dec = smallest Vg span per decade |
| DIBL | ΔVth,cc/ΔVd, reported only for \|Vd,lin\| ≤ 0.2 V, \|Vd,sat\| ≥ 0.5 V and hysteresis < 0.1 V |
| Memory window | Vth,cc(off→on) − Vth,cc(on→off) of a double sweep |
| Ron, Id,sat, gds | slope at Vd → 0 (quadratic fit, includes contact resistance); \|Id\| at max Vd; slope of the last points |
| C/A, CET | Cacc/A; CET = ε0·3.9·A/Cacc (a quantum-mechanical correction is needed for EOT) |
| N | depletion slope of 1/C²; if that window is short or not linear, from the HF inversion capacitance Cmin |
| V_FB | bias where C equals the flat-band capacitance (Debye length from N) |
| V_mid, hysteresis | bias at C = (Cacc + Cmin)/2; its shift between up and down sweeps |

References: D. K. Schroder, *Semiconductor Material and Device Characterization*, 3rd ed. (2006);
A. Ortiz-Conde et al., *Microelectron. Reliab.* 42, 583 (2002); E. H. Nicollian and J. R. Brews,
*MOS Physics and Technology* (1982); B. Iglewicz and D. Hoaglin, *How to Detect and Handle Outliers* (1993).

---

## 6. Step 5: Publish, and the AI assistant

![Publish](img/tab5.png)

- Choose the data type, devices (up to 8 get distinct colours), the bias steps or frequencies, and the figure size.
- **Colour by device** or **by bias step / frequency** (a light-to-dark blue family).
- Log or linear axis; an extra linear panel for transfer curves; a floor for the log axis to hide the instrument noise.
- Downloads: **PNG (600 dpi)**, **SVG** and **PDF** (fonts embedded), **Origin-ready CSV**
  (import in Origin as *Single ASCII* with header lines 1 = Long Name, 2 = Units, 3 = Comments),
  and **Send to Origin** when running locally on Windows with Origin 2021 or later (makes an `.opju` project).
- Or switch *Figure* to **Parameter distribution** for a box plot of any extracted parameter across devices.

**AI assistant (optional, sidebar).** With an Anthropic API key the assistant can propose a column mapping
for an unknown file layout and turn an *Other* description into an analysis plan. It returns structured JSON
that you confirm; it never computes or changes a number. On the hosted app the group key is used only after you
enter the **group passcode** (ask Eknath); you can also paste your own key, which is kept only for your browser session.

---

## 7. Run it on your own PC (Windows)

1. Install Python 3.11 or newer (Anaconda or Miniconda is fine) and Git.
2. Get the code (once): `git clone https://github.com/eknathsarkar/device-data-agent.git`
3. Double-click **`Run locally.bat`** in the folder. The first start installs the packages; later starts are fast.
   Your browser opens the app at `http://localhost:8501`.
4. To get the newest version later: `git pull` in the folder (or run `Run locally.bat`, which pulls first).

Optional: `pip install originpro` for **Send to Origin** (needs Origin 2021 or later on the same PC).
For the AI assistant locally, paste a key in the sidebar or put `ANTHROPIC_API_KEY = "..."` in
`.streamlit/secrets.toml` (this file is ignored by git; never commit it).

---

## 8. For the maintainer: publishing an update

The hosted app follows the `main` branch of the GitHub repository: **every push redeploys it**, and everyone
gets the new version on their next page load.

1. Edit the code in your local clone.
2. Run the tests: `python tests/test_extraction.py` and `python tests/test_app.py`.
3. Double-click **`Publish update.bat`** (runs the tests, then commits everything and pushes to GitHub),
   or run `git add -A && git commit -m "what changed" && git push`.
4. Watch the app at share.streamlit.io; if a new package was added to `requirements.txt`, the app reboots by itself.

**Secrets on the hosted app** (share.streamlit.io → the app → *Settings* → *Secrets*):
```toml
ANTHROPIC_API_KEY = "sk-ant-..."
AI_PASSCODE = "your-group-passcode"
```
Set a monthly spend limit for the key in the Claude Console.

**Adding a new analyzer format:** usually nothing to code. Upload a file, fix the mapping in step 1,
press *Save as template*, and commit the new file in `templates/`. New header names can also be added to
`ALIASES` in `dda/io.py`.

**Adding a parameter:** add it to the extractor (`dda/extract_idvg.py`, `extract_idvd.py`, `extract_cv.py`),
list it in `KEY_PARAMS` in `dda/pipeline.py`, and add a check against an exact model answer in
`tests/test_extraction.py`.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| "No numeric table found" | The file has no header row with at least two columns of numbers below it. Export as CSV from the instrument, or check that the sheet is not empty. |
| Wrong measurement type | Change it in step 1; *Save as template* to remember it. |
| Vd shown as unknown | Fill the run table in step 1 (Keithley files whose Settings sheet does not record Vd). |
| Currents look 1000× off | Set the unit of the current column in the mapping table (A, mA, µA, nA). |
| p-FET treated as n-FET | Set *Polarity* in step 2 (auto-detection uses where the current is high). |
| No N or V_FB | The depletion region has too few points and Cmin is not a plateau, or the material is *AOS / thin film*. |
| Slow with many files | Each click re-uses earlier results; only what you changed is recomputed. Upload one experiment at a time for the fastest response. |
