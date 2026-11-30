# Device Data Agent: User Manual

Device Data Agent turns raw parameter-analyzer files (Keysight B1500, Keithley 4200A-SCS, or any CSV/Excel table)
into extracted device parameters and publication-ready figures, in one place. It replaces the
Excel → MATLAB/Python → Origin routine.

- **Hosted app (nothing to install):** <https://device-data-agent.streamlit.app>
- **Code and this manual:** <https://github.com/eknathsarkar/device-data-agent>
- **PDF version of this manual:** [Device Data Agent - User Manual.pdf](Device%20Data%20Agent%20-%20User%20Manual.pdf)

> **Data privacy.** Files uploaded to the hosted app are processed on Streamlit Community Cloud's servers and are
> not kept after your session ends. For unpublished or NDA-covered data, run the tool on your own PC
> (section 1B): it is the same program, and nothing leaves your computer.

![The whole flow: raw files, then five steps (identify, geometry, screen, extract, publish), with what the agent does and what you do at each step, the optional AI assistant, and the outputs](img/m_flow.png)

**How to read this manual:** the red numbers in each screenshot match the numbered list under it.
The screenshots use the built-in demo data, so you can follow along by pressing **Load demo**.

## Contents

1. [Open the tool](#1-open-the-tool)
2. [Try it in two minutes](#2-try-it-in-two-minutes)
3. [Step 1 · Upload & identify](#3-step-1--upload--identify)
4. [Step 2 · Geometry](#4-step-2--geometry)
5. [Step 3 · Screen](#5-step-3--screen)
6. [Step 4 · Extract](#6-step-4--extract)
7. [Step 5 · Publish](#7-step-5--publish)
8. [Get your figures into Origin](#8-get-your-figures-into-origin)
9. [AI assistant (optional)](#9-ai-assistant-optional)
10. [Extraction settings](#10-extraction-settings)
11. [For the maintainer: how an update reaches everyone](#11-for-the-maintainer-how-an-update-reaches-everyone)
12. [Troubleshooting](#12-troubleshooting)
13. [Methods and references](#13-methods-and-references)

---

## 1. Open the tool

| Way | Best for | You need |
|---|---|---|
| **A. Hosted app** | Quick use; published or non-sensitive data | A browser |
| **B. Your Windows PC** | Unpublished data; **Send to Origin** | Python 3.11 or newer (Git optional) |
| **C. GitHub Codespaces** | Your own running copy in the cloud | A GitHub account |

### A. Hosted app

1. Open <https://device-data-agent.streamlit.app>.
2. If the page says the app has gone to sleep, click **Yes, get this app back up!** and wait for it to start.
   Community Cloud apps sleep after 12 hours without visitors, and anyone who can view the app can wake it.

### B. On your Windows PC, from GitHub

1. Install Python 3.11 or newer from python.org and tick **Add python.exe to PATH** during installation.
   (With Anaconda instead: open the *Anaconda Prompt*, go to the folder with `cd`, and type `"Run locally.bat"`.)
2. Get the code: on the GitHub page click the green **Code** button → **Download ZIP**, then unzip it.
   With Git: `git clone https://github.com/eknathsarkar/device-data-agent.git`.
3. Double-click **`Run locally.bat`** in the folder. The first start installs the packages (a few minutes); later
   starts take seconds. Your browser opens the app at `http://localhost:8501`. Keep the black window open while
   you work; close it to stop the app.
4. Updates: if you cloned with Git, `Run locally.bat` fetches the newest version every time it starts. If you
   downloaded a ZIP, download it again.

### C. GitHub Codespaces

1. On the GitHub page click **Code** → **Codespaces** → **Create codespace on main**.
2. Wait while it builds. The app starts by itself and opens in a preview tab (port 8501).
   Codespaces time counts against your GitHub account's Codespaces allowance.

---

## 2. Try it in two minutes

1. Open the app and press **Load demo** in the left sidebar. Sixteen synthetic files load. They are written in
   real B1500 and Keithley layouts from physics models, so the correct answers are known exactly.
2. Click through the tabs **1 → 5** at the top. Each tab is one step; nothing needs to be typed for the demo.
3. In tab 5 press **PNG (600 dpi)** to download a figure.
4. Open **Agent log** to see every decision the agent made and every confirmation you gave:

![Agent log: time, step and detail of each decision](img/m_log.png)

Then press **Clear** and upload your own files.

---

## 3. Step 1 · Upload & identify

![Start screen with the upload box, the Load demo and Clear buttons, the settings and AI sections in the sidebar, and the step tabs](img/m_start.png)

1. Drop your files here, or click **Upload**: CSV, TXT, DAT, XLS or XLSX, up to 200 MB each, many files at once
   (for example 20 transfer-curve files from one die).
2. **Load demo** loads the example files; **Clear** removes everything.
3. **Extraction settings**: thresholds and criteria ([section 10](#10-extraction-settings)).
4. **AI assistant**: optional ([section 9](#9-ai-assistant-optional)).
5. The steps are tabs; work from left to right. **Agent log** records every decision and every confirmation.

![After loading: a summary line and one row per file layout](img/m_summary.png)

1. Summary: number of files, number of devices of each type, and number of distinct file layouts.
2. One row per **file layout** (files with identical columns form one layout). Click a row to open it, and check
   each layout once.

![One layout opened: measurement type, the agent's reason, the column mapping, the AI and template buttons, and the devices found](img/m_identify.png)

1. The layout: detected type · analyzer format · files.
2. **Measurement type**: Id–Vg (transfer), Id–Vd (output), C–V, or Other. The agent's choice is pre-selected;
   change it if it is wrong.
3. The agent's reason for its choice (what it found in the columns and sweeps) and its confidence.
4. **Column mapping**: each raw column, what it maps to (Vg, Vd, Id, Ig, V, C, G, f …) and its unit. Click a
   cell under **Maps to** or **Unit** to change it. Set columns you do not need to *ignore* (Keithley's own GM,
   IDLIN and VT columns are ignored automatically).
5. **AI: propose mapping**: asks the AI assistant for a mapping (only when the AI is on).
6. **Save as template**: remembers this mapping, so the next file with the same columns is recognised
   automatically. **Template JSON** downloads it.
7. What was found: the devices, the number of sweeps, and the conditions (drain biases, up and down sweeps,
   frequencies).

**Keithley 4200 workbooks**

- Sheets named `Run####`, `Data`, `Append1`, `Append2` … are runs of one device; they are merged into one device.
- Biases that are not in the data columns are read from the **Settings** sheet. If Settings does not record a
  drain bias, a table **Drain bias per run** appears in that layout: type the Vd of each run marked
  *not recorded*. The value applies to every file of that layout.
- Output-curve exports with numbered columns (`DrainI(1)` … `DrainI(26)`): choose **bias steps of one device**
  (usual) or **separate devices**.

**Measurements that are not C–V, Id–Vg or Id–Vd**

![The Other option with a box to describe the measurement in words and the AI: interpret description button](img/m_other.png)

1. Choose **Other (describe in words)**.
2. Describe the measurement, for example "P–V hysteresis loop of a 10 nm HZO capacitor at 1 kHz".
3. **AI: interpret description** turns the description into a plan: which columns to plot, linear or log axis,
   and which analysis. Without the AI, make the same choices by hand at the top of tab 3.
   Built-in analyses: P–V loops (2Pr, Vc, imprint, Ec = Vc/t) and two-terminal I–V leakage (J at a chosen bias).

---

## 4. Step 2 · Geometry

W, L, fin width and pad size are read from the file names where present (for example
`IdVg_W=10um_L=500nm_FinW=50nm`, `vgs-id#1_B1_L400nm_W5um`, `CV 1MHz 20x20um`, `Cgg_W=20um_L=10um`).
Check them and fill what is missing.

![Geometry tab: FinFET and GAA inputs, polarity, capacitor default, bulk edit and the per-device table](img/m_geometry.png)

1. **FinFET**: fin height and fin pitch (and fin width if it is not in the file name).
   W_eff = N_fin·(2·H_fin + W_fin), with N_fin = ⌊W/pitch⌋. Until height and pitch are set, FinFETs are
   normalized by the drawn W, and a yellow note says so.
2. **GAA nanosheet**: sheet width, thickness and number of sheets; W_eff = N_sheet·2·(W_sheet + T_sheet).
3. **Polarity**: auto (decided from where the current is high), n or p.
4. **Capacitor default**: the electrode size used when a file name has no size.
5. **Bulk edit**: type part of the device names (for example `vgs-id`, `FinW`, `Cgg`) and pick a structure
   and/or material …
6. … then press **Apply**.
7. **Per-device table**: one row per device. You can edit Structure, Material, W, L, Fin W and Area.
   *From file name* shows what was read from the name. Material: Si, Ge or GaAs (bulk analysis: doping and
   V_FB), or AOS / thin film (no bulk analysis; V_mid, C/A, CET, hysteresis and dispersion are reported).

Currents are reported per µm of W_eff, capacitance per area (µF/cm²).

---

## 5. Step 3 · Screen

![Screen tab: overlaid transfer curves with flagged devices in red, and the Keep table with flag reasons](img/m_screen.png)

1. All curves of a batch, overlaid: blue passed the checks, red was flagged. Hover to see the device; drag to
   zoom; double-click to reset.
2. How many were flagged. A batch is the files of one layout; statistics are computed within a batch only, so
   unrelated devices are never compared with each other.
3. **Keep** table: untick to drop a device, tick to keep it. Flagged devices start unticked, and the **Flags**
   column says why. The key parameters are shown to help you decide.

| Check | A device is flagged when |
|---|---|
| No turn-on / no turn-off | Id never reaches the Vth criterion, or never drops below it, within the sweep |
| Poor switching | Ion/Ioff is below the threshold in the sidebar (default 10³) |
| Gate leakage | max \|Ig\| is above 1 % of Ion |
| Weak C modulation | Cmin/Cacc is above 0.8 (leaky or shorted capacitor) |
| High dissipation | D = G/(ωC) is above 0.1 in accumulation |
| Statistical outlier | modified z-score \|M\| > 3.5 for Vth, SS, Ion (or C/A, V_FB) within the batch |
| Unusual curve shape | the leave-one-out PCA reconstruction error is an outlier within the batch |

The decision is yours: tick a flagged device back if you disagree. For *Other* measurements, this tab shows
the plan (x, y, axis scale, analysis) and the result.

---

## 6. Step 4 · Extract

![Extract tab: parameter picker, per-device table, statistics, per-sweep values, methods log and downloads](img/m_extract.png)

1. **Parameters**: choose what to report. Only parameters your sweeps support are offered (DIBL needs two drain
   biases, MW a double sweep, dispersion two frequencies).
2. One row per kept device. Columns marked `@Vd=…` or `@f=…` belong to one bias or frequency.
3. Statistics over the kept devices: median, mean, σ and n.
4. **Per-sweep values**: every sweep separately.
5. **Methods log**: how each number was obtained (method, fitting window, criterion).
6. **Download CSV**: the table.
7. **Download Excel**: summary, per-sweep values and the methods log in three sheets.

The methods are listed in [section 13](#13-methods-and-references).

---

## 7. Step 5 · Publish

![Publish tab: data and figure choices, device and bias selection, size and style options, the figure preview and the export buttons](img/m_publish.png)

1. **Data**: Id–Vg, Id–Vd, C–V or Other.
2. **Figure**: curves, or a parameter distribution (box plot of one parameter across devices).
3. **Devices**: up to 8 get distinct colours.
4. **Width / Height** in inches (the default 3.4 in is about one journal column).
5. **Colour by**: device, or bias step / frequency (a light-to-dark blue family).
6. **Return sweeps (dashed)** and **Legend** on or off.
7. Which drain biases (Id–Vg), gate biases (Id–Vd) or frequencies (C–V) to draw.
8. Id–Vg only: log axis, an extra linear panel, and a floor for the log axis (for example `1e-13` hides the
   instrument noise).
9. Preview: exactly what will be exported.
10. **PNG (600 dpi)**, **SVG** and **PDF** (fonts embedded).
11. **Origin-ready CSV**, see [section 8](#8-get-your-figures-into-origin).
12. **Send to Origin**, see [section 8](#8-get-your-figures-into-origin). It is greyed out unless the tool runs on
    a Windows PC with Origin.

Figure style (as in the group's slides): Arial, boxed axes with inward ticks on all four sides, navy axis
titles, colour-blind-safe colours, return sweeps dashed.

---

## 8. Get your figures into Origin

### Route A: Origin-ready CSV (any computer, including the hosted app)

1. In step 5 set up the curves you want and press **Origin-ready CSV**. The file has one X/Y column pair per
   curve and three header rows: Long Name, Units, and Comments (device and bias).
2. In Origin: **Data → Import from File → Single ASCII…**, tick **Show Options Dialog**, choose the file, **OK**.
3. In the import options, under the header settings: untick **Auto Determine Header Lines**, set
   **Number of Subheader Lines** to 3, **Long Names** to 1, **Units** to 2, and **Comments** from 3 to 3. **OK**.
4. Select all columns, right-click → **Set As** → **XY**, so that the columns become X Y X Y … pairs.
5. Select the columns and choose **Plot → Line**. Restyle in Origin as usual.

### Route B: Send to Origin (your Windows PC with Origin 2021 or later)

1. Run the tool on your PC ([section 1B](#b-on-your-windows-pc-from-github)). On Windows the installation includes
   the `originpro` package, which drives Origin.
2. Origin must be installed and licensed on the same PC.
3. In step 5 press **Send to Origin**. The tool opens Origin in the background, puts each curve in its own
   worksheet, draws all curves in one graph with axis titles (and a log axis for Id–Vg), and saves
   `C:\Users\<you>\DeviceDataAgent\<name>.opju` with a PNG next to it.
4. Open the `.opju` file in Origin to edit the graph.

On the hosted app this button stays greyed out: the server runs Linux and has no Origin. If **Send to Origin**
reports an error on your PC, use Route A and tell the maintainer.

---

## 9. AI assistant (optional)

- **What it does:** proposes a column mapping for an unknown file layout (step 1), and turns an *Other*
  description into a plan (step 1). Its answer is a proposal that you see and can change; it never computes a
  number. Everything else works without it.
- **Turn it on (hosted app):** sidebar → **AI assistant** → type the **group passcode** (ask Eknath). The note
  under it changes from "AI off" to "AI on".
- **Your own key:** paste it in **Anthropic API key** (kept only for your browser session). When running locally
  you can instead put `ANTHROPIC_API_KEY = "sk-ant-..."` in `.streamlit/secrets.toml` (never commit that file).
- **Cost:** each AI button press is one call to the Claude API, billed to the key's owner.
- **Model:** `claude-sonnet-5-5` by default (the **Model** field).

---

## 10. Extraction settings

Sidebar → **Extraction settings**.

| Setting | Default | Used for |
|---|---|---|
| Temperature (K) | 300 | thermal voltage: SS limit, doping from Cmin, Debye length for V_FB |
| Vth,cc criterion I0 (A) | 1e-7 | Vth (cc) at Id = I0·W/L |
| Linear region if \|Vd\| ≤ (V) | 0.2 | which Id–Vg sweeps count as linear (Vth max-gm, DIBL) |
| Ion / Ioff definition | max/min | largest and smallest \|Id\| of the sweep, or \|Id\| at two chosen Vg |
| Flag if Ion/Ioff below | 1e3 | screening |
| Outlier threshold \|M\| | 3.5 | screening (modified z-score) |
| C–V reference frequency (Hz) | 1e5 | which frequency fills the C–V summary table |
| Ron fit window \|Vd\| ≤ (V) | 0.1 | Ron fit |

---

## 11. For the maintainer: how an update reaches everyone

The hosted app follows the `main` branch of the GitHub repository: every push redeploys it.

1. Change the code in your local copy (by hand or with Claude).
2. Double-click **`Publish update.bat`**. It runs the tests (extraction against exact model answers, the whole app
   with the demo data, the AI layer and the AI button), then commits and pushes to GitHub. If a test fails,
   nothing is published.
3. Streamlit Community Cloud sees the push and redeploys within a minute or two. Users reload the page.

**Secrets on the hosted app:** share.streamlit.io → **My apps** → **⋮** next to the app → **Settings** →
**Secrets**:

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
AI_PASSCODE = "your-group-passcode"
```

If the app does not pick up a change, use **Manage app** (lower right of the app) → **⋮** → **Reboot app**.

**Adding an analyzer format:** usually nothing to code. Fix the mapping in step 1 and press **Save as template**,
then add the file to `templates/` in the repository. On the hosted app a saved template lasts only until the app
restarts, so download **Template JSON** and commit it.

**Adding a parameter:** add it to the extractor (`dda/extract_idvg.py`, `extract_idvd.py`, `extract_cv.py`), list
it in `KEY_PARAMS` in `dda/pipeline.py`, and add a check against an exact model answer in
`tests/test_extraction.py`.

| File | What it does |
|---|---|
| `app.py` | the interface (tabs, sidebar) |
| `dda/io.py` | file reading, format detection, column mapping, Keithley runs and Settings, templates |
| `dda/extract_idvg.py`, `extract_idvd.py`, `extract_cv.py`, `extract_other.py` | parameter extraction |
| `dda/screen.py`, `dda/pipeline.py` | screening statistics; glue between steps |
| `dda/plots.py` | figure style and export |
| `dda/origin.py` | Origin-ready CSV and Send to Origin |
| `dda/llm.py` | AI assistant (structured outputs) |
| `dda/synth.py`, `sample_data/` | physics-based demo and test files |
| `tests/` | the tests run by `Publish update.bat` |

---

## 12. Troubleshooting

| Symptom | What to do |
|---|---|
| "This app has gone to sleep" | Click **Yes, get this app back up!** and wait for it to start. |
| "No numeric table found" | The file has no header row with columns of numbers below it. Export as CSV from the instrument, or check that the sheet is not empty. |
| Wrong measurement type | Change it in step 1; **Save as template** to remember it. |
| Vd shown as unknown | Fill the **Drain bias per run** table in step 1. |
| Currents look 1000× off | Set the unit of the current column in the mapping (A, mA, µA, nA). |
| p-FET treated as n-FET | Set **Polarity** in step 2. |
| No N or V_FB | The depletion region has too few points and Cmin is not a plateau, or the material is AOS / thin film. |
| AI buttons greyed out | The AI is off: enter the group passcode or your own key (section 9). |
| "AI call failed: …" | The message comes from the Claude API (for example an invalid key or no credit). Tell the maintainer. |
| Send to Origin greyed out | You are on the hosted app, or Origin / originpro is missing: use the Origin-ready CSV, or run locally on Windows with Origin. |
| Slow with many files | Results are reused between clicks; only what you changed is recomputed. Upload one experiment at a time for the fastest response. |

---

## 13. Methods and references

| Parameter | Method |
|---|---|
| Vth (max-gm) | tangent at peak gm extrapolated to Id = 0, minus \|Vd\|/2 (linear region); √Id extrapolation (saturation) |
| Vth (cc) | Vg at Id = I0·W_eff/L (I0 = 100 nA by default) |
| SS | minimum dVg/dlog Id from local fits (≥ 50 mV) where log Id rises straight and monotonically, between the current floor and the Vth current; SS_1dec = smallest Vg span per decade |
| DIBL | ΔVth,cc/ΔVd, reported only for \|Vd,lin\| ≤ 0.2 V, \|Vd,sat\| ≥ 0.5 V and hysteresis < 0.1 V |
| Memory window | Vth,cc(off→on) − Vth,cc(on→off) of a double sweep |
| Ron, Id,sat, gds | slope at Vd → 0 (quadratic fit; includes contact resistance); \|Id\| at max Vd; slope of the last points |
| C/A, CET | Cacc/A; CET = ε0·3.9·A/Cacc (an EOT needs a quantum-mechanical correction) |
| N | depletion slope of 1/C²; if that window is short or not linear, from the high-frequency inversion capacitance Cmin |
| V_FB | bias where C equals the flat-band capacitance (Debye length from N) |
| V_mid, hysteresis | bias at C = (Cacc + Cmin)/2; its shift between up and down sweeps |
| Outliers, curve shape | modified z-score \|M\| > 3.5; leave-one-out PCA reconstruction error |

Every method is checked against exact answers from physics models (an EKV transistor model and an exact
Poisson-solution MOS capacitor, written in real analyzer layouts with noise) by `tests/test_extraction.py`.

References: D. K. Schroder, *Semiconductor Material and Device Characterization*, 3rd ed. (Wiley, 2006);
A. Ortiz-Conde et al., *Microelectron. Reliab.* 42, 583 (2002); E. H. Nicollian and J. R. Brews,
*MOS Physics and Technology* (Wiley, 1982); B. Iglewicz and D. Hoaglin, *How to Detect and Handle Outliers*
(ASQC, 1993).
