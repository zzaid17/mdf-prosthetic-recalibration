# CLAUDE.md

Guidance for working in this repo. Project background, results and the repo tree are in [README.md](README.md); keep them there.

## Commits

- Conventional commits; scope optional: `type(scope): Subject`.
- **Subject starts with a capital letter**: `refactor(mdf): Move MDF analysis into mdf/`.
- Common types: `feat`, `fix`, `refactor`, `docs`. Common scopes: `mdf`, `classification`, `readme`, `filtering`.
- One commit per logical change (e.g. code change, notebook reruns/figures, README update as separate commits).
- Commit freely when asked, but **do not push without explicit confirmation**.
- The user often commits notebooks/figures themselves after rerunning them; check `git status` and staged changes before committing, and don't sweep their work into your commit.

## Environment

- Python venv at `.venv/` (gitignored): `.venv/Scripts/python` (Windows). Install from `requirements.txt`.
- Run a notebook headlessly:
  `.venv/Scripts/python -m nbconvert --to notebook --execute --inplace <notebook>`
  Afterwards strip the per-cell `metadata.execution` timestamps nbconvert adds, so diffs contain only real changes.
- Rerunning a notebook can re-render an unchanged figure with tiny pixel differences; restore it with `git checkout` if the data didn't change.

## MDF code (`mdf/`)

- All signal processing lives in `mdf/src/emg_analysis.py`; notebooks only load data and call `plot_channels`. Notebooks import it via `sys.path.insert` + `from src.emg_analysis import ...`, so a running kernel must be restarted after editing the module.
- Data are Delsys CSV exports, read with `load_delsys_csv`; columns are `ch_<n>_time` / `ch_<n>_voltage`. Sampling rate is derived from timestamps and differs per sensor (Galileo ~2222 Hz, Mini ~2148 Hz, Avanti ~1259 Hz, Maize 1000 Hz), so never hard-code `Fs`.
- Current analysis settings in every MDF notebook: `window_time=30, step_time=1, filtered=True`. EMG/FFT notebooks use `filtered=True`. `window_time`/`step_time` only affect `kind="mdf"`.
- Filter (`filter_emg`) follows the Delsys recommendation (20–450 Hz, 12 dB/oct, 60 Hz notch): a 1st-order Butterworth run with `sosfiltfilt` (two passes → 12 dB/oct, zero phase). `_filtfilt_band_edges` widens the design corners so the -3 dB points still land on 20/450 Hz after two passes. Changing `order` or switching to single-pass filtering breaks this match; update the docstring and README if you do.
- Each recording is filtered once as a whole before windowing, not per window.
- Isometric MDF changes are measured from the 15–45 s window to the last window, skipping the contraction-onset transient (explained in the README).

## When numbers or figures change

- README tables and percentages are computed from the notebooks' current settings. After changing window size, filtering or other processing, rerun the affected notebooks and recompute the README numbers; don't leave stale values.
- Figures in `mdf/figures/` are linked from the README by filename. If a figure or notebook is renamed, update the README links and repo tree in the same change.

## Classification (`classification/`)

- `data/` (~4 GB) and `tuner_logs/` (keras-tuner checkpoints) are gitignored and local-only; don't commit them.
- Trained models in `models/*.keras` are tracked; only commit models that a notebook actually produces and uses.

## Citations

- Only cite sources that can be verified. For the filter spec, link the Delsys page (https://delsys.com/support/emgworks/signal-quality-monitor/) rather than a paper citation.
