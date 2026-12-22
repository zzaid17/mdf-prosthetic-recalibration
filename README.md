# MDF-Based Recalibration for EMG Prosthetic Gesture Classification

Research project from the **HERO Lab at the University of Calgary**, under **Dr. Junho Park**.

This repo investigates whether the **median frequency (MDF)** of surface EMG can serve as a real-time signal that a prosthetic gesture classifier needs recalibration. It analyses how MDF changes over time during repeated and sustained (isometric) wrist flexion, recorded with four different Delsys EMG sensors.

## Motivation

Myoelectric prostheses often use a machine-learning model to classify hand and wrist gestures from EMG signals. The lab's classifier was a **hybrid LSTM-CNN**. These models are trained on EMG recorded from a rested muscle, but EMG changes during use: **muscle fatigue**, electrode shift, sweat and other factors alter the signal. A model that was accurate at the start of a session can then degrade without any warning.

The proposed approach was to monitor MDF continuously and use it as a proxy for signal drift:

1. Record a baseline MDF when the model is calibrated.
2. Track MDF in sliding windows during use.
3. When MDF drops by more than a set percentage, **recalibrate** the model by retraining only its top layers on fresh data. This is fast, light transfer learning, not a full retrain.

This repo is the first step. It characterises how much MDF actually moves with fatigue and repeated movement, which tells us whether it works as a trigger and roughly where a threshold should sit.

## Background: Median Frequency

The **median frequency** is the frequency that splits the EMG power spectrum into two halves of equal power:

$$\sum_{f=0}^{\text{MDF}} P(f) = \sum_{f=\text{MDF}}^{f_{\text{Nyquist}}} P(f) = \tfrac{1}{2}\sum_{f} P(f)$$

As a muscle fatigues, muscle-fibre conduction velocity drops and motor units synchronise more. Both shift EMG power toward lower frequencies, so **MDF decreases with fatigue**. This is a well-established fatigue marker in EMG research, and it can be computed cheaply in real time without labelled data.

### How it's computed here

`compute_mdf` in [`mdf/src/emg_analysis.py`](mdf/src/emg_analysis.py):

1. Removes the DC offset (subtracts the signal mean).
2. Filters the whole recording (`filtered=True`, used by all notebooks): a **20–450 Hz Butterworth band-pass** and a **60 Hz notch** for mains interference. This follows the Delsys recommendation of a 20–450 Hz Butterworth filter with a **12 dB/oct** slope for general surface-EMG use ([Delsys](https://delsys.com/support/emgworks/signal-quality-monitor/)). A first-order Butterworth rolls off at 6 dB/oct; the code runs it forwards and backwards, which doubles that to 12 dB/oct on each edge with no time shift. Running it twice also applies the attenuation twice: designed at 20–450 Hz, the filter would end up −6 dB at those frequencies, and its −3 dB band would shrink to about 30–330 Hz. To compensate, the filter is designed with wider corners (about 13–600 Hz at the Galileo's 2222 Hz sampling rate), so that after both passes it is −3 dB at exactly 20 and 450 Hz.
3. Slides a window along the signal. All plots here use a **30 s window** in **1 s steps**. `compute_mdf` defaults to 2 s, and the notebooks pass `window_time=30`.
4. For each window, takes the FFT, keeps the non-negative frequencies, and squares the magnitude to get a power spectrum.
5. Takes MDF as the first frequency at which the **cumulative power reaches 50%** of total power.
6. Time-stamps each MDF value at the window midpoint. This means the first and last 15 s of each recording have no MDF value.

**Why 30 s:** in the repeated-flexion trial, each rep takes about 2.7 s, and MDF rises and falls within it as force and joint angle change. A 2 s window catches a different part of the movement each time, which made MDF jump by ±5–10 Hz between neighbouring windows. A 30 s window averages over roughly 11 reps and leaves only the slower fatigue trend. Each value then lags the signal by about 15 s. That delay is acceptable here because fatigue builds over minutes, and a prosthesis shouldn't need recalibrating more often than that.

## Data

All recordings are surface EMG of **wrist flexion** from a single subject, captured with the Delsys Trigno system and exported as CSV. Each file holds one alternating `time (s)` / `voltage (mV)` column pair per channel.

| Protocol | Sensor | Channels | Sampling rate | Duration | File |
|---|---|---|---|---|---|
| Repeated (dynamic) wrist flexion | Delsys Galileo | 4 | ~2222 Hz | ~81 s | `mdf/data/dynamic/galileo_wrist_flexion_reps.csv` |
| Isometric wrist flexion | Delsys Avanti | 1 | ~1259 Hz | ~182 s | `mdf/data/isometric/avanti_isometric_male.csv` |
| Isometric wrist flexion | Delsys Galileo | 4 | ~2222 Hz | ~182 s | `mdf/data/isometric/galileo_isometric_male.csv` |
| Isometric wrist flexion | Delsys Maize | 16 | 1000 Hz | ~182 s | `mdf/data/isometric/maize_isometric_male.csv` |
| Isometric wrist flexion | Delsys Mini | 1 | ~2148 Hz | ~182 s | `mdf/data/isometric/mini_isometric_male.csv` |

The four isometric sensors were recorded together in one session. Because they sample at different rates, the export pads the shorter streams with blank rows. `load_delsys_csv` strips this padding.

## Repository Structure

```
mdf-prosthetic-recalibration/
├── mdf/
│   ├── data/
│   │   ├── dynamic/               # Repeated wrist flexion (Galileo)
│   │   └── isometric/             # Sustained isometric wrist flexion (Avanti, Galileo, Maize, Mini)
│   ├── notebooks/
│   │   ├── dynamic/
│   │   │   ├── 01_raw_emg.ipynb   # Raw EMG per channel
│   │   │   ├── 02_fft.ipynb       # Frequency spectrum per channel
│   │   │   └── 03_mdf.ipynb       # MDF over time per channel
│   │   └── isometric/
│   │       ├── avanti_mdf.ipynb
│   │       ├── galileo_mdf.ipynb
│   │       ├── maize_mdf.ipynb
│   │       └── mini_mdf.ipynb
│   ├── src/
│   │   └── emg_analysis.py        # CSV loading, FFT, sliding-window MDF, plotting helpers
│   └── figures/                   # Plots exported by the notebooks
├── classification/
│   ├── notebooks/                 # CNN/LSTM grip classifiers
│   ├── models/                    # Trained Keras models saved by the notebooks
│   ├── data/                      # EMG recordings (not tracked; ~4 GB)
│   └── tuner_logs/                # keras-tuner trials (not tracked)
└── requirements.txt
```

## Results

### Repeated wrist flexion: clear MDF decline

Across the ~80 s set of repetitions, MDF falls steadily on all four Galileo channels. The table compares the first 30 s window (0–30 s) with the last (50–80 s).

| Channel | Start (Hz) | End (Hz) | Change |
|---|---|---|---|
| 1 | 104 | 73 | −30% |
| 2 | 92 | 79 | −15% |
| 3 | 102 | 74 | −28% |
| 4 | 91 | 79 | −13% |

This is the expected fatigue signature, and it is large enough for a percentage-drop threshold to detect.

![MDF over time during repeated wrist flexion](mdf/figures/dynamic_mdf.png)

<details>
<summary>Raw EMG and full-recording FFT for this trial</summary>

The filtered signal (voltage over time) and its frequency spectrum over the whole recording, after the same band-pass and notch filters used for the MDF analysis above. Before filtering, the FFT showed a sharp spike at 60 Hz from mains interference on every channel; the notch removes it.

| Raw EMG | FFT |
|---|---|
| ![](mdf/figures/dynamic_raw_emg.png) | ![](mdf/figures/dynamic_fft.png) |

</details>

### Isometric wrist flexion: inconsistent across channels

**Why the first 15 s are excluded:** on most channels, the plots show MDF climbing over the first 20–30 s before it levels off. This climb comes from how the contraction starts, not from fatigue:

- **Onset transient:** the first ~5 s of every isometric recording contain a large burst, 2–6× the amplitude of the steady contraction, most likely while the contraction ramps up to its target force. Most of its power sits at low frequencies: in 2 s windows, MDF there is only about 65–90% of its later level. The burst passes through the 20–450 Hz band-pass almost unchanged, so it is muscle activity within the EMG band, not low-frequency movement artefact.
- **Settling:** after the burst, MDF keeps rising for roughly another 10 s before it stabilises.
- **Window smearing:** MDF is power-weighted, so this high-amplitude, low-frequency burst drags down every 30 s window that contains it, i.e. every window centred before ~20 s. That stretches a ~15 s settling period into the 20–30 s climb on the plots.

Measuring change from the very first window would mostly capture this start-up effect. The changes below therefore start from the first window that excludes the first 15 s (covering 15–45 s) and end at the last window (151–181 s). The Avanti is the exception: its MDF starts high and doesn't climb, but it uses the same baseline for consistency.

The isometric results were much less consistent than the repeated ones:

- **Avanti:** clear decline, from ~130 Hz to ~113 Hz (**−13%**), with a plateau and a small rebound around 100–130 s.
- **Galileo:** channel 3 declined −15% and channel 4 −10%. Channel 2 was roughly flat (−2%). Channel 1 dipped mid-trial and then rose, ending +3%.
- **Maize (16-ch, 1000 Hz):** mostly flat for about two minutes, then a drop over the last ~30 s on all 16 channels (−2% to −9%). Overall changes ranged from −12% (channel 4) to +2%.
- **Mini:** mild decline (−5%), mostly during the first 90 s.

| Avanti | Galileo |
|---|---|
| ![](mdf/figures/isometric_avanti_mdf.png) | ![](mdf/figures/isometric_galileo_mdf.png) |

<details>
<summary>Maize (16 channels) and Mini</summary>

![](mdf/figures/isometric_maize_mdf.png)
![](mdf/figures/isometric_mini_mdf.png)

</details>

### Takeaways

- MDF declined clearly on every channel during **repeated movements**, the case most relevant to everyday prosthesis use.
- In the isometric trial, MDF trends were **inconsistent across channels**, even between channels on the same sensor during the same contraction: Galileo channel 3 fell 15% while channel 1 rose 3%. This points to electrode placement mattering, although placement wasn't recorded and there was only one trial, so this is tentative. If it holds up, a recalibration trigger would need to select or weight channels rather than average them blindly.
- MDF from short windows is too jumpy to use as a trigger: it varies ±5–10 Hz between neighbouring 2 s windows. A long window (here 30 s) smooths this out: neighbouring values typically differ by less than 1 Hz. A trigger should then compare this smoothed MDF against a **relative threshold** from a per-session baseline.
- Absolute MDF differs a lot between sensors: about 70–100 Hz on the Maize vs. about 120–160 Hz on the Galileo. The Maize's lower 1000 Hz sampling rate (500 Hz bandwidth) may contribute, though this wasn't tested. Either way, a threshold would need to be a relative change from a per-sensor baseline, not an absolute value.

## Grip Classification

`classification/` holds the gesture classifiers that MDF-triggered recalibration would act on. The notebooks classify **12 grip patterns** from 3 EMG sensors. Each sensor provides an envelope and a raw signal, giving 6 input columns per sample.

Every notebook follows the same pipeline:

1. Parse the raw recordings (`grip_1.txt` … `grip_12.txt`, repetitions separated by `#`) into one table.
2. Segment each repetition into **200-sample windows with a 50-sample step**.
3. Split the windows 70/10/20 into train, tune and test sets, then standardise.
4. Tune the hyperparameters with keras-tuner, retrain the best model and save it to `classification/models/`.

| Notebook | Model | Input |
|---|---|---|
| `cnn.ipynb` | 1D CNN | All 6 columns |
| `rnn.ipynb` | LSTM | All 6 columns |
| `cnn_ch1.ipynb` … `cnn_ch6.ipynb` | 1D CNN | One column at a time |
| `cnn_raw.ipynb` | 1D CNN | The 3 raw signals |

The EMG data is not tracked. To rerun the notebooks, put the recordings in `classification/data/emg_data_original/`. The notebooks write their processed CSVs to `classification/data/emg_data_processed/`.

## Limitations and Future Work

- **No tapering window.** Each MDF window is cut with a rectangular window, with no taper such as a Hann window. Adding one would reduce spectral leakage.
- **One subject, one movement, one trial per condition.** Results are exploratory, not statistically conclusive.
- **Dynamic contractions are non-stationary.** During repetitions, MDF also responds to changing joint angle and force, not just fatigue. Gating windows on activity level, or using time-frequency methods, would make the measurement more robust.
- **Not yet closed-loop.** The next step would link MDF drift to measured drops in classifier accuracy, choose a recalibration threshold from that relationship, and evaluate top-layer retraining of the LSTM-CNN.

## Running the Notebooks

```bash
pip install -r requirements.txt
jupyter notebook mdf/notebooks/
```

Open notebooks from their own folder; they import `mdf/src/emg_analysis.py` with a relative path. Each notebook saves its figure to `mdf/figures/`.
