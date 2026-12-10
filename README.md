# HapTalk

**A Screen-Reader-Accessible Conversational Vibrotactile Pattern Editor for Blind and Low-Vision (BLV) Users**  
*Exploratory Research Prototype (Paused) · Joint Collaboration between [HAMLab (GIST)](http://ham.gist.ac.kr/) & [TEAL (ASU)](https://hastiseifi.com/)*

**Contributors:** Gyeongdeok Kim, Kevin John, Chungman Lim, Prof. Hasti Seifi, Prof. Gunhyuk Park

---

## Overview

**HapTalk** explores how blind and low-vision (BLV) users can author, inspect, and iteratively refine vibrotactile patterns through accessible natural-language dialogue. Built on top of the **ChatHAP** framework and refined through Korean participatory design sessions with blind participants, HapTalk removes visual-first barriers with:

1. **Three-Path Conversational Signal Authoring (`app/langinterface.py`):**
   - **Parametric Generation (`app/genSignal.py`):** Synthesizes 10 kHz carrier/envelope waveforms (`50–500 Hz`, customizable duration, pulse count, per-pulse and overall amplitude envelopes).
   - **Library Navigation + Multi-Signal HapticGen Fallback (`app/navsignal.py`, `app/hapticgen.py`):** Searches the `VibViz` vibration library for sensory/metaphoric prompts and automatically falls back to **HapticGen** (returning up to 5 ranked candidate signals resampled to `10 kHz`) when library confidence is below `0.5` or novel generation is requested.
   - **Iterative Modification (`app/modifysignal.py`):** Refines the active pattern via dialogue—intensity scaling, time-stretch tempo changes, truncation/looping, time-reversal, and overall amplitude envelopes (`CONTINUOUS`, `INCREASE`, `DECREASE`, `INCREASE_DECREASE`) with peak-voltage clamping.
2. **Non-Visual & Screen-Reader Accessibility (`app/main.py`):**
   - **Guaranteed Verbal Feedback:** Announces system progress and responses via an `aria-live="assertive"` live region (with automatic concise Korean translation when needed).
   - **Screen-Reader-Safe Numpad Shortcuts:** Dedicated numeric keypad bindings that avoid conflicts with NVDA / Sense Reader navigation keys.
   - **On-Demand GPT-4o Vision Waveform Descriptions:** Generates an objective 1-sentence visual description of each vibration plot (active vs. silent segments, pulse count, envelope symmetry) announced on demand via `NumpadSubtract`.
   - **Adjustable Sped-Up Auditory Preview:** Plays an adjustable-speed (default `3.0×`) audio rendering of the vibration signal alongside physical tactile playback.
   - **Local Voice Input (Whisper STT):** Hands-free speech dictation toggled via `NumpadDecimal` with an auditory start cue (`assets/audio/beep.mp3`).

---

## Hardware Requirements & Physical Setup

| Component | Recommended Specification | Role in HapTalk |
| :--- | :--- | :--- |
| **Host PC** | Windows 10/11 PC with NI-DAQmx driver installed (or macOS/Linux in `CH_APP_MODE=DEBUG` for audio-only preview) | Runs the Streamlit interface, LLM router, optional local Whisper STT, and analog waveform output |
| **Analog Output DAQ** | National Instruments DAQ device (configured via `HAPTALK_DAQ_CHANNEL`, default `Dev1/ao0`, `10 kHz` finite analog output) | Converts generated vibration arrays into real-time analog drive voltage |
| **Amplifier & Vibrotactile Actuator** | Wideband voice-coil / linear resonant actuator calibrated to `GAIN = 2.705` (4G @ 200 Hz) | Delivers physical vibrotactile patterns to the user's hand or wrist |
| **Full-Size Keyboard (with Numpad)** | Standard keyboard or external USB numeric keypad | Provides eyes-free shortcuts without conflicting with screen reader commands |
| **Screen Reader & Audio Output** | Windows screen reader (e.g., Sense Reader / NVDA / JAWS) + headphones or speakers | Reads ARIA live announcements, waveform descriptions, and sped-up audio previews |
| **Microphone (Optional)** | USB or built-in microphone | Enables local Whisper voice dictation (`NumpadDecimal`) |

> **No NI-DAQ Hardware?** Set `CH_APP_MODE=DEBUG` in `.env` to run the full conversational workflow, GPT-4o Vision waveform descriptions, and sped-up browser audio previews on any computer without NI-DAQmx hardware.

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `Numpad0` | Move keyboard focus to the conversational input box |
| `NumpadDivide` (`/`) | Play the latest vibration pattern on the NI-DAQ actuator |
| `NumpadMultiply` (`*`) | Play the sped-up auditory preview of the latest vibration |
| `NumpadSubtract` (`-`) | Announce the objective GPT-4o Vision description of the latest waveform plot |
| `NumpadDecimal` (`.`) | Start / stop local Whisper voice recognition (plays start beep cue) |
| `Numpad1` – `Numpad5` | Select candidates 1–5 when HapticGen returns a multi-signal set |

---

## Repository Structure

```text
HapTalk/
├── app/
│   ├── main.py                # Streamlit UI, ARIA live regions, numpad shortcuts, voice input, NI-DAQ output
│   ├── langinterface.py       # GPT-4o function-calling router & GPT-4o Vision waveform describer
│   ├── genSignal.py           # 10 kHz parametric vibrotactile waveform synthesizer
│   ├── navsignal.py           # Auto / ChatHAP (VibViz) / HapticGen navigation selector
│   ├── hapticgen.py           # HapticGen multi-signal client, silence trimming & 8->10 kHz resampling
│   ├── modifysignal.py        # Amplitude, tempo, loop/truncate, reverse, and envelope modifiers
│   ├── vizSignal.py           # Normalized waveform PNG renderer
│   ├── sidebar.py             # Session controls & collaboration credits
│   ├── firebase_users.py      # Optional study logging (disabled by default via CH_DISABLE_FIREBASE=true)
│   ├── appmode.py             # Environment-driven mode & feature flags
│   ├── globalVariable.py      # Sampling rate (10 kHz), frequency/duration bounds, actuator GAIN
│   └── utilities.py           # Korean numeral speech formatting, Hangul detection, config helpers
├── assets/
│   └── audio/beep.mp3         # Auditory cue for voice recording start
├── data/
│   └── README.md              # Optional VibViz library setup instructions
├── tools/
│   └── import_vibviz.py       # CLI to convert VibViz .wav library into 10 kHz JSON
├── tests/
│   └── test_core.py           # Automated unit tests
├── requirements.txt           # Core & optional Python dependencies
├── environment.yml            # Conda environment template
└── .env.example               # Environment variables template
```

---

## Quick Start

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *(Optional: uncomment and install `nidaqmx` for NI-DAQ hardware playback, or `openai-whisper torch sounddevice pydub simpleaudio` for local voice dictation.)*

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Set `OPENAI_API_KEY` inside `.env`. To enable physical NI-DAQ output on Windows, set `CH_APP_MODE=TEST` and `HAPTALK_DAQ_CHANNEL=Dev1/ao0` (match your NI MAX device ID).

3. **Optional — Prepare VibViz library:**
   See [`data/README.md`](data/README.md) to convert VibViz `.wav` files using `tools/import_vibviz.py`. Parametric Generation, Modification, and HapticGen work even without local VibViz files.

4. **Launch HapTalk:**
   ```bash
   streamlit run app/main.py
   ```

5. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## Status & Acknowledgments

This repository archives an **exploratory, currently paused research prototype** jointly developed by **HAMLab (Gwangju Institute of Science and Technology)** and **TEAL (Arizona State University)**, extending **ChatHAP** and **HapticGen** for accessible non-visual vibrotactile authoring. No participant study recordings or personally identifiable information are included in this repository.
