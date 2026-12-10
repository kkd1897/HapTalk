# VibViz Dataset Directory

To keep this repository lightweight (avoiding a 110+ MB waveform archive), the **VibViz** vibration library files are not bundled directly in Git.

## Optional Setup for Library Navigation (`Auto` / `Only ChatHAP` Modes)

HapTalk's **Parametric Generation**, **Iterative Modification**, and **HapticGen** modes run without local VibViz files. If you also want library retrieval over the VibViz dataset:

1. Obtain the VibViz waveform library and tag annotations (Seifi et al., *VibViz: Organizing, Visualizing and Navigating Vibration Libraries*, WHC 2015).
2. Convert the `.wav` files into 10 kHz JSON arrays:
   ```bash
   python tools/import_vibviz.py --input-dir /path/to/vibviz/wavs --output data/VibViz_files.json
   ```
3. Place the corresponding metadata files in `data/`:
   - `data/VibViz_files.json` — resampled 10 kHz vibration waveform arrays
   - `data/VibViz_tags.json` — tag vocabulary list
   - `data/VibLib-VibViz-processed.json` — resource-to-tag descriptions used by the navigation LLM
