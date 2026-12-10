"""Convert VibViz WAV library files into a resampled 10 kHz JSON archive for HapTalk.

Usage:
    python tools/import_vibviz.py --input-dir /path/to/vibviz/wavs --output data/VibViz_files.json
"""

import argparse
import json
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample


def load_wave_files(directory: Path) -> dict:
    """Read all 16-bit PCM .wav files in directory."""
    wave_files = {}
    for file_path in sorted(directory.glob("*.wav")):
        try:
            with wave.open(str(file_path), "rb") as wf:
                wave_files[file_path.stem] = {
                    "frame_rate": wf.getframerate(),
                    "num_frames": wf.getnframes(),
                    "duration": wf.getnframes() / wf.getframerate(),
                    "data": wf.readframes(wf.getnframes()),
                }
        except Exception as exc:
            print(f"Error loading {file_path.name}: {exc}")
    return wave_files


def downsample_data(data: list[float], original_frame_rate: int, target_frame_rate: int):
    ratio = target_frame_rate / original_frame_rate
    return resample(data, max(1, int(len(data) * ratio)))


def build_vibviz_json(input_dir: Path, output_file: Path, sample_rate: int = 10000) -> int:
    wave_files = load_wave_files(input_dir)
    for filename, entry in wave_files.items():
        samples = np.frombuffer(entry["data"], dtype=np.int16).astype(np.float64) / (2**15)
        resampled = downsample_data(samples.tolist(), entry["frame_rate"], sample_rate).tolist()
        entry["data"] = resampled
        entry["num_frames"] = len(resampled)
        entry["frame_rate"] = sample_rate
        entry["duration"] = entry["num_frames"] / sample_rate
        print(f"Processed {filename}: {entry['num_frames']} samples ({entry['duration']:.2f}s @ {sample_rate} Hz)")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(wave_files, f)
    print(f"Saved {len(wave_files)} waveforms to {output_file}")
    return len(wave_files)


def main():
    parser = argparse.ArgumentParser(description="Convert VibViz .wav library to HapTalk JSON format.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing VibViz .wav files.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/VibViz_files.json"),
        help="Destination JSON path (default: data/VibViz_files.json).",
    )
    parser.add_argument("--sample-rate", type=int, default=10000, help="Target sample rate in Hz (default: 10000).")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    build_vibviz_json(args.input_dir, args.output, args.sample_rate)


if __name__ == "__main__":
    main()
