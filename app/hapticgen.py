import base64
import logging
import os
from typing import List, Optional, Tuple

import numpy as np
import requests
from scipy.signal import resample_poly

from .globalVariable import GAIN, SAMPLE_RATE

logger = logging.getLogger("HapTALK")

DEFAULT_HAPTICGEN_MODEL = os.getenv("HAPTICGEN_MODEL_NAME", "51eabea7_d684b3a7")


def trim_silence(
    signal: np.ndarray,
    threshold: Optional[float] = None,
    end: bool = True,
    start: bool = False,
    padding_samples: int = 150,
) -> np.ndarray:
    """Trim silence from the start and/or end of a signal while keeping padding samples."""
    if signal.size == 0:
        return signal

    abs_signal = np.abs(signal)
    if threshold is None:
        threshold = max(float(np.percentile(abs_signal, 10)), 0.01)

    non_silent_indices = np.where(abs_signal > threshold)[0]
    if non_silent_indices.size == 0:
        return signal

    start_idx = int(non_silent_indices[0]) if start else 0
    end_idx = int(non_silent_indices[-1]) + 1 if end else len(signal)

    start_idx = max(0, start_idx - padding_samples)
    end_idx = min(len(signal), end_idx + padding_samples)

    trimmed = signal[start_idx:end_idx]
    logger.debug(
        "Trimming signal: start_idx=%d, end_idx=%d, length=%d->%d",
        start_idx,
        end_idx,
        len(signal),
        len(trimmed),
    )

    if len(trimmed) < 0.05 * len(signal):
        return signal

    return trimmed


def is_hapticgen_configured() -> bool:
    """Return True when both HAPTICGEN_API_URL and BEAM_CLOUD_API_KEY are configured."""
    return bool(os.getenv("HAPTICGEN_API_URL") and os.getenv("BEAM_CLOUD_API_KEY"))


def generate_with_hapticgen(
    prompt: str,
    model_name: str = DEFAULT_HAPTICGEN_MODEL,
    use_sampling: bool = True,
    top_k: int = 250,
    top_p: float = 0.0,
    temperature: float = 1.0,
    cfg_coef: float = 3.0,
    api_key: Optional[str] = None,
    beam_api_url: Optional[str] = None,
    n_at_once: int = 5,
    sorted_top_n: int = 5,
    apply_trim_silence: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[str]]:
    """Send a multi-signal generation request to a HapticGen inference endpoint.

    Returns lists of resampled 10 kHz waveforms, time axes, durations, and prompts.
    """
    resolved_key = api_key or os.getenv("BEAM_CLOUD_API_KEY")
    if not resolved_key:
        raise ValueError("Set BEAM_CLOUD_API_KEY in .env or pass api_key explicitly to use HapticGen.")

    resolved_url = beam_api_url or os.getenv("HAPTICGEN_API_URL")
    if not resolved_url:
        raise ValueError("Set HAPTICGEN_API_URL in .env or pass beam_api_url explicitly to use HapticGen.")

    payload = {
        "prompt": prompt,
        "model_name": model_name,
        "use_sampling": use_sampling,
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "cfg_coef": cfg_coef,
        "n_at_once": n_at_once,
        "resp_type": "sorted",
        "sorted_top_n": sorted_top_n,
        "create_variants": True,
        "normalize_output": True,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {resolved_key}",
    }

    resp = requests.post(resolved_url, headers=headers, json=payload, timeout=60)
    if not resp.ok:
        raise RuntimeError(f"HapticGen API error {resp.status_code}: {resp.text}")

    result = resp.json()
    wavs_b64 = result.get("wavs")
    prompts = result.get("prompts")

    if isinstance(wavs_b64, dict) and "error" in wavs_b64:
        raise RuntimeError(f"HapticGen generation error: {wavs_b64['error']}")

    if not (isinstance(wavs_b64, list) and isinstance(prompts, list) and len(wavs_b64) == len(prompts)):
        raise RuntimeError(f"Invalid response from HapticGen endpoint: {result!r}")

    wavs_bytes = [base64.b64decode(b64) for b64 in wavs_b64]

    signal_list: List[np.ndarray] = []
    t_list: List[np.ndarray] = []
    duration_list: List[float] = []

    original_sample_rate = 8000  # 8 kHz HapticGen output
    new_sample_rate = SAMPLE_RATE

    for raw_pcm in wavs_bytes:
        data_u8 = np.frombuffer(raw_pcm, dtype=np.uint8)
        signal = (data_u8.astype(np.float64) - 128) / 128.0

        if apply_trim_silence:
            signal = trim_silence(signal, threshold=0.02, end=True, start=False)

        signal = resample_poly(signal, new_sample_rate, original_sample_rate)
        signal = 0.5 * GAIN * signal

        n_samples = len(signal)
        duration = n_samples / new_sample_rate
        t = np.linspace(0, duration, n_samples, endpoint=False)

        signal_list.append(signal)
        t_list.append(t)
        duration_list.append(duration)

    return signal_list, t_list, duration_list, prompts


def warmup_hapticgen_if_configured() -> bool:
    """Optionally warm up the HapticGen inference server if credentials are configured."""
    if not is_hapticgen_configured():
        logger.info("Skipping HapticGen warmup (HAPTICGEN_API_URL or BEAM_CLOUD_API_KEY not set).")
        return False
    logger.info("Warming up HapticGen inference server...")
    generate_with_hapticgen(prompt="warmup")
    logger.info("HapticGen warmup completed.")
    return True
