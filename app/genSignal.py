from enum import Enum
import logging
import numpy as np
from pydantic import BaseModel, Field

from .globalVariable import GAIN, MAX_DURATION, MAX_FREQ_C, MAX_RHYTHM, MIN_FREQ_C, SAMPLE_RATE

logger = logging.getLogger("HapTALK")


class AmplitudeEnvelopeType(Enum):
    """Amplitude envelope shapes for overall pattern or individual pulses."""

    CONTINUOUS = "CONTINUOUS"
    INCREASE = "INCREASE"
    DECREASE = "DECREASE"
    INCREASE_DECREASE = "INCREASE_DECREASE"


class GenSignalInput(BaseModel):
    """Parametric specification for synthesizing a vibrotactile waveform."""

    A: float = Field(0.5, title="Amplitude", description="Normalized amplitude of the signal", ge=0, le=1)
    A_W_option: AmplitudeEnvelopeType = Field(
        AmplitudeEnvelopeType.CONTINUOUS,
        title="Whole Amplitude Envelope",
        description="Overall amplitude envelope across the full duration",
    )
    A_E_option: AmplitudeEnvelopeType = Field(
        AmplitudeEnvelopeType.CONTINUOUS,
        title="Each Amplitude Envelope",
        description="Amplitude envelope applied to each pulse when rhythm > 1",
    )
    freq_c: float = Field(
        200,
        title="Carrier Frequency",
        description="Carrier frequency in Hz (50 to 500 Hz, default 200 Hz)",
        ge=MIN_FREQ_C,
        le=MAX_FREQ_C,
    )
    freq_e: float = Field(
        0,
        title="Envelope Frequency",
        description="Amplitude-modulation frequency in Hz (0 to Carrier Frequency)",
        ge=0,
    )
    dur: float = Field(2, title="Duration", description="Duration of the signal in seconds", ge=0, le=MAX_DURATION)
    rhythm: int = Field(1, title="Rhythm", description="Number of pulses in the signal", ge=1, le=MAX_RHYTHM)


def genSignal_direct(gsi: GenSignalInput):
    """Generate a 10 kHz vibrotactile waveform from structured parameters."""
    A = gsi.A
    A_W_option = gsi.A_W_option
    A_E_option = gsi.A_E_option
    freq_c = gsi.freq_c
    freq_e = gsi.freq_e
    dur = gsi.dur
    rhythm = int(gsi.rhythm)

    if dur <= 0:
        logger.warning("Duration must be positive. Cannot create vibration.")
        return np.array([[]]), np.array([]), 0

    entire_length = int(dur * SAMPLE_RATE)
    if entire_length <= 0:
        logger.warning("Signal length is zero. Cannot create vibration.")
        return np.array([[]]), np.array([]), 0

    t = np.linspace(0, dur, entire_length, endpoint=False)

    # Whole-pattern amplitude envelope
    match A_W_option:
        case AmplitudeEnvelopeType.CONTINUOUS:
            A_env = 1
        case AmplitudeEnvelopeType.INCREASE:
            A_env = t / dur
        case AmplitudeEnvelopeType.DECREASE:
            A_env = 1 - (t / dur)
        case AmplitudeEnvelopeType.INCREASE_DECREASE:
            half = entire_length // 2
            A_env = np.concatenate((t[:half] / (dur / 2), 1 - t[:half] / (dur / 2)))
            if len(A_env) != entire_length:
                A_env = np.concatenate((A_env, np.zeros(entire_length - len(A_env))))
        case _:
            A_env = 1

    # Clamp carrier frequency to actuator bandwidth
    if freq_c < MIN_FREQ_C or freq_c > MAX_FREQ_C:
        logger.warning("Carrier frequency out of range; clamping to [%s, %s] Hz.", MIN_FREQ_C, MAX_FREQ_C)
        freq_c = min(MAX_FREQ_C, max(MIN_FREQ_C, freq_c))

    # Pulse rhythm envelope
    R_env = np.array([])
    if rhythm == 1:
        R_env = np.ones(entire_length)
    else:
        pulse_length = max(1, int(entire_length / (rhythm * 2)))
        rest_length = max(1, int(entire_length / (rhythm * 2)))

        match A_E_option:
            case AmplitudeEnvelopeType.CONTINUOUS:
                A_E_env = np.ones(pulse_length)
            case AmplitudeEnvelopeType.INCREASE:
                A_E_env = np.linspace(0, 1, pulse_length, endpoint=False)
            case AmplitudeEnvelopeType.DECREASE:
                A_E_env = np.linspace(1, 0, pulse_length, endpoint=False)
            case AmplitudeEnvelopeType.INCREASE_DECREASE:
                half_p = pulse_length // 2
                inc = np.linspace(0, 1, half_p, endpoint=False)
                dec = np.linspace(1, 0, pulse_length - half_p, endpoint=False)
                A_E_env = np.concatenate((inc, dec))
            case _:
                A_E_env = np.ones(pulse_length)

        rest_list = np.zeros(rest_length)
        for _ in range(rhythm):
            R_env = np.concatenate((R_env, A_E_env, rest_list))

        if len(R_env) < entire_length:
            R_env = np.concatenate((R_env, np.zeros(entire_length - len(R_env))))
        elif len(R_env) > entire_length:
            R_env = R_env[:entire_length]

    if freq_e == 0:
        signal = GAIN * A * A_env * R_env * np.sin(2 * np.pi * freq_c * t)
    else:
        freq_e = min(freq_c, max(0, freq_e))
        signal = GAIN * A * A_env * R_env * np.sin(2 * np.pi * freq_c * t) * np.sin(2 * np.pi * freq_e * t)

    return np.array([signal]), t, dur
