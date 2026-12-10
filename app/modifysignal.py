import logging
import math
import numpy as np
import numpy.typing as npt
from scipy.signal import resample

from .genSignal import AmplitudeEnvelopeType
from .globalVariable import GAIN
from .langinterface import ModifyApproach

logger = logging.getLogger("HapTALK")


def modifySignal(
    msg_modify: ModifyApproach,
    signal: npt.NDArray[np.float64],
    t: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Iteratively modify an active vibrotactile waveform via amplitude, tempo, loop/trim, reverse, or envelope."""
    logger.debug("msg_modify: %s", msg_modify)

    new_signal = np.array(signal, dtype=np.float64)
    new_t = np.array(t, dtype=np.float64)

    if len(new_signal) == 0 or len(new_t) == 0:
        return new_signal, new_t, 0.0

    if msg_modify.change_amplitude_factor:
        new_signal = new_signal * msg_modify.change_amplitude_factor

    if msg_modify.time_stretch_factor:
        new_length = max(1, int(len(new_signal) * msg_modify.time_stretch_factor))
        new_duration = float(new_t[-1]) * msg_modify.time_stretch_factor
        new_signal = resample(new_signal, new_length)  # type: ignore
        new_t = np.linspace(0, new_duration, new_length, endpoint=False)

    if msg_modify.truncate_or_extend_signal_factor:
        factor = msg_modify.truncate_or_extend_signal_factor
        if factor > 1.0:
            new_length = max(1, int(len(new_t) * factor))
            new_signal = np.tile(new_signal, int(math.ceil(factor)))[:new_length]
            new_duration = float(new_t[-1]) * factor
            new_t = np.linspace(0, new_duration, new_length, endpoint=False)
        else:
            new_length = max(1, int(len(new_t) * factor))
            new_signal = new_signal[:new_length]
            new_t = new_t[:new_length]

    if msg_modify.reverse_signal:
        new_signal = np.flip(new_signal)

    if msg_modify.A_W_option:
        match msg_modify.A_W_option:
            case AmplitudeEnvelopeType.CONTINUOUS:
                A_env = 1.0
            case AmplitudeEnvelopeType.INCREASE:
                A_env = np.linspace(0, 1, len(new_signal))
            case AmplitudeEnvelopeType.DECREASE:
                A_env = np.linspace(1, 0, len(new_signal))
            case AmplitudeEnvelopeType.INCREASE_DECREASE:
                half_length = len(new_signal) // 2
                A_env = np.concatenate((
                    np.linspace(0, 1, half_length),
                    np.linspace(1, 0, len(new_signal) - half_length),
                ))
            case _:
                A_env = 1.0
                logger.warning("Unhandled AmplitudeEnvelopeType: %s", msg_modify.A_W_option)

        new_signal = new_signal * A_env

    # Protect actuator by clamping absolute peak voltage to calibrated GAIN
    peak = float(np.max(np.abs(new_signal)))
    if peak > GAIN and peak > 0:
        new_signal = new_signal * (GAIN / peak)

    return new_signal, new_t, float(new_t[-1])
