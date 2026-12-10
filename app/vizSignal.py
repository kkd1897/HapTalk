import io
import logging

import matplotlib.pyplot as plt

from .globalVariable import GAIN

logger = logging.getLogger("HapTALK")


def visSignal(data, t):
    """Display a normalized waveform plot interactively using Matplotlib."""
    if len(data) > 0 and len(t) > 0:
        plt.rc("font", size=20)
        plt.figure(figsize=(15, 10))
        plt.plot(t, data[0] / GAIN, linewidth=1)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.ylim(-1.1, 1.1)
        plt.show()
    else:
        logger.warning("Data is empty. Cannot display plot.")


def visSignal_st(data, t):
    """Render a normalized waveform plot to PNG bytes for Streamlit display and Vision description."""
    if len(data) > 0 and len(t) > 0:
        plt.rc("font", size=20)
        fig, ax = plt.subplots(figsize=(15, 10))
        ax.plot(t, data[0] / GAIN, linewidth=1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1.1, 1.1)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        plt.close(fig)
        return buf.getvalue()

    logger.warning("Data is empty. Cannot render plot.")
    return None
