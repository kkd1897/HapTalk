import os

SAMPLE_RATE = 10000  # 10 kHz analog output sampling rate
MAX_FREQ_C = 500     # Maximum carrier frequency (Hz)
MIN_FREQ_C = 50      # Minimum carrier frequency (Hz)
MAX_DURATION = 30    # Maximum pattern duration (s)
MAX_RHYTHM = 20      # Maximum pulse count

GAIN = 2.705         # Calibrated actuator gain (4G at 200 Hz)
user_GAIN = 2.705

UserPreference = True
CLIP = 0
MIN_CLIP = 0

# Optional Firebase Realtime Database node names
DB_read = os.getenv("FIREBASE_DB_READ", "test")
DB_write = [
    db_name.strip()
    for db_name in os.getenv("FIREBASE_DB_WRITE", "test").split(",")
    if db_name.strip()
]
