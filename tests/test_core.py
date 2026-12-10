import os
from pathlib import Path
import unittest

from app.appmode import AppMode, parse_app_mode
from app.globalVariable import GAIN, MAX_DURATION, MAX_FREQ_C, MIN_FREQ_C, SAMPLE_RATE
from app.utilities import (
    convert_under_10000,
    is_mostly_korean,
    korean_ratio,
    number_to_korean,
    strtobool,
)

try:
    import numpy as np
    from app.genSignal import AmplitudeEnvelopeType, GenSignalInput, genSignal_direct
    from app.hapticgen import trim_silence

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class TestUtilities(unittest.TestCase):
    def test_strtobool(self):
        for truthy in ("true", "True", "YES", "1", "on", "y"):
            self.assertTrue(strtobool(truthy))
        for falsy in ("false", "False", "NO", "0", "off", "n"):
            self.assertFalse(strtobool(falsy))
        with self.assertRaises(ValueError):
            strtobool("maybe")

    def test_number_to_korean(self):
        self.assertEqual(number_to_korean(0), "영")
        self.assertEqual(number_to_korean(1), "일")
        self.assertEqual(number_to_korean(10), "십")
        self.assertEqual(number_to_korean(15), "십오")
        self.assertEqual(number_to_korean(105), "백오")
        self.assertEqual(number_to_korean(10000), "만")
        self.assertEqual(number_to_korean(23456), "이만삼천사백오십육")
        self.assertEqual(convert_under_10000(42), "사십이")
        with self.assertRaises(ValueError):
            number_to_korean(-1)
        with self.assertRaises(ValueError):
            number_to_korean(100000)

    def test_korean_detection(self):
        self.assertAlmostEqual(korean_ratio("진동이 재생되었습니다."), 1.0)
        self.assertTrue(is_mostly_korean("진동이 재생되었습니다."))
        self.assertFalse(is_mostly_korean("Vibration played successfully."))
        self.assertEqual(korean_ratio("!!!"), 0.0)


class TestAppConfig(unittest.TestCase):
    def test_parse_app_mode(self):
        self.assertEqual(parse_app_mode("DEBUG"), AppMode.DEBUG)
        self.assertEqual(parse_app_mode("test"), AppMode.TEST)
        with self.assertRaises(ValueError):
            parse_app_mode("INVALID")

    def test_global_constants(self):
        self.assertEqual(SAMPLE_RATE, 10000)
        self.assertLess(MIN_FREQ_C, MAX_FREQ_C)
        self.assertGreater(GAIN, 0)
        self.assertGreater(MAX_DURATION, 0)

    def test_no_hardcoded_secrets_or_personal_endpoints(self):
        repo_root = Path(__file__).resolve().parent.parent
        forbidden_tokens = [
            "sk-proj-",
            "chathap-20643",
            "audiogen-inf-ms-6d030ff",
            "Z:\\Shared Materials",
        ]
        for py_file in (repo_root / "app").glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden_tokens:
                self.assertNotIn(token, content, f"Forbidden token {token!r} found in {py_file.name}")


@unittest.skipUnless(HAS_NUMPY, "numpy/pydantic/scipy not installed in this environment")
class TestSignalDSP(unittest.TestCase):
    def test_gen_signal_direct_dimensions_and_bounds(self):
        spec = GenSignalInput(
            A=0.8,
            A_W_option=AmplitudeEnvelopeType.INCREASE_DECREASE,
            A_E_option=AmplitudeEnvelopeType.INCREASE,
            freq_c=200,
            freq_e=0,
            dur=1.5,
            rhythm=3,
        )
        data, t, dur = genSignal_direct(spec)
        self.assertEqual(dur, 1.5)
        self.assertEqual(data.shape, (1, int(1.5 * SAMPLE_RATE)))
        self.assertEqual(len(t), int(1.5 * SAMPLE_RATE))
        self.assertLessEqual(float(np.max(np.abs(data))), GAIN * 0.8 + 1e-6)

    def test_trim_silence(self):
        active = np.ones(400)
        silence = np.zeros(1000)
        sig = np.concatenate([active, silence])
        trimmed = trim_silence(sig, threshold=0.05, end=True, start=False, padding_samples=50)
        self.assertEqual(len(trimmed), 450)


if __name__ == "__main__":
    unittest.main()
