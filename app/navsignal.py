import json
import logging
from pathlib import Path
import random
from typing import Optional

import numpy as np
import numpy.typing as npt

from .firebase_users import read_nav_rating
from .globalVariable import CLIP, GAIN, MIN_CLIP, UserPreference
from .hapticgen import generate_with_hapticgen, is_hapticgen_configured
from .langinterface import NavigationApproach, nav_chatgpt

logger = logging.getLogger("HapTALK")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_vibviz_loaded = False
_tag_examples: str = "[]"
_tag_files: list = []
_signal_files: dict = {}


def _load_vibviz_data() -> bool:
    """Lazily load VibViz metadata and 10 kHz waveform JSON files from data/."""
    global _vibviz_loaded, _tag_examples, _tag_files, _signal_files
    if _vibviz_loaded:
        return bool(_tag_files and _signal_files)

    tags_path = DATA_DIR / "VibViz_tags.json"
    processed_path = DATA_DIR / "VibLib-VibViz-processed.json"
    files_path = DATA_DIR / "VibViz_files.json"

    if not (tags_path.exists() and processed_path.exists() and files_path.exists()):
        logger.warning(
            "VibViz dataset JSON files were not found in %s. "
            "See data/README.md and tools/import_vibviz.py to prepare VibViz, "
            "or use HapticGen / parametric Generation mode.",
            DATA_DIR,
        )
        _vibviz_loaded = True
        return False

    with tags_path.open("r", encoding="utf-8") as f:
        _tag_examples = json.dumps(json.load(f))
    with processed_path.open("r", encoding="utf-8") as f:
        _tag_files = json.load(f)
        random.shuffle(_tag_files)
    with files_path.open("r", encoding="utf-8") as f:
        _signal_files = json.load(f)

    _vibviz_loaded = True
    return True


def _build_vibviz_signal(selected_resource: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    entry = _signal_files[selected_resource]
    signal = 0.5 * GAIN * np.array(entry["data"], dtype=np.float64)
    t = np.linspace(0, entry["duration"], int(entry["num_frames"]), endpoint=False)
    duration = float(entry["duration"])
    return signal, t, duration


def navSignal_chathap(
    nav_approach: NavigationApproach,
) -> Optional[tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]], list[float], list[str], list[str], list[float], str]]:
    """Retrieve a vibration pattern strictly from the local VibViz library."""
    if not _load_vibviz_data():
        return None

    tag_lists = list(_tag_files)
    random.shuffle(tag_lists)
    response = nav_chatgpt(nav_approach.natural_language_search_query, json.dumps(tag_lists))
    logger.debug("ChatHAP nav response: %s", response)

    if not response.resources or not response.features:
        logger.error("No resources or features available in navigation response.")
        return None

    resource_lists = [r.resource for r in response.resources]
    reason_lists = [r.reason for r in response.resources]
    feature_lists = [f.feature for f in response.features]
    importance_lists = [f.importance for f in response.features]

    selected_resource = read_nav_rating(
        resource_lists, feature_lists, importance_lists, UserPreference, CLIP, MIN_CLIP
    )
    if not selected_resource or selected_resource not in _signal_files:
        logger.error("Selected resource unavailable: %s", selected_resource)
        return None

    resource_index = resource_lists.index(selected_resource)
    corresponding_reason = reason_lists[resource_index]
    signal, t, duration = _build_vibviz_signal(selected_resource)
    return [signal], [t], [duration], resource_lists, feature_lists, importance_lists, corresponding_reason


def navSignal_hapticgen(
    nav_approach: NavigationApproach,
) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]], list[float], list[str], list[str], list[float], str]:
    """Generate multiple candidate vibration waveforms directly via HapticGen."""
    logger.debug("HapticGen nav query: %s", nav_approach.natural_language_search_query)
    signal_list, t_list, duration_list, prompts = generate_with_hapticgen(
        prompt=nav_approach.natural_language_search_query
    )
    return (
        signal_list,
        t_list,
        duration_list,
        prompts,
        [],
        [],
        "현재 인공지능이 진동을 생성하는 모드를 사용중입니다.",
    )


def navSignal(
    nav_approach: NavigationApproach,
) -> Optional[tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]], list[float], list[str], list[str], list[float], str]]:
    """Auto navigation: search VibViz first, then fall back to HapticGen when confidence < 0.5 or forced."""
    logger.debug("Auto nav query: %s", nav_approach.natural_language_search_query)
    has_vibviz = _load_vibviz_data()

    response = None
    if has_vibviz and not nav_approach.force_genai:
        tag_lists = list(_tag_files)
        random.shuffle(tag_lists)
        response = nav_chatgpt(nav_approach.natural_language_search_query, json.dumps(tag_lists))
        logger.debug("Nav LLM response: %s", response)

    if not response or not response.resources or not response.features or nav_approach.force_genai:
        if not is_hapticgen_configured():
            logger.warning("No VibViz match and HapticGen is not configured.")
            return None
        signal_list, t_list, duration_list, prompts = generate_with_hapticgen(
            prompt=nav_approach.natural_language_search_query
        )
        return (
            signal_list,
            t_list,
            duration_list,
            prompts,
            [],
            [],
            "부합하는 진동이 라이브러리에 존재하지않아서, 새로 생성한 신호입니다.",
        )

    resource_lists = [r.resource for r in response.resources]
    reason_lists = [r.reason for r in response.resources]
    confidence_lists = [r.match_confidence for r in response.resources]
    feature_lists = [f.feature for f in response.features]
    importance_lists = [f.importance for f in response.features]

    best_idx = confidence_lists.index(max(confidence_lists))
    selected_resource = resource_lists[best_idx]

    if not selected_resource or max(confidence_lists) < 0.5 or selected_resource not in _signal_files:
        if not is_hapticgen_configured():
            logger.warning("Low confidence VibViz match and HapticGen is not configured.")
            return None
        signal_list, t_list, duration_list, prompts = generate_with_hapticgen(
            prompt=nav_approach.natural_language_search_query
        )
        return (
            signal_list,
            t_list,
            duration_list,
            prompts,
            feature_lists,
            importance_lists,
            "찾은 진동들중에 높은 일치도를 가진 진동이 없어서, 새로 생성한 신호입니다.",
        )

    corresponding_reason = reason_lists[best_idx]
    signal, t, duration = _build_vibviz_signal(selected_resource)
    return [signal], [t], [duration], resource_lists, feature_lists, importance_lists, corresponding_reason
