import ast
import base64
import json
import logging
import os
import random
import re
from typing import Optional
import uuid
import zlib

import numpy as np
import numpy.typing as npt

from .appmode import CH_DISABLE_FIREBASE
from .globalVariable import DB_read, DB_write
from .utilities import get_time

try:
    import firebase_admin
    from firebase_admin import credentials, db
except ImportError:
    firebase_admin = None  # type: ignore
    credentials = None  # type: ignore
    db = None  # type: ignore

logger = logging.getLogger("HapTALK")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def initialize_firebase_users():
    """Initialize Firebase Realtime Database logging when CH_DISABLE_FIREBASE is false."""
    if CH_DISABLE_FIREBASE:
        return
    if firebase_admin is None:
        raise ImportError(
            "firebase-admin is not installed. Install it or set CH_DISABLE_FIREBASE=true in .env."
        )
    if firebase_admin._apps:
        return

    cred_path = os.getenv("FIREBASE_CREDENTIALS_PATH")
    database_url = os.getenv("FIREBASE_DATABASE_URL")
    if not cred_path or not os.path.exists(cred_path):
        raise FileNotFoundError(
            "Firebase credentials file not found. Set FIREBASE_CREDENTIALS_PATH in .env "
            "or set CH_DISABLE_FIREBASE=true to run without Firebase logging."
        )
    if not database_url:
        raise ValueError(
            "FIREBASE_DATABASE_URL is not set. Set it in .env or disable Firebase via CH_DISABLE_FIREBASE=true."
        )

    cred = credentials.Certificate(cred_path)
    firebase_admin.initialize_app(cred, {"databaseURL": database_url})


def generate_unique_user_id() -> str:
    return str(uuid.uuid4())


def compress_data(data) -> str:
    data_str = json.dumps(data)
    compressed_data = zlib.compress(data_str.encode("utf-8"))
    return base64.b64encode(compressed_data).decode("utf-8")


def decompress_data(data: str):
    compressed_data = base64.b64decode(data.encode("utf-8"))
    data_str = zlib.decompress(compressed_data).decode("utf-8")
    return json.loads(data_str)


def add_data() -> Optional[str]:
    if CH_DISABLE_FIREBASE:
        return None
    user_id = generate_unique_user_id()
    start_time = get_time()
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}")
        ref.set({"01_start_time": start_time})
    return user_id


def update_data(user_id, vib_num, content):
    if CH_DISABLE_FIREBASE or not user_id:
        return
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}/vibration/{vib_num}")
        ref.update(content)


def update_compressed_data(user_id, vib_num, key, content):
    if CH_DISABLE_FIREBASE or not user_id:
        return
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}/vibration/{vib_num}/{key}")
        ref.set(compress_data(content))


def update_rating(user_id, vib_num, content):
    if CH_DISABLE_FIREBASE or not user_id:
        return
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}/vibration/{vib_num}")
        ref.update(content)


def update_conversation(user_id, new_content):
    if CH_DISABLE_FIREBASE or not user_id:
        return
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}/conversation")
        current_data = ref.get()
        if current_data:
            if isinstance(current_data, list):
                current_data.append(new_content)
            else:
                current_data = [current_data, new_content]
        else:
            current_data = [new_content]
        ref.set(current_data)


def read_nav_rating(
    resourceLists: list[str],
    featureLists: list[str],
    importanceLists_i: Optional[list[float]] = None,
    preference: bool = True,
    num_clip: int = 5,
    min_clip: float = 0.01,
):
    """Select a candidate resource using historical Firebase preference ratings (or random fallback)."""
    if not resourceLists:
        return None
    if CH_DISABLE_FIREBASE:
        return random.choice(resourceLists)

    ref = db.reference(f"vote-feature_{DB_read}")
    current_data = ref.get()

    if current_data is None:
        current_data = {}
        for feature in featureLists:
            valid_feature = replace_invalid_chars(feature)
            current_data[valid_feature] = {}
            for resource in resourceLists:
                valid_resource = replace_invalid_chars(resource)
                current_data[valid_feature][valid_resource] = {"THUMBS_UP": 0, "THUMBS_DOWN": 0}
        ref.set(current_data)

    importance_map = (
        {feature: 1.0 for feature in featureLists}
        if importanceLists_i is None
        else dict(zip(featureLists, importanceLists_i))
    )

    resource_data: dict = {}
    for feature in featureLists:
        resource_data[feature] = {
            resource: {"THUMBS_UP": 0, "THUMBS_DOWN": 0, "P_org": 0.0, "P_clip": 0.0, "P_soft": 0.0}
            for resource in resourceLists
        }

    for feature in featureLists:
        valid_feature = replace_invalid_chars(feature)
        if valid_feature not in current_data:
            continue
        for resource in resourceLists:
            valid_resource = replace_invalid_chars(resource)
            if valid_resource not in current_data[valid_feature]:  # type: ignore
                continue
            up = current_data[valid_feature][valid_resource]["THUMBS_UP"]  # type: ignore
            down = current_data[valid_feature][valid_resource]["THUMBS_DOWN"]  # type: ignore
            total_votes = up + down
            p_org = up / total_votes if total_votes > 0 else 0.0
            p_clip = 1.0 if total_votes < num_clip else p_org
            if down == 0 and total_votes > 0:
                p_clip = min_clip
            resource_data[feature][resource].update(
                {"THUMBS_UP": up, "THUMBS_DOWN": down, "P_org": p_org, "P_clip": p_clip}
            )

        total_softs = sum(np.exp(resource_data[feature][r]["P_clip"]) for r in resourceLists)
        for resource in resourceLists:
            resource_data[feature][resource]["P_soft"] = (
                float(np.exp(resource_data[feature][resource]["P_clip"]) / total_softs)
                if total_softs > 0
                else 0.0
            )

    resource_scores = {resource: 0.0 for resource in resourceLists}
    for feature in featureLists:
        for resource in resourceLists:
            resource_scores[resource] += importance_map.get(feature, 1.0) * resource_data[feature][resource]["P_soft"]

    total_score = sum(resource_scores.values())
    probabilities = (
        [resource_scores[r] / total_score for r in resourceLists]
        if total_score > 0
        else [1.0 / len(resourceLists) for _ in resourceLists]
    )

    if preference:
        return random.choices(resourceLists, probabilities)[0]
    return random.choice(resourceLists)


def update_signal_data(
    user_id,
    content: dict,
    signal: npt.NDArray[np.float64],
    t: npt.NDArray[np.float64],
    key_counter: int,
):
    if CH_DISABLE_FIREBASE or not user_id:
        return
    update_data(user_id, f"vibration_{key_counter}", content)
    update_compressed_data(user_id, f"vibration_{key_counter}", "signal", {"signal": signal.tolist()})
    update_compressed_data(user_id, f"vibration_{key_counter}", "t", {"t": t.tolist()})


def update_noResponse_data(user_id: Optional[str], content: dict, key_counter: int):
    if CH_DISABLE_FIREBASE or not user_id or not content:
        return
    for db_name in DB_write:
        ref = db.reference(f"{db_name}/{user_id}/noResponse/vibration_{key_counter}")
        ref.update(content)


def sanitize_key(key: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", key)


def replace_invalid_chars(name: str) -> str:
    return (
        name.replace(".", "_")
        .replace("$", "_")
        .replace("#", "_")
        .replace("[", "_")
        .replace("]", "_")
        .replace("/", "_")
    )
