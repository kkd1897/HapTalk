from datetime import datetime
from enum import Enum
import html
import json
import logging
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as st_components
from streamlit.components.v1 import html as st_html

# Optional hardware and voice-input dependencies
try:
    import nidaqmx
    import nidaqmx.constants
    import nidaqmx.stream_writers
except ImportError:
    nidaqmx = None  # type: ignore

try:
    import sounddevice as sd
    import scipy.io.wavfile as wav
    import torch
    import whisper
    from pydub import AudioSegment
    import simpleaudio as sa

    # Workaround for PyTorch classes inspection under Streamlit file watcher
    if hasattr(torch, "classes") and hasattr(torch.classes, "__file__"):
        torch.classes.__path__ = [os.path.join(torch.__path__[0], torch.classes.__file__)]
    VOICE_DEPS_AVAILABLE = True
except Exception:
    sd = None  # type: ignore
    wav = None  # type: ignore
    whisper = None  # type: ignore
    AudioSegment = None  # type: ignore
    sa = None  # type: ignore
    VOICE_DEPS_AVAILABLE = False

# Allow running directly via `streamlit run app/main.py`
if __name__ == "__main__" and __package__ is None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    __package__ = "app"

load_dotenv()

from .appmode import (
    AppMode,
    CH_APP_MODE,
    CH_DISABLE_OPENAI,
    HAPTALK_AUDIO_PREVIEW_SPEEDUP,
    HAPTALK_DAQ_CHANNEL,
    HAPTALK_LANGUAGE,
    HAPTALK_WHISPER_MODEL,
)
from .firebase_users import (
    add_data,
    initialize_firebase_users,
    update_conversation,
    update_noResponse_data,
    update_signal_data,
)
from .genSignal import GenSignalInput, genSignal_direct
from .globalVariable import GAIN, MAX_DURATION, MAX_RHYTHM, SAMPLE_RATE, user_GAIN
from .hapticgen import warmup_hapticgen_if_configured
from .langinterface import (
    GenerationApproach,
    ModifyApproach,
    NavigationApproach,
    chat_chatgpt,
    describe_waveform_image,
)
from .modifysignal import modifySignal
from .navsignal import navSignal, navSignal_chathap, navSignal_hapticgen
from .utilities import (
    assert_exhaustiveness,
    get_time,
    is_mostly_korean,
    number_to_korean,
)
from .vizSignal import visSignal_st

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger("HapTALK")
logger.setLevel(logging.DEBUG if CH_APP_MODE == AppMode.DEBUG else logging.INFO)

st.set_page_config(page_title="HapTALK", page_icon="👋")

REPO_ROOT = Path(__file__).resolve().parent.parent
BEEP_PATH = REPO_ROOT / "assets" / "audio" / "beep.mp3"
uid = uuid.uuid4()

_beep_sound = None
if VOICE_DEPS_AVAILABLE and BEEP_PATH.exists():
    try:
        _beep_sound = AudioSegment.from_file(str(BEEP_PATH), format="mp3")
    except Exception as exc:
        logger.warning("Could not load voice cue %s: %s", BEEP_PATH, exc)


def play_beep():
    """Play an auditory beep cue when voice recording begins."""
    if _beep_sound is None or sa is None:
        return
    play_obj = sa.play_buffer(
        _beep_sound.raw_data,
        num_channels=_beep_sound.channels,
        bytes_per_sample=_beep_sound.sample_width,
        sample_rate=_beep_sound.frame_rate,
    )
    play_obj.wait_done()


@st.cache_resource
def _cached_hapticgen_warmup():
    return warmup_hapticgen_if_configured()


@st.cache_resource
def _load_whisper_model(model_name: str):
    return whisper.load_model(model_name)


def translate_to_korean(text: str) -> str:
    """Translate English assistant/vision messages into concise literal Korean for screen readers."""
    if not text or CH_DISABLE_OPENAI or is_mostly_korean(text):
        return text

    translation_prompt = (
        "Translate the following English sentence into clear and literal Korean for use with a screen reader. "
        "Use a direct and neutral tone. Do not include the original English sentence in the response. "
        "Do not use expressions like '~해 보겠습니다' or '~느낌'. Return the translated Korean sentence only:\n"
        f"{text}\n"
        "If the text you entered is already in Korean, return it as is."
    )
    model = ChatOpenAI(model=os.getenv("HAPTALK_TRANSLATION_MODEL", "gpt-4o-mini"), temperature=0)
    response = model.invoke([HumanMessage(content=translation_prompt)])
    return str(response.content).strip()


def screen_reader_announce(message: str, trans: bool = True):
    """Push a verbal update to the ARIA assertive live region for immediate screen-reader output."""
    if trans:
        message = translate_to_korean(message)
    logger.debug("ARIA announce: %s", message)

    dummy = chr(8203) * random.randint(1, 5)  # Zero-width spaces force repeat announcements
    st_html(
        f"""
        <script>
            const region = window.parent.document.getElementById("live-region-assertive");
            if (region) {{
                region.textContent = '';
                setTimeout(() => {{
                    region.textContent = {json.dumps(message + dummy)};
                }}, 400);
            }}
        </script>
        """,
        height=0,
    )
    time.sleep(1)


def activateDAQ(data, dur: float):
    """Output the 10 kHz vibration waveform to the configured NI-DAQ analog output channel."""
    if len(data) == 0 or dur <= 0:
        logger.warning("Data is empty. Cannot play vibration.")
        screen_reader_announce("진동할 데이터가 없습니다. 다시 진동을 생성해주세요.", False)
        return

    if CH_APP_MODE == AppMode.DEBUG:
        logger.debug("Skipping NI-DAQ playback (CH_APP_MODE=DEBUG).")
        screen_reader_announce("디버그 모드입니다. 오디오 미리듣기로 진동을 확인할 수 있습니다.", False)
        return

    if nidaqmx is None:
        logger.warning("nidaqmx is not installed; unable to output to NI-DAQ channel %s.", HAPTALK_DAQ_CHANNEL)
        screen_reader_announce("NI-DAQ 드라이버가 설치되어 있지 않아 진동을 재생할 수 없습니다.", False)
        return

    with nidaqmx.Task() as task:
        task.ao_channels.add_ao_voltage_chan(HAPTALK_DAQ_CHANNEL)
        task.timing.cfg_samp_clk_timing(
            SAMPLE_RATE,
            sample_mode=nidaqmx.constants.AcquisitionType.FINITE,
            samps_per_chan=int(SAMPLE_RATE * dur),
        )
        writer = nidaqmx.stream_writers.AnalogMultiChannelWriter(
            task.out_stream,
            auto_start=True,  # type: ignore
        )
        writer.write_many_sample(data)
        task.wait_until_done(timeout=1000)

    logger.debug("Vibration played successfully on %s.", HAPTALK_DAQ_CHANNEL)
    screen_reader_announce("진동이 재생되었습니다.", False)


if not CH_DISABLE_OPENAI and not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Please set `OPENAI_API_KEY` in your environment or .env file.")

_cached_hapticgen_warmup()

st.html(
    """
    <style>
        [aria-label="Fullscreen"] {
            display: none !important;
        }
        audio {
            display: none !important;
        }
        .sr-only {
            clip: rect(0, 0, 0, 0);
            border-width: 0;
            height: 1px;
            margin: -1px;
            overflow: hidden;
            padding: 0;
            white-space: nowrap;
            width: 1px;
            position: absolute;
        }
    </style>
    <div id="live-region-assertive" aria-live="assertive" aria-atomic="true" class="sr-only"></div>
    """
)

# Screen-reader-safe numpad keyboard shortcuts
st_components.html(
    """
    <script>
        if (!window.parent.__haptalkKeyListenerAttached) {
            window.parent.__haptalkKeyListenerAttached = true;
            window.parent.document.addEventListener("keydown", (event) => {
                if (event.code === "Numpad0") {
                    event.preventDefault();
                    event.stopPropagation();
                    event.stopImmediatePropagation();
                    const inputBox = window.parent.document.querySelector('textarea');
                    if (inputBox) inputBox.focus();
                } else if (event.code === "NumpadDivide") {
                    event.preventDefault();
                    event.stopPropagation();
                    event.stopImmediatePropagation();
                    const button = [...window.parent.document.querySelectorAll("button")]
                        .filter((el) => el.textContent.includes("재생"))
                        .reverse()[0];
                    if (button) {
                        button.click();
                    } else {
                        const region = window.parent.document.getElementById("live-region-assertive");
                        if (region) {
                            region.textContent = "재생할 진동이 없습니다.";
                            setTimeout(() => { region.textContent = ""; }, 1000);
                        }
                    }
                } else if (event.code === "NumpadMultiply") {
                    event.preventDefault();
                    event.stopPropagation();
                    event.stopImmediatePropagation();
                    const audioEl = window.parent.document.querySelector("audio");
                    if (audioEl) audioEl.play();
                } else if (event.code === "NumpadSubtract") {
                    event.preventDefault();
                    event.stopPropagation();
                    event.stopImmediatePropagation();
                    const hiddenDesc = window.parent.document.getElementById("waveform-description-hidden");
                    const region = window.parent.document.getElementById("live-region-assertive");
                    if (hiddenDesc && region) {
                        const desc = hiddenDesc.textContent;
                        region.textContent = "";
                        setTimeout(() => { region.textContent = desc; }, 600);
                    }
                } else if (event.code === "NumpadDecimal") {
                    const button = [...window.parent.document.querySelectorAll("button")]
                        .filter((el) => el.textContent.includes("인식"))
                        .reverse()[0];
                    if (button && typeof button.click === "function") {
                        button.click();
                    }
                }

                for (const num of [1, 2, 3, 4, 5]) {
                    if (event.code === `Numpad${num}`) {
                        event.preventDefault();
                        event.stopPropagation();
                        event.stopImmediatePropagation();
                        const buttons = [...window.parent.document.querySelectorAll("button")];
                        const button = buttons.filter((el) => el.textContent.includes("번 진동 선택")).slice(-5)[num - 1];
                        if (button) button.click();
                    }
                }
            }, { capture: true, passive: false });
        }
    </script>
    """,
    height=0,
)


class Vote(Enum):
    THUMBS_UP = "👍"
    THUMBS_DOWN = "👎"


sys_rsp_after_update = ""
welcome_msg = "HapTALK에 오신 것을 환영합니다! 대화를 통해 진동을 디자인하는 것을 도와드리겠습니다. 무엇을 도와드릴까요?"
handleMessage = "생성할 진동에 대해서 더 자세한 내용 또는 다양한 방식으로 설명해주세요."
is_welcome = False
idx_vib = 0

conversation_history = []
parameter_history = []
current_signal: list[np.ndarray] = []
current_t: list[np.ndarray] = []
current_resource = []

initialize_firebase_users()
st.title("💬 HapTALK")

st.markdown("### 진폭 증폭 계수 (GAIN) 및 오디오 미리듣기 설정")
new_gain = st.number_input(
    label="GAIN 값 설정 (예: 2.705)",
    min_value=0.1,
    max_value=10.0,
    value=float(GAIN),
    step=0.1,
    format="%.3f",
)
AUDIO_PREVIEW_SPEEDUP = st.number_input(
    label="오디오 재생 속도 설정 (예: 3.0 = 기본 속도)",
    min_value=0.1,
    max_value=10.0,
    value=float(HAPTALK_AUDIO_PREVIEW_SPEEDUP),
    step=0.1,
    format="%.2f",
)
if new_gain != user_GAIN:
    user_GAIN = new_gain

nav_option = st.radio(
    "Navigation 옵션을 선택하세요:",
    ("Auto", "Only ChatHAP", "Only HapticGEN"),
    index=0,
    horizontal=True,
)

if "user_id" not in st.session_state:
    st.session_state["user_id"] = add_data()

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": welcome_msg}]
    is_welcome = True

if "plot_counter" not in st.session_state:
    st.session_state["plot_counter"] = 1
if "key_counter" not in st.session_state:
    st.session_state["key_counter"] = 1
if "key_counter_reset" not in st.session_state:
    st.session_state["key_counter_reset"] = 1
if "vote_clicked" not in st.session_state:
    st.session_state["vote_clicked"] = 0
if "current_gph_dpt" not in st.session_state:
    st.session_state["current_gph_dpt"] = []

# Voice recognition session state
if "voice_recording" not in st.session_state:
    st.session_state.voice_recording = False
if "recorded_data" not in st.session_state:
    st.session_state.recorded_data = None
if "record_done" not in st.session_state:
    st.session_state.record_done = False
if "voice_input_prompt" not in st.session_state:
    st.session_state.voice_input_prompt = ""

if VOICE_DEPS_AVAILABLE:
    if st.button("🎙 음성 인식 시작/정지", key="voice_button"):
        st.session_state.voice_recording = not st.session_state.voice_recording

    if st.session_state.voice_recording:
        st.markdown(
            '<div aria-hidden="true" style="color: #1f77b4; font-size: 16px;">🎙 음성 인식 중입니다...</div>',
            unsafe_allow_html=True,
        )
        play_beep()
        samplerate = 16000
        buffer = []

        def _audio_callback(indata, frames, time_info, status):
            buffer.append(indata.copy())

        with sd.InputStream(callback=_audio_callback, channels=1, samplerate=samplerate, dtype="int16"):
            while st.session_state.voice_recording:
                if buffer:
                    st.session_state["recorded_data"] = np.concatenate(buffer, axis=0)
                    st.session_state["record_done"] = True
                time.sleep(0.05)
    elif st.session_state.get("record_done", False):
        with st.spinner("녹음 종료. 텍스트 변환 중..."):
            screen_reader_announce("녹음 종료. 텍스트 변환 중...", False)
            audio_data = st.session_state["recorded_data"]
            st.session_state.recorded_data = np.array([])

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav_path = tmp_wav.name
            try:
                wav.write(tmp_wav_path, 16000, audio_data)
                stt_model = _load_whisper_model(HAPTALK_WHISPER_MODEL)
                result = stt_model.transcribe(tmp_wav_path, language=HAPTALK_LANGUAGE)
                script = str(result.get("text", "")).strip()
            finally:
                if os.path.exists(tmp_wav_path):
                    os.remove(tmp_wav_path)

            st.session_state["voice_input_prompt"] = script

        screen_reader_announce("음성 인식 완료.", False)
        if script:
            screen_reader_announce(script, False)
        st.session_state["record_done"] = False
        st_components.html(
            f"""
            <script>
                const inputBox = window.parent.document.querySelector('textarea');
                // {uid}
                if (inputBox) {{
                    const originalAriaHidden = inputBox.getAttribute("aria-hidden");
                    inputBox.setAttribute("aria-hidden", "true");
                    inputBox.focus();
                    inputBox.setAttribute("aria-hidden", originalAriaHidden || "false");
                }}
            </script>
            """,
            height=0,
        )

# Render chat history and generated waveforms
for i, msg in enumerate(st.session_state["messages"]):
    if i == 0:
        st.session_state["plot_counter"] = 1
        st.session_state.key_counter = st.session_state.key_counter_reset

    if msg["role"] not in ["image", "parameter", "feature", "modify", "signal_set"]:
        st.chat_message(msg["role"]).write(msg["content"])
        conversation_history.append({"role": msg["role"], "content": msg["content"]})

    if msg["role"] == "image":
        caption = f"Signal Plot {st.session_state.plot_counter}"
        st.image(msg["content"], caption=caption, use_container_width=True)
        st.session_state.plot_counter += 1

    if msg["role"] == "signal_set":
        curr_idx = msg["current_idx"]
        caption = f"Signal Plot {st.session_state.plot_counter} (Candidate {curr_idx + 1}/{len(msg['plots'])})"
        st.image(msg["plots"][curr_idx], caption=caption, use_container_width=True)
        st.session_state.plot_counter += 1

    if msg["role"] in ["parameter", "feature", "modify", "signal_set"]:
        duration = 0.0
        if msg["role"] == "parameter":
            generation_parameters: GenSignalInput = msg["content"]
            parameter_history.append(
                {"role": "parameter", "content": generation_parameters, "time": str(datetime.now())}
            )
            signal, t, duration = genSignal_direct(generation_parameters)
            t = np.array([t])
            params_list = [
                generation_parameters.A,
                generation_parameters.A_W_option,
                generation_parameters.A_E_option,
                generation_parameters.freq_c,
                generation_parameters.freq_e,
                generation_parameters.dur,
                generation_parameters.rhythm,
            ]
            current_resource.append("-".join(str(x).replace(".", "_") for x in params_list))

        elif msg["role"] == "feature":
            signal = np.array([np.array(msg["signal"])])
            t = np.array([np.array(msg["t"])])
            duration = float(msg["duration"])
            current_resource.append(msg["resource"])

        elif msg["role"] == "modify":
            signal = np.array([np.array(msg["signal"])])
            t = np.array([np.array(msg["t"])])
            duration = float(msg["duration"])

        elif msg["role"] == "signal_set":
            curr_idx = msg["current_idx"]
            signal = np.array([np.array(msg["signals"][curr_idx])])
            t = np.array([np.array(msg["t_list"][curr_idx])])
            duration = float(msg["durations"][curr_idx])

        current_signal.append(signal)
        current_t.append(t)

        bc1, bc2 = st.columns([0.3, 0.7])
        with bc1:
            key_button = f"Button{st.session_state.key_counter}"
            idx_vib += 1
            s_idx_vib = number_to_korean(idx_vib)
            if st.button(f"{s_idx_vib}번 진동 재생", key=f"{key_button}_play", use_container_width=True):
                with st.spinner("진동 재생중..."):
                    scaled_signal = (user_GAIN / GAIN) * signal if user_GAIN != GAIN else signal
                    activateDAQ(scaled_signal, duration)

        if msg["role"] == "signal_set":
            with bc2:
                num_signals = len(msg["signals"])
                cols = st.columns(num_signals)
                for idx in range(num_signals):
                    with cols[idx]:
                        cand_label = number_to_korean(idx + 1)
                        if st.button(
                            f"{cand_label}번 진동 선택",
                            key=f"Button{st.session_state.key_counter}_select_{idx}",
                            use_container_width=True,
                        ):
                            msg["current_idx"] = idx
                            st.rerun()

        st.session_state.key_counter += 1

# Hidden sped-up auditory preview for the latest vibration
last_msg = st.session_state["messages"][-1]
if last_msg["role"] in ["parameter", "feature", "modify", "signal_set"] and current_signal:
    st.audio(current_signal[-1], sample_rate=int(AUDIO_PREVIEW_SPEEDUP * SAMPLE_RATE), autoplay=False)

# Hidden objective waveform description triggered by NumpadSubtract
if st.session_state["current_gph_dpt"]:
    latest_description = html.escape(st.session_state["current_gph_dpt"][-1])
    st.markdown(
        f'<div id="waveform-description-hidden" style="display:none;">{latest_description}</div>',
        unsafe_allow_html=True,
    )

# Inject voice-transcribed text into Streamlit chat textarea
if st.session_state.get("voice_input_prompt", ""):
    current_input_from_stt = st.session_state["voice_input_prompt"]
    st.session_state["voice_input_prompt"] = ""
    st_components.html(
        f"""
        <script>
            var chatInput = parent.document.querySelector('textarea');
            if (chatInput) {{
                var setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
                setter.call(chatInput, {json.dumps(current_input_from_stt)});
                chatInput.dispatchEvent(new Event("input", {{ bubbles: true }}));
                // {uid}
            }}
        </script>
        """,
        height=0,
    )

# Handle user prompt submission
if prompt := st.chat_input("💬 메세지를 입력하세요"):
    current_time = get_time()
    user_id = st.session_state.get("user_id")
    st.session_state["vote_clicked"] = 0

    st.session_state.messages.append({"role": "user", "content": prompt})
    conversation_history.append({"role": "user", "content": prompt, "time": str(datetime.now())})

    conversation_history_langchain: list[BaseMessage] = []
    for message in conversation_history:
        if message["role"] == "user":
            conversation_history_langchain.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            conversation_history_langchain.append(AIMessage(content=message["content"]))
        else:
            conversation_history_langchain.append(SystemMessage(content=message["content"]))

    with st.spinner("생각중..."):
        screen_reader_announce("햅톡이 생각중입니다...", False)
        msg = chat_chatgpt(conversation_history_langchain)
        msg_content = translate_to_korean(msg.response_msg) if msg.response_msg else None

        if msg_content is not None:
            st.session_state.messages.append({"role": "assistant", "content": msg_content})
            conversation_history.append({"role": "assistant", "content": msg_content, "time": str(datetime.now())})
            conversation_history_langchain.append(AIMessage(content=msg_content))
            sys_rsp_after_update += msg_content

        if user_id:
            update_conversation(
                user_id,
                {"role": "user", "content": prompt, "vibration": f"vibration_{st.session_state.key_counter}", "time": str(datetime.now())},
            )
            if msg_content is not None:
                update_conversation(
                    user_id,
                    {"role": "assistant", "content": msg_content, "vibration": f"vibration_{st.session_state.key_counter}", "time": str(datetime.now())},
                )

        if isinstance(msg.approach, GenerationApproach):
            gen_params = msg.approach.generation_parameters
            gen_change = msg.approach.generation_change
            change_list_string: list[str] = []

            if gen_change is not None:
                change_list_string = [
                    gen_change.target_feature.value,
                    gen_change.selected_parameter.value,
                    gen_change.changed_parameter_direction.value,
                ]
                if gen_change.target_feature.value == "Pleasant or Positive":
                    if gen_change.selected_parameter.value == "Amplitude":
                        if gen_change.changed_parameter_direction.value == "POSITIVE":
                            gen_params.A = min(gen_params.A * 1.5, 1.0)
                        elif gen_change.changed_parameter_direction.value == "NEGATIVE":
                            gen_params.A = max(gen_params.A * 0.5, 0.0)
                    elif gen_change.selected_parameter.value == "Rhythm":
                        if gen_change.changed_parameter_direction.value == "POSITIVE":
                            gen_params.rhythm = max(int(gen_params.rhythm * 0.5), 1)
                        elif gen_change.changed_parameter_direction.value == "NEGATIVE":
                            gen_params.rhythm = min(int(gen_params.rhythm * 2), MAX_RHYTHM)
                elif gen_change.target_feature.value in ("Exciting or Urgent", "Roughness"):
                    if gen_change.selected_parameter.value == "Amplitude":
                        if gen_change.changed_parameter_direction.value == "POSITIVE":
                            gen_params.A = min(gen_params.A * 1.5, 1.0)
                        elif gen_change.changed_parameter_direction.value == "NEGATIVE":
                            gen_params.A = max(gen_params.A * 0.5, 0.0)
                    elif gen_change.selected_parameter.value == "Duration":
                        if gen_change.changed_parameter_direction.value == "POSITIVE":
                            gen_params.dur = min(gen_params.dur * 1.5, MAX_DURATION)
                        elif gen_change.changed_parameter_direction.value == "NEGATIVE":
                            gen_params.dur = max(gen_params.dur * 0.5, 0.1)

            signal, t, duration = genSignal_direct(gen_params)
            parameter_history.append({"role": "parameter", "content": gen_params, "time": str(datetime.now())})

            params_list = [
                gen_params.A,
                gen_params.A_W_option,
                gen_params.A_E_option,
                gen_params.freq_c,
                gen_params.freq_e,
                gen_params.dur,
                gen_params.rhythm,
            ]
            content = {
                "approach": "parameter",
                "change": str(change_list_string),
                "resource": "-".join(str(x).replace(".", "_") for x in params_list),
                "time": current_time,
            }
            update_signal_data(user_id, content, signal, t, st.session_state.key_counter)

            plot = visSignal_st(signal, t)
            if plot:
                description = translate_to_korean(describe_waveform_image(plot))
                st.session_state["current_gph_dpt"].append(description)
                caption = f"Plot{st.session_state.plot_counter}"
                st.session_state.messages.append({"role": "image", "content": plot, "caption": caption})
                st.session_state.messages.append({"role": "parameter", "content": gen_params})

        elif isinstance(msg.approach, NavigationApproach):
            signal_list: list[np.ndarray] = []
            t_list: list[np.ndarray] = []
            duration_list: list[float] = []
            resource_lists: list[str] = []
            feature_lists: list[str] = []
            importance_lists: list[float] = []
            nav_reason = ""

            with st.spinner("진동 라이브러리에서 검색중..."):
                try:
                    if nav_option == "Auto":
                        result = navSignal(msg.approach)
                    elif nav_option == "Only ChatHAP":
                        result = navSignal_chathap(msg.approach)
                    else:
                        result = navSignal_hapticgen(msg.approach)

                    if result is None:
                        st.session_state.messages.append({"role": "assistant", "content": handleMessage})
                        sys_rsp_after_update += "\n" + handleMessage
                        if user_id:
                            update_conversation(
                                user_id,
                                {"role": "assistant", "content": handleMessage, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                            )
                            update_noResponse_data(
                                user_id,
                                {"role": "user", "approach": "navigation", "content": prompt, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                                st.session_state.key_counter,
                            )
                    else:
                        signal_list, t_list, duration_list, resource_lists, feature_lists, importance_lists, nav_reason = result
                        nav_reason = translate_to_korean(nav_reason)
                        sys_rsp_after_update += "\n" + nav_reason
                except Exception:
                    logger.exception("Error while processing navigation approach")
                    st.session_state.messages.append({"role": "assistant", "content": handleMessage})
                    sys_rsp_after_update += "\n" + handleMessage

            if CH_APP_MODE == AppMode.DEBUG and resource_lists:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "[DEBUG] NAVIGATED RESOURCES: "
                        + json.dumps([{"resource": r, "feature": feature_lists} for r in resource_lists]),
                    }
                )

            plots = []
            multi_signal_mode = len(signal_list) > 1
            for idx in range(len(signal_list)):
                feature_importance_pairs = [
                    {"feature": feat, "importance": imp} for feat, imp in zip(feature_lists, importance_lists)
                ]
                content = {
                    "approach": "navigation",
                    "feature": feature_lists,
                    "feature_importance": feature_importance_pairs,
                    "resource": resource_lists[idx] if idx < len(resource_lists) else f"generated_{idx}",
                    "duration": duration_list[idx],
                    "time": current_time,
                }
                update_signal_data(user_id, content, signal_list[idx], t_list[idx], st.session_state.key_counter)

                plot = visSignal_st(np.array([signal_list[idx]]), t_list[idx])
                if plot:
                    description = translate_to_korean(describe_waveform_image(plot))
                    st.session_state["current_gph_dpt"].append(description)
                    if multi_signal_mode:
                        plots.append(plot)
                    else:
                        caption = f"Plot{st.session_state.plot_counter}"
                        st.session_state.messages.append({"role": "assistant", "content": nav_reason})
                        st.session_state.messages.append({"role": "image", "content": plot, "resource": caption})
                        st.session_state.messages.append(
                            {
                                "role": "feature",
                                "featureList": feature_lists,
                                "resource": resource_lists[idx],
                                "signal": signal_list[idx],
                                "t": t_list[idx],
                                "duration": duration_list[idx],
                            }
                        )
                        if user_id:
                            update_conversation(
                                user_id,
                                {"role": "assistant", "content": nav_reason, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                            )

            if multi_signal_mode and plots:
                st.session_state.messages.append({"role": "assistant", "content": nav_reason})
                st.session_state.messages.append(
                    {
                        "role": "signal_set",
                        "plots": plots,
                        "current_idx": 0,
                        "signals": [s.tolist() for s in signal_list],
                        "t_list": [arr.tolist() for arr in t_list],
                        "durations": duration_list,
                        "resources": resource_lists,
                        "features": feature_lists,
                    }
                )
                if user_id:
                    update_conversation(
                        user_id,
                        {"role": "assistant", "content": nav_reason, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                    )

        elif isinstance(msg.approach, ModifyApproach):
            if current_signal:
                signal, t, duration = modifySignal(msg.approach, current_signal[-1][0], current_t[-1][0])
                content = {**msg.approach.model_dump(), "approach": "modify", "time": current_time}
                update_signal_data(user_id, content, signal, t, st.session_state.key_counter)

                plot = visSignal_st(np.array([signal]), t)
                if plot:
                    description = translate_to_korean(describe_waveform_image(plot))
                    st.session_state["current_gph_dpt"].append(description)
                    caption = f"Plot{st.session_state.plot_counter}"
                    st.session_state.messages.append({"role": "image", "content": plot, "caption": caption})
                    st.session_state.messages.append(
                        {"role": "modify", "signal": signal, "t": t, "duration": duration, "approach": msg.approach}
                    )
            else:
                logger.warning("No previous signal found to modify.")

        elif msg.approach is None:
            st.session_state.messages.append({"role": "assistant", "content": handleMessage})
            sys_rsp_after_update += "\n" + handleMessage
            if user_id:
                update_conversation(
                    user_id,
                    {"role": "assistant", "content": handleMessage, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                )
                update_noResponse_data(
                    user_id,
                    {"role": "user", "approach": "NONE", "content": prompt, "vibration": f"vibration_{st.session_state.key_counter}", "time": current_time},
                    st.session_state.key_counter,
                )
        else:
            assert_exhaustiveness(msg.approach)

    if sys_rsp_after_update:
        needs_translation = not is_mostly_korean(sys_rsp_after_update)
        screen_reader_announce(sys_rsp_after_update, needs_translation)

    st.rerun()
elif is_welcome:
    screen_reader_announce(welcome_msg, False)
