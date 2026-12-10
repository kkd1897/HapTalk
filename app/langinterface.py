import base64
from dataclasses import dataclass
from enum import Enum
import json
import logging
import os
import time
from typing import Literal, Optional, Sequence, Union

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSerializable
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from .appmode import CH_DISABLE_OPENAI
from .genSignal import AmplitudeEnvelopeType, GenSignalInput

logger = logging.getLogger("HapTALK")
load_dotenv()

OPENAI_CHAT_MODEL = os.getenv("HAPTALK_OPENAI_MODEL", "gpt-4o-2024-08-06")
OPENAI_VISION_MODEL = os.getenv("HAPTALK_VISION_MODEL", "gpt-4o")

_openai_client: Optional[OpenAI] = None
_default_chains: Optional["LLMChains"] = None


def _get_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Please set the `OPENAI_API_KEY` environment variable or create a .env file with your API key."
        )
    return api_key


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=_get_openai_api_key())
    return _openai_client


def convert_image_bytes_to_base64_data_url(image_bytes: bytes) -> str:
    """Convert raw PNG image bytes to a base64 data URL for OpenAI Vision input."""
    base64_str = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/png;base64,{base64_str}"


def describe_waveform_image(image_bytes: bytes) -> str:
    """Use GPT-4o Vision to generate an objective 1-sentence visual waveform description for blind users."""
    if CH_DISABLE_OPENAI:
        return "Waveform visual description is disabled (CH_DISABLE_OPENAI=true)."

    image_data_url = convert_image_bytes_to_base64_data_url(image_bytes)
    client = _get_openai_client()
    response = client.chat.completions.create(
        model=OPENAI_VISION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that analyzes **waveform plots of vibration signals** and provides a structured explanation "
                    "**only based on visual features** of the waveform.\n\n"
                    "Your explanation must avoid subjective impressions (e.g., 'how it feels', metaphors, or emotions) and instead describe "
                    "the waveform's structure and characteristics **as seen in the plot**.\n\n"
                    "Include information such as:\n"
                    "- Duration of active signal vs. silent parts.\n"
                    "- Amplitude behavior: changes over time, stability, symmetry.\n"
                    "- Number and spacing of pulses (if any).\n"
                    "- Presence of repetition or fading.\n"
                    "- Temporal directionality (e.g., stronger at the start or end).\n"
                    "- Asymmetry or reversibility potential.\n"
                    "- Any visually identifiable traits useful for further processing.\n\n"
                    "Do not speculate on how the signal might feel or make suggestions about what the user should do. "
                    "Focus only on what can be objectively observed from the waveform. "
                    "Keep the explanation concise (1 sentence only). "
                    "Return your response as a JSON object with `type = 'WaveformVisualDescription'` and a concise `description`."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please analyze this waveform image and describe its visual characteristics objectively.",
                    },
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
        temperature=0.3,
        max_tokens=400,
    )

    raw_text = (response.choices[0].message.content or "").strip()
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:].strip()
    elif raw_text.startswith("```"):
        raw_text = raw_text[3:].strip()
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3].strip()

    try:
        parsed = json.loads(raw_text)
        return str(parsed.get("description", raw_text))
    except json.JSONDecodeError:
        logger.warning("Waveform description response was not valid JSON; returning plain text.")
        return raw_text


@dataclass
class LLMChains:
    base_chain: RunnableSerializable
    nav_chain: RunnableSerializable


class GenChangeDirection(Enum):
    """Directions for changing generation parameters."""

    NONE = "NONE"
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"


class SignalFeature(Enum):
    """Perceptual or parametric features of a vibration signal."""

    ROUGHNESS = "Roughness"
    VALENCE = "Pleasant or Positive"
    AROUSAL = "Exciting or Urgent"
    A = "Amplitude"
    A_W_option = "Whole Amplitude Envelope"
    A_E_option = "Each Amplitude Envelope"
    freq_c = "Carrier Frequency"
    freq_e = "Envelope Frequency"
    dur = "Duration"
    rhythm = "Rhythm"


class SignalParameter(Enum):
    """Controllable waveform synthesis parameters."""

    A = "Amplitude"
    A_W_option = "Whole Amplitude Envelope"
    A_E_option = "Each Amplitude Envelope"
    freq_c = "Carrier Frequency"
    freq_e = "Envelope Frequency"
    dur = "Duration"
    rhythm = "Rhythm"


class GenChangeSummary(BaseModel):
    """Summary of how generation parameters were adjusted."""

    target_feature: SignalFeature = Field(description="Feature to change in the signal.")
    selected_parameter: SignalParameter = Field(description="Selected parameter to change.")
    changed_parameter_direction: GenChangeDirection = Field(
        description="Direction of the change in the selected parameter."
    )


class GenerationApproach(BaseModel):
    """Parametric waveform generation approach."""

    approach_type: Literal["GenerationApproach"]
    generation_parameters: GenSignalInput = Field(
        description="Generation parameters for the signal when using GenerationApproach."
    )
    generation_change: Optional[GenChangeSummary] = Field(
        default=None,
        description="Summary of parameter adjustments made for a requested perceptual feature.",
    )


class NavigationApproach(BaseModel):
    """Library search / generative fallback approach."""

    approach_type: Literal["NavigationApproach"]
    natural_language_search_query: str = Field(
        description="Natural-language search query for navigating VibViz or generating via HapticGen."
    )
    force_genai: Optional[bool] = Field(
        default=False,
        description="Force using HapticGen to generate a brand-new or unseen vibration signal.",
    )


class ModifyApproach(BaseModel):
    """Iterative modification approach on the active vibration."""

    approach_type: Literal["ModifyApproach"]
    change_amplitude_factor: Optional[float] = Field(
        None, description="Multiply signal amplitude by this factor."
    )
    time_stretch_factor: Optional[float] = Field(
        None, description="Scale tempo/duration via resampling (>1 slower, <1 faster)."
    )
    truncate_or_extend_signal_factor: Optional[float] = Field(
        None, description="Truncate (<1) or loop-extend (>1) signal length by this factor."
    )
    reverse_signal: Optional[bool] = Field(None, description="Reverse the vibration waveform in time.")
    A_W_option: Optional[AmplitudeEnvelopeType] = Field(
        None,
        title="Whole Amplitude Envelope",
        description="Optional overall amplitude envelope to apply to the modified signal.",
    )


class LLMResponse(BaseModel):
    """HapTALK assistant structured response."""

    response_msg: str = Field(
        description="Verbal response always read aloud via screen reader before applying an approach."
    )
    approach: Optional[Union[GenerationApproach, NavigationApproach, ModifyApproach]] = Field(
        None,
        description="Selected authoring approach for the user request.",
        discriminator="approach_type",
    )


class NavResponseResource(BaseModel):
    """Candidate vibration resource selected from VibViz."""

    resource: str = Field(..., description="The selected resource ID from TAG_LIST.")
    reason: str = Field(..., description="Reason for selecting the resource.")
    match_confidence: float = Field(
        ..., ge=0, le=1, description="Confidence score between 0 and 1 for the library match."
    )


class NavResponseFeature(BaseModel):
    """Tag/feature explaining a VibViz selection."""

    feature: str = Field(..., description="Feature explaining the selection.")
    importance: float = Field(..., description="Importance weight of the feature (0 to 1).")


class LLMNavResponse(BaseModel):
    """Structured VibViz navigation response."""

    resources: list[NavResponseResource] = Field(
        ..., description="Selected resources from TAG_LIST with reasons and confidence scores."
    )
    features: list[NavResponseFeature] = Field(
        ..., description="Features explaining the selected resources and their importance rates."
    )


base_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful assistant who helps users create custom vibrations. Use one of three primary approaches based on user input: NavigationApproach, GenerationApproach, or ModifyApproach.

            1. **Navigating Descriptions (NavigationApproach)**:
            - Use this approach if users describe vibrations using physical, sensory, emotional, or metaphoric words, or usage examples.
            - Select NavigationApproach and provide `natural_language_search_query` to navigate the vibrations using an LLM search.
            - Provide the user with a message showing and explaining your search query.
            - Set `force_genai=True` if the user explicitly requests generating a brand new or unseen signal.

            2. **Designing Vibrations Systematically (GenerationApproach)**:
            - Use this approach if users mention specific vibration parameters such as frequency or envelope frequency, number of pulses, or duration.
            - Provide `generation_parameters` and ensure `generation_change` is None initially.
            - For further changes, provide the adjusted `generation_parameters` and fill `generation_change` appropriately:
                - For pleasant or positive feelings, decrease "Amplitude" or "Rhythm".
                - For exciting or urgent feelings, increase "Amplitude" or "Duration".
                - For rough sensations, increase "Amplitude" or "Duration".
            - Provide the user with a message explaining the generation parameters and changes made.

            3. **Modifying Vibrations (ModifyApproach)**:
            - Use this approach after navigating or generating vibrations to modify the last vibration:
                - `change_amplitude_factor`: >1.0 stronger, <1.0 weaker.
                - `time_stretch_factor`: >1.0 slower, <1.0 faster.
                - `truncate_or_extend_signal_factor`: >1.0 extend by looping, <1.0 truncate.
                - `reverse_signal`: True to reverse the waveform.
                - `A_W_option`: CONTINUOUS, INCREASE, DECREASE, or INCREASE_DECREASE overall amplitude envelope.

            Always output the `approach.approach_type` discriminator and a clear verbal `response_msg`.
            """,
        ),
        ("placeholder", "{conversation}"),
    ]
)

nav_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful assistant who navigates users through descriptions for vibrations in a library.
            You must provide selections in the specified format.
            If you can extract physical, sensory, emotional, metaphoric words, or usage examples that describe a vibration, provide corresponding vibrations ("resources") from 'TAG_LIST'.
            Provide multiple "resources" (at least two if possible), along with "features" (from TAG_LIST tags) and "importance" (0 to 1) and a reason + match_confidence (0 to 1) per resource.
            If no appropriate resource exists, or the user wants a brand new unseen signal, return empty lists.
            """,
        ),
        ("system", "TAG_LIST: {tag_list}"),
        ("human", "{input_query}"),
    ]
)


def get_default_chains() -> LLMChains:
    """Lazily initialize default OpenAI function-calling chains."""
    global _default_chains
    if _default_chains is None:
        gpt_model = ChatOpenAI(
            api_key=_get_openai_api_key(),  # type: ignore
            model=OPENAI_CHAT_MODEL,
            temperature=0,
        )
        _default_chains = LLMChains(
            base_chain=base_prompt | gpt_model.with_structured_output(LLMResponse, method="function_calling"),
            nav_chain=nav_prompt | gpt_model.with_structured_output(LLMNavResponse, method="function_calling"),
        )
    return _default_chains


def chat_chatgpt(conversation: Sequence[BaseMessage], llmchains: Optional[LLMChains] = None) -> LLMResponse:
    """Route a conversation turn into a structured HapTALK authoring action."""
    if CH_DISABLE_OPENAI:
        return LLMResponse(
            response_msg="OpenAI API is disabled (CH_DISABLE_OPENAI=true). Generated a sample 200 Hz vibration.",
            approach=GenerationApproach(
                approach_type="GenerationApproach",
                generation_parameters=GenSignalInput(),
                generation_change=None,
            ),
        )

    chains = llmchains or get_default_chains()
    try:
        response = chains.base_chain.invoke({"conversation": conversation})
    except ValidationError as exc:
        logger.error("Structured output validation error: %s", exc)
        raise
    return response  # type: ignore


def nav_chatgpt(input_query: str, tag_list: str, llmchains: Optional[LLMChains] = None) -> LLMNavResponse:
    """Rank candidate VibViz vibration resources for a natural-language query."""
    if CH_DISABLE_OPENAI:
        return LLMNavResponse(resources=[], features=[])

    chains = llmchains or get_default_chains()
    response = chains.nav_chain.invoke({"input_query": input_query, "tag_list": tag_list})
    return response  # type: ignore


def llmtests(llmchains: Optional[LLMChains] = None):
    """End-to-end prompt regression suite (requires OPENAI_API_KEY)."""
    chains = llmchains or get_default_chains()
    start_time = time.time()

    test_conversation: list[BaseMessage] = [
        HumanMessage(content="Please generate a signal with 3 pulses and a duration of 2 seconds.")
    ]
    response = chat_chatgpt(test_conversation, llmchains=chains)
    assert (
        response.approach is not None
        and response.approach.approach_type == "GenerationApproach"
        and response.approach.generation_parameters.rhythm == 3
        and response.approach.generation_parameters.dur == 2
    ), response

    test_conversation = [
        HumanMessage(
            content="Please generate a 2-second vibration with 4 pulses. The pulses' envelope should be ramp-up."
        )
    ]
    response = chat_chatgpt(test_conversation, llmchains=chains)
    assert (
        response.approach is not None
        and response.approach.approach_type == "GenerationApproach"
        and response.approach.generation_parameters.dur == 2
        and response.approach.generation_parameters.rhythm == 4
        and response.approach.generation_parameters.A_E_option == AmplitudeEnvelopeType.INCREASE
    ), response

    if response.response_msg:
        test_conversation.append(AIMessage(content=response.response_msg))
    test_conversation.append(HumanMessage(content="Please make the vibration feel stronger."))
    response = chat_chatgpt(test_conversation, llmchains=chains)
    assert (
        response.approach is not None
        and response.approach.approach_type == "ModifyApproach"
        and response.approach.change_amplitude_factor is not None
        and response.approach.change_amplitude_factor > 1
    ), response

    elapsed = time.time() - start_time
    print(f"LLM prompt regression tests passed in {elapsed:.2f}s.")


if __name__ == "__main__":
    llmtests()
