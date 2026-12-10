import logging
import streamlit as st

logger = logging.getLogger("HapTALK")


def reset_conversation():
    """Reset the active HapTALK conversation state."""
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Welcome to HapTALK! I'll assist you in designing a vibration through conversation. How can I help you?",
        }
    ]
    st.session_state.plot_counter = 1
    st.session_state.key_counter_reset = st.session_state.key_counter
    logger.debug("Conversation cleared.")


def sidebar():
    """Render optional sidebar controls and project attribution."""
    with st.sidebar:
        st.button("Clear Conversation", on_click=reset_conversation)
        st.markdown(
            "## How to use\n"
            "1. Describe a vibration you want to create using natural language or voice input.\n"
            "2. Explore generated waveforms via tactile playback, sped-up audio preview, or AI visual description.\n"
            "3. Refine intensity, tempo, rhythm, or amplitude envelope through follow-up dialogue.\n"
        )
        st.markdown("---")
        st.markdown("# About")
        st.markdown("HapTALK is an exploratory conversational vibrotactile pattern editor for blind and low-vision users.")
        st.markdown(
            "Joint research prototype by [HAMLab (GIST)](http://ham.gist.ac.kr/) and [Arizona State University](https://hastiseifi.com/)."
        )
        st.markdown("---")
