import streamlit.components.v1 as components
from pathlib import Path

_COMPONENT_DIR = Path(__file__).parent

moon_component = components.declare_component(
    "moon_component",
    path=str(_COMPONENT_DIR)
)