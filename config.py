from sentence_transformers import SentenceTransformer
import torch
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from fastembed.rerank.cross_encoder import TextCrossEncoder
import streamlit as st

ENCODER_NAME = "litillabs/litil-embed-0.6b"


# Determine the device for model inference (GPU, MPS, or CPU)
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Initialize the dense embedding model (0.6B parameters, 1024 dimensions)
@st.cache_resource(show_spinner="Loading dense embedding model...")
def get_dense_model() -> SentenceTransformer:
    device = get_device()

    dense = SentenceTransformer(
        ENCODER_NAME,
        device=device,
        model_kwargs={"dtype": torch.bfloat16},
    )

    # On CPU (Streamlit Cloud), quantize Linear layers to INT8 to cut RAM
    if device == "cpu":
        dense.eval()
        quantize_(dense, Int8DynamicActivationInt8WeightConfig())

    return dense
