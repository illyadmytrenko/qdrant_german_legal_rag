from sentence_transformers import SentenceTransformer
import torch
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from fastembed.rerank.cross_encoder import TextCrossEncoder
import streamlit as st

ENCODER_NAME = "litillabs/litil-embed-0.6b"
RERANKER_NAME = "jinaai/jina-reranker-v2-base-multilingual"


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
    # on CPU (Streamlit Cloud), use float32 instead of bfloat16 for better performance
    model_dtype = torch.float32 if device == "cpu" else torch.bfloat16

    dense = SentenceTransformer(
        ENCODER_NAME,
        device=device,
        model_kwargs={"dtype": model_dtype},
    )

    # On CPU (Streamlit Cloud), quantize Linear layers to INT8 to cut RAM
    if device == "cpu":
        dense.eval()
        quantize_(dense, Int8DynamicActivationInt8WeightConfig())

    return dense


# Initialize the cross-encoder reranker model for re-ranking search results
@st.cache_resource(show_spinner="Loading cross-encoder reranker...")
def get_reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name=RERANKER_NAME)
