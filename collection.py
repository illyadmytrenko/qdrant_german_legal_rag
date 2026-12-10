from qdrant_client import QdrantClient, models
from huggingface_hub import login
import streamlit as st

from dotenv import load_dotenv
import os

load_dotenv()


# Define the collection name and dimensions for the dense vector embeddings
COLLECTION_NAME = "portfolio_legal_rag"
DIMS = 1024


# Initialize Qdrant client
@st.cache_resource(show_spinner="Connecting to Qdrant...")
def get_qdrant_client() -> QdrantClient:
    api_key = os.getenv("API_KEY")
    api_endpoint = os.getenv("API_ENDPOINT")
    return QdrantClient(url=api_endpoint, api_key=api_key)


# Creating collection with both dense and sparse vectors just ONCE
def ensure_collection_exists(client: QdrantClient) -> None:
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            # Define dense vector configuration for the embedding model with cosine distance
            vectors_config={
                "dense": models.VectorParams(distance=models.Distance.COSINE, size=DIMS)
            },
            # Define sparse vector configuration for FastEmbed BM25 with IDF modifier from the Qdrant FastEmbed model
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
    else:
        print(f"Collection {COLLECTION_NAME} already exists. Skipping creation.")
