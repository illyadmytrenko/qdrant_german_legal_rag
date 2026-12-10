from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("litillabs/litil-embed-0.6b")

# Define a custom text splitter for German legal documents that respects legal section boundaries and token limits
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer=tokenizer,
    chunk_size=512,  # size of each chunk in tokens
    chunk_overlap=64,  # overlap ~12% of chunk size
    separators=[
        "\n§ ",
        "\nArtikel ",
        "\nArt. ",
        "\n(",
        "\n\n",
        "\n1.",
        "\n2.",
        "\n3.",
        "\n4.",
        "\n5.",
        "\n",
        ". ",
        " ",
        "",
    ],
)


# Function to split a German legal document into chunks with contextual headers
def german_legal_splitter(doc: dict) -> list[str]:
    """
    Splits a German legal document into token-aware chunks while preserving context and headers.
    Each chunk will have a header that includes the book code, law name, section, and title for better context in retrieval.
    """
    chunks = splitter.split_text(doc["markdown_content"])

    law_name = doc["kurzue"] or doc["amtabk"]
    title_part = f"({law_name})" if law_name else ""
    # Create a header for each chunk that includes the book code, law name, section, and title
    header = f"{doc['book_code']} {title_part} | {doc['section']} {doc['title']}\n\n"

    return [header + chunk for chunk in chunks]
