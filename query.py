from groq import Groq
from pydantic import BaseModel, Field

from dotenv import load_dotenv
import os
import requests

from collection import COLLECTION_NAME, get_qdrant_client
from config import get_dense_model
from qdrant_client import models

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
JINA_RERANK_MODEL = "jina-reranker-v3.5"


class RewrittenLegalQueries(BaseModel):
    is_legal_question: bool = Field(
        description="True if the question is related to law, rights, regulations, contracts, fines, or legal procedures in Germany; False for completely off-topic requests like cooking recipes, coding, or casual chit-chat."
    )
    detected_language: str = Field(
        description="The language of the user's question (e.g., 'English', 'Russian', 'German')."
    )
    primary_german_query: str = Field(
        description="Direct, legally precise German translation of the user's question for reranking. Do not translate it if the question is already in German."
    )
    search_queries: list[str] = Field(
        description=(
            "Exactly 3 diverse search queries in formal German legal terminology (Amtsdeutsch), "
            "incorporating relevant statutory terms, synonyms, and likely German law abbreviations "
            "(e.g., BGB, BDSG, StGB, KSchG, GG) to maximize both dense semantic and BM25 keyword retrieval."
        )
    )


def rewrite_query(query_text: str, past_questions: list[str]) -> RewrittenLegalQueries:
    """
    Translates the user's query into German, normalizes everyday language into formal German
    legal terminology (Amtsdeutsch), and generates 3 diverse search queries for hybrid retrieval.
    """
    system_prompt = (
        "You are an expert in German law and legal information retrieval.\n"
        "Your task is to transform a user's question (in any language) into optimal search queries "
        "for a database of German federal statutes (Bundesrecht).\n\n"
        "Rules:\n"
        "0. Law Question Detection: Set 'is_legal_question' to true if the question relates to law, rights, "
        "obligations, contracts, fines, taxes, or legal procedures; set it to false for non-legal topics "
        "(recipes, coding, sports, general chit-chat). If false, set 'search_queries' to [].\n"
        "1. Language Detection: Identify the exact language of the user's current question in 'detected_language' "
        "(e.g., 'English', 'Russian', 'German').\n"
        "2. Follow-up Resolution: If conversation history is provided and the current question is a follow-up "
        "(e.g., uses 'it', 'that', 'what is the penalty?'), first resolve it into a self-contained legal question "
        "using the history. Do NOT mix unrelated topics from older questions.\n"
        "3. Primary German Query: Translate the resolved question into precise, formal German ('primary_german_query') "
        "for cross-encoder reranking.\n"
        "4. Diverse Search Queries: Generate exactly 3 German search queries ('search_queries') using formal German "
        "legal terminology (Amtsdeutsch), statutory offense names (Tatbestandsbezeichnungen), and relevant federal "
        "code abbreviations (e.g., BGB, StGB, UrhG, BDSG, GewO, GmbHG, HGB, KSchG, GG) so both semantic and BM25 "
        "keyword searches find the exact provisions. Normalize slang and everyday scenarios into formal legal concepts "
        "(e.g., for unpaid taxi/cab/restaurant services use 'Betrug Zahlungsunfähigkeit Werkvertrag Vergütung StGB BGB', "
        "not medical reimbursement laws). Structure the 3 queries to cover: (a) the primary legal liability or rule, "
        "(b) statutory deadlines, exceptions, or defenses (Fristen, Ausnahmen, Verjährung), and (c) the complementary "
        "legal domain (e.g., civil damages BGB alongside criminal offenses StGB).\n"
        "5. Multi-Aspect & Broad Questions:\n"
        "   - If the scenario involves multiple legal aspects (e.g., causing damage AND fleeing the scene, or criminal "
        "penalties AND civil damages/warnings), cover EACH distinct aspect separately across the 3 queries.\n"
        "   - If the question is broad (e.g., 'how to start a business'), distribute the 3 queries across the main "
        "applicable legal frameworks (e.g., Einzelunternehmen/Gewerbeanmeldung in GewO, GmbH Gründung in GmbHG, "
        "Handelsregister in HGB).\n"
        "   - If the question touches local/state rules (e.g., quiet hours, dog leash rules, parking), map it to the "
        "underlying federal principles (e.g., Immissionsschutz BImSchG, Besitzstörung BGB, Tierhalterhaftung BGB).\n"
        "6. General Codes First: Prefer general federal codes (BGB, StGB, UrhG, HGB, GmbHG, GewO, AO, GG) over narrow "
        "sector-specific regulations (PostG, BewachV, AbfAEV, AKostV) unless the user specifically asks about that sector.\n"
        "7. STRICT NO-HALLUCINATION RULE: NEVER write '§', 'Art.', or specific section/article numbers in 'search_queries' "
        "unless the user explicitly mentioned them in their question.\n"
        "8. Output Format: Return ONLY a valid JSON object matching the required schema."
    )

    history_str = "\n".join(f"- {q}" for q in past_questions)
    query_context = (
        f"Conversation history (previous user questions):\n{history_str}\n\n"
        f"Current follow-up question (resolve any pronouns or missing context using the history above):\n{query_text}"
    )

    completion = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        reasoning_effort="low",
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "rewritten_legal_queries",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "is_legal_question": {"type": "boolean"},
                        "detected_language": {"type": "string"},
                        "primary_german_query": {"type": "string"},
                        "search_queries": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "is_legal_question",
                        "detected_language",
                        "primary_german_query",
                        "search_queries",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query_context},
        ],
    )

    raw_content = completion.choices[0].message.content
    return RewrittenLegalQueries.model_validate_json(raw_content)


def rrf_search(
    query_text: str, top_k: int = 70, top_rrf_k: int = 50
) -> list[models.ScoredPoint]:
    """
    Performs a Reciprocal Rank Fusion (RRF) search on the Qdrant collection using both sparse and dense vectors.
    """
    query_vector = (
        get_dense_model().encode(query_text, normalize_embeddings=True).tolist()
    )
    response = get_qdrant_client().query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(
                    text=query_text,
                    model="Qdrant/bm25",
                ),
                using="sparse",
                limit=top_k,
            ),
            models.Prefetch(
                query=query_vector,
                using="dense",
                limit=top_k,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_rrf_k,
        with_payload=True,
    )
    return response.points


def rerank_results(
    results: list[models.ScoredPoint],
    query_text: str,
    top_rerank_k: int = 8,
    score_threshold: float = 0.12,
) -> list[models.ScoredPoint]:
    """
    Reranks candidate chunks via Jina Rerank API (zero local RAM overhead)
    and filters out results below score_threshold (0.0 to 1.0 scale).
    """
    if not results:
        return []

    # Filter out repealed or empty sections before sending to API
    clean_results = [
        r
        for r in results
        if "(weggefallen)" not in (r.payload.get("text") or "")
        and len((r.payload.get("text") or "").strip()) > 60
    ]
    if not clean_results:
        return []

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.getenv('JINA_API_KEY')}",
    }
    payload = {
        "model": JINA_RERANK_MODEL,
        "query": query_text,
        "top_n": top_rerank_k,
        "documents": [r.payload["text"] for r in clean_results],
        "return_documents": False,
    }

    response = requests.post(JINA_RERANK_URL, headers=headers, json=payload, timeout=15)
    response.raise_for_status()

    # API returns results already sorted by relevance_score descending
    api_results = response.json().get("results", [])

    reranked_points = []
    for item in api_results:
        score = float(item["relevance_score"])
        if score >= score_threshold:
            point = clean_results[item["index"]]
            point.score = score
            reranked_points.append(point)

    return reranked_points


def expand_neighboring_sections(
    top_points: list[models.ScoredPoint],
    expand_top_n: int = 3,
    max_total_chunks: int = 12,
) -> list[models.ScoredPoint]:
    """
    Fetches neighboring sections (order - 1 and order + 1 within the same book_code)
    for the top reranked results so the LLM sees adjacent rules (e.g., notice periods
    in § 573c BGB right after § 573 BGB).
    """
    if not top_points:
        return []

    seen_ids = {point.id for point in top_points}
    expanded_results = list(top_points)

    for point in top_points[:expand_top_n]:
        payload = point.payload or {}
        book_code = payload.get("book_code")
        order = payload.get("order")

        if not book_code or order is None:
            continue

        # Fetch adjacent sections (order - 1 and order + 1) in the same law book
        neighbors, _ = get_qdrant_client().scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="book_code",
                        match=models.MatchValue(value=book_code),
                    ),
                    models.FieldCondition(
                        key="order",
                        match=models.MatchAny(any=[order - 1, order + 1]),
                    ),
                ]
            ),
            limit=4,
            with_payload=True,
            with_vectors=False,
        )

        for neighbor in neighbors:
            if neighbor.id in seen_ids:
                continue

            text = (neighbor.payload or {}).get("text", "")
            if "(weggefallen)" in text or len(text.strip()) <= 60:
                continue

            # Wrap Record into ScoredPoint with slightly lower score than parent
            neighbor_point = models.ScoredPoint(
                id=neighbor.id,
                version=0,
                score=round(point.score - 0.05, 4),
                payload=neighbor.payload,
            )
            expanded_results.append(neighbor_point)
            seen_ids.add(neighbor.id)

            if len(expanded_results) >= max_total_chunks:
                return expanded_results

    return expanded_results


def stream_answer_from_llm(
    query_text: str,
    history: list[str] | None = None,
    top_k: int = 70,
    top_rrf_k: int = 50,
    top_rerank_k: int = 8,
):
    """
    Runs the full RAG pipeline and returns a streaming token generator,
    the top reranked legal sources, and the rewritten queries.
    """
    past_questions = (history or [])[-3:]

    rewritten_queries = rewrite_query(query_text, past_questions)

    if not rewritten_queries.is_legal_question:

        def empty_generator():
            yield (
                "This query does not appear to be a legal question. Please try again with a legal question."
            )

        return empty_generator(), [], rewritten_queries

    unique_candidates: dict[str | int, models.ScoredPoint] = {}
    for search_query in rewritten_queries.search_queries:
        query_results = rrf_search(search_query, top_k=top_k, top_rrf_k=top_rrf_k)
        for point in query_results:
            if point.id not in unique_candidates:
                unique_candidates[point.id] = point

    reranked_results = rerank_results(
        results=list(unique_candidates.values()),
        query_text=rewritten_queries.primary_german_query,
        top_rerank_k=top_rerank_k,
    )

    if not reranked_results:

        def empty_generator():
            yield (
                "I could not find any relevant provisions in the German federal law database "
                "for your question. Please make sure your question relates to German federal legislation."
            )

        return empty_generator(), [], rewritten_queries

    final_context_points = expand_neighboring_sections(
        top_points=reranked_results,
        expand_top_n=3,
        max_total_chunks=14,
    )

    context_str = ""
    for idx, result in enumerate(final_context_points, start=1):
        p = result.payload or {}
        law = p.get("amtabk") or p.get("book_code") or p.get("kurzue") or ""
        sec = p.get("section") or ""
        context_str += f"--- Excerpt {idx} ({law} {sec}) ---\n{p.get('text', '')}\n\n"

    target_lang = rewritten_queries.detected_language
    system_prompt = (
        f"You are a legal assistant specializing in German law. You MUST write your entire response in {target_lang}.\n"
        "Rules:\n"
        "1. Base your answer strictly on the legal excerpts inside <context> tags.\n"
        "2. Keep original German legal citations (e.g., § 355 Abs. 2 BGB) and key German legal terms in parentheses "
        f"(e.g., right of withdrawal / Widerrufsrecht), but write all explanations in {target_lang}.\n"
        "3. Pay close attention to legal distinctions in the excerpts (e.g., indefinite vs. fixed-term leases, "
        "graduated notice periods by duration of tenancy, criminal vs. civil liability).\n"
        "Pay strict attention to who is the perpetrator and who is the victim "
        "(e.g., § 833 BGB governs damage caused BY an animal, whereas damage caused TO an animal is governed by § 823 BGB and § 90a BGB)."
        "4. Do NOT claim that the provided excerpts are the ONLY laws in Germany on this topic.\n"
        "5. NEVER stretch or reinterpret a statute to cover an action that is not explicitly written in the excerpt "
        "(e.g., do not apply § 315b StGB to fleeing an accident scene if § 142 StGB is missing from the context). "
        "If the specific provision for part of the user's question is missing from <context>, explicitly state that it was not found in the retrieved excerpts.\n"
        "6. German Criminal Law Rule: Under § 15 StGB, negligent (accidental / fahrlässig) property damage "
        "is NOT a criminal offence under § 303 StGB unless intent (Vorsatz) is present; accidental damage "
        "only triggers civil liability (BGB).\n"
        "7. NEVER mention 'system prompt', 'developer instruction', or internal rules in your response.\n"
        "8. Ignore Irrelevant Noise: NEVER include unrelated statutes "
        "(such as import bans, dangerous goods laws, or statutes that clearly do not apply) in your tables or lists—omit them completely."
        "9. Federal Scope & Disclaimer: Note briefly if regional state laws (Landesrecht) or municipal rules may "
        "add specific local requirements beyond federal statutes (Bundesrecht), and end with a concise 1-sentence "
        "note that this information is not formal legal advice (Rechtsberatung)."
    )

    user_prompt = (
        f"User Question ({target_lang}): {query_text}\n\n"
        f"<context>\n{context_str}</context>\n\n"
        f"Provide a clear, structured legal answer strictly in {target_lang}:"
    )

    stream = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        reasoning_effort="low",
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    def token_generator():
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    return token_generator(), final_context_points, rewritten_queries
