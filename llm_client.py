"""
llm_client.py — Step 3 of the Vectorless RAG pipeline (Tamil-aware version)
Responsibility:
  1. Detect if query is Tanglish, convert it to Tamil script (for BM25 matching)
  2. Build the RAG prompt with Tamil-reply instruction
  3. Call Groq LLaMA and return the answer

New flow for Tamil support:
  Tanglish query
       ↓
  tanglish_to_tamil()  ← Groq call #1 (translation only)
       ↓
  Tamil script query   ← used for BM25 retrieval in app.py
       ↓
  get_answer()         ← Groq call #2 (RAG answer in Tamil)
"""

import os
from groq import Groq
from typing import List, Tuple


def detect_language(query: str) -> str:
    """
    Heuristic to detect if the query is Tanglish, Tamil script, or English.

    Tamil Unicode block: U+0B80 to U+0BFF
    If any character in that range → already Tamil script → return "tamil"
    If ASCII but contains Tanglish phoneme patterns → return "tanglish"
    Otherwise → return "english"

    Why not call Groq for this?
    Detection is pure string logic — no API call needed, zero latency.

    Args:
        query: raw user input string
    Returns:
        "tamil" | "tanglish" | "english"
    """
    # Check for any Tamil Unicode character
    if any('\u0B80' <= ch <= '\u0BFF' for ch in query):
        return "tamil"

    # Common Tanglish phoneme patterns (long vowels, retroflex, geminated consonants)
    tanglish_hints = [
        "aa", "ii", "uu",   # long vowels: kaadhal, muudi, puul
        "zh", "nh", "ng",   # retroflex/nasal: vazhi, antha, ponga
        "tt", "nn", "ll",   # gemination: vatta, pulla, solllu
        "th",               # dental: kathai, antha, itha
        "nd", "mb",         # clusters: pandu, ambu
    ]
    query_lower = query.lower()
    if any(hint in query_lower for hint in tanglish_hints):
        return "tanglish"

    return "english"


def tanglish_to_tamil(query: str, model: str = "llama-3.1-8b-instant") -> str:
    """
    Convert a Tanglish query into Tamil Unicode script using Groq.

    Why is this needed?
    BM25 is a KEYWORD matcher — it compares tokens character by character.
    If the PDF has "கதை" but the query has "kathai", there is zero overlap.
    We must convert the query into the same script as the PDF BEFORE retrieval.

    Prompt design:
    - system role: restrict the model strictly to transliteration only
    - temperature=0.0: deterministic output (same input → same Tamil every time)
    - max_tokens=256: transliteration is always short, no need for more

    Example:
        "kathai enna sollutu iruku" → "கதை என்ன சொல்லுது"
        "naan oru manidhan"        → "நான் ஒரு மனிதன்"
    """
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Tamil language expert. "
                    "Your ONLY job: convert Tanglish (Tamil typed in English letters) "
                    "to Tamil Unicode script. "
                    "Return ONLY the Tamil script. No explanation. No extra words. "
                    "If input is already Tamil script, return it unchanged. "
                    "If input is plain English (not Tanglish), return it unchanged."
                )
            },
            {
                "role": "user",
                "content": query
            }
        ],
        temperature=0.0,    # deterministic — transliteration must be consistent
        max_tokens=256,
    )
    return response.choices[0].message.content.strip()


def build_rag_prompt(
    tamil_query: str,
    context_chunks: List[Tuple[str, float]],
    reply_in_tamil: bool = True
) -> str:
    """
    Build the final RAG prompt sent to Groq for answer generation.

    Key changes vs original:
    1. Prompt header is in Tamil — LLMs follow the language of the prompt.
    2. reply_in_tamil flag injects an explicit Tamil-reply instruction.
    3. The "not found" fallback is also in Tamil so the output stays consistent.

    Args:
        tamil_query    : transliterated Tamil query (or original if already Tamil/English)
        context_chunks : BM25 retrieved (chunk_text, score) pairs
        reply_in_tamil : if True, instruct LLM to reply in Tamil
    """
    context = "\n\n---\n\n".join(chunk for chunk, _ in context_chunks)

    if reply_in_tamil:
        lang_instruction = (
            "IMPORTANT: உங்கள் பதில் தமிழ் எழுத்தில் மட்டுமே இருக்க வேண்டும். "
            "English அல்லது Tanglish-ல் பதில் சொல்லாதீர்கள். "
            "சூழலில் பதில் இல்லையென்றால்: 'இந்த ஆவணத்தில் போதுமான தகவல் இல்லை.' என்று சொல்லுங்கள்."
        )
        # Translation of above:
        # "Your answer must be in Tamil script only.
        #  Do not answer in English or Tanglish.
        #  If answer not in context: say 'This document has insufficient information.'"
    else:
        lang_instruction = (
            "If the answer is not in the context, say: "
            "'I don't have enough information in this document.'"
        )

    prompt = f"""நீங்கள் ஒரு ஆவண உதவியாளர். கீழே உள்ள சூழல் மட்டுமே பயன்படுத்தி பதில் சொல்லுங்கள்.
{lang_instruction}

சூழல்:
{context}

கேள்வி: {tamil_query}

பதில்:"""

    return prompt


def get_answer(
    original_query: str,
    context_chunks: List[Tuple[str, float]],
    model: str = "llama-3.1-8b-instant",
    reply_in_tamil: bool = True
) -> Tuple[str, str]:
    """
    Full Tamil-aware RAG pipeline.

    Step 1 — detect_language():
        Check if query is Tamil script, Tanglish, or English.
        Pure string heuristic — no API call, instant.

    Step 2 — tanglish_to_tamil() (only if Tanglish detected):
        Makes Groq API call #1 to transliterate query → Tamil script.
        The returned string is what we passed to BM25 BEFORE this function.
        (app.py calls detect_language + tanglish_to_tamil separately
         so that the translated query can be fed to retriever.retrieve())

    Step 3 — build_rag_prompt():
        Combines Tamil query + retrieved chunks + Tamil-reply instruction.

    Step 4 — Groq call #2:
        LLaMA receives the Tamil-grounded prompt and generates a Tamil answer.

    Returns:
        (tamil_query_used, answer_in_tamil)
        Both returned so app.py can show "Translated to: ..." hint in the UI.
    """
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    # Step 1 + 2: detect and translate if needed
    lang = detect_language(original_query)
    if lang == "tanglish":
        tamil_query = tanglish_to_tamil(original_query, model=model)
    else:
        # Already Tamil script or English — use as-is
        tamil_query = original_query

    # Step 3: build Tamil RAG prompt
    prompt = build_rag_prompt(
        tamil_query=tamil_query,
        context_chunks=context_chunks,
        reply_in_tamil=reply_in_tamil
    )

    # Step 4: generate answer
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                # Reinforce at system level — some models need this double-instruction
                "content": (
                    "You are a Tamil document assistant. "
                    "Always reply in Tamil script (தமிழ்). Never in English or Tanglish."
                ) if reply_in_tamil else "You are a helpful document assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=512,
    )

    answer = response.choices[0].message.content.strip()
    return tamil_query, answer