from google import genai
import time
import logging
import time

logger = logging.getLogger(__name__)

def configure_gemini(api_key):
    """
    Creates and returns the Gemini API client.
    """
    return genai.Client(api_key=api_key)


def build_context(retrieved_records):
    """
    Converts retrieved records into readable context
    for Gemini.
    """

    context_parts = []
    for record in retrieved_records:
        context_parts.append(
            f"""
SOURCE {record['rank']}
Page: {record['page']}
Chunk: {record['chunk_number']}
Similarity: {record['similarity']:.4f}

Text:
{record['text']}
""")
    return "\n".join(context_parts)
    print("RETRIEVAL FINISHED. CHUNKS:", len(retrieved_records), flush=True)


def generate_answer(question, retrieved_records, gemini_client):
    """Generate a source-grounded answer using retrieved context."""

    context_text = build_context(retrieved_records)

    prompt = f"""
You are a source-grounded research assistant.

Answer using ONLY the retrieved document context.
Do not invent technical details or use outside knowledge.
If the context is insufficient, state that clearly.
Mention relevant page and chunk numbers.

Question:
{question}

Retrieved context:
{context_text}

Provide:
## Direct answer
## Evidence from the paper
## Important technical points
## Limitations
## Sources
"""

    for attempt in range(3):
        try:
            logger.info(
                "Calling Gemini. Attempt %s. Context length: %s",
                attempt + 1,
                len(context_text),
            )
            print("GEMINI CALL STARTING", flush=True)
            response = gemini_client.models.generate_content(
                model="gemini-3.6-flash",
                contents=prompt,
            )
            print("GEMINI CALL FINISHED", flush=True)
            logger.info("Gemini response received")

            try:
                answer = response.text
            except Exception:
                logger.exception("Unable to extract Gemini response text")
                raise

            if not answer:
                logger.error("Gemini returned an empty response")
                raise ValueError("Gemini returned an empty response.")

            return answer.strip()

        except Exception as error:
            logger.exception("Gemini generation failed")

            error_text = str(error)

            if "503" not in error_text or attempt == 2:
                raise

            wait_time = 2 ** attempt
            logger.warning("Retrying Gemini in %s seconds", wait_time)
            time.sleep(wait_time)

    return ""