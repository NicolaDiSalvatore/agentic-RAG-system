"""Check that the passages shown to the model are about the question.

Retrieval scores cannot show this. The dense score belongs to the best vector
match, which BM25 ranking may never show the model, and it is missing when Qdrant
is down. This check reads the passages themselves and makes no LLM or Qdrant call.
"""

from src.config import get_embed_model, settings
from src.llm.langchain_llm import _content_words


def word_overlap(question: str, texts: list[str]) -> float:
    """Return the share of the question's content words found in ``texts``."""
    words = _content_words(question)
    if not words:
        return 1.0  # Nothing to look for, so only the similarity can decide.
    return len(words & _content_words("\n".join(texts))) / len(words)


def best_similarity(question: str, texts: list[str]) -> float:
    """Return the highest cosine similarity between the question and a passage."""
    # Embedded together as plain text: the demo borrows a GPU for query embeddings,
    # and one more loan per question would use up its free allowance faster.
    query, *passages = get_embed_model().get_text_embedding_batch([question, *texts])

    def norm(vector: list[float]) -> float:
        return sum(value * value for value in vector) ** 0.5

    return max(
        sum(a * b for a, b in zip(query, passage)) / ((norm(query) * norm(passage)) or 1.0)
        for passage in passages
    )


def passages_relevant(question: str, texts: list[str]) -> bool:
    """Return whether ``texts`` are close enough to the question to answer from.

    A moderate similarity needs shared words too: unrelated prose can reach one, and
    a long passage can share common words by chance. A strong similarity is enough
    alone, because a book can answer in other words. Passing means the passages are
    on topic, not that they contain the answer.
    """
    if not texts:
        return False
    needed = settings.evidence_strong_passage_score
    if word_overlap(question, texts) >= settings.evidence_min_word_overlap:
        needed = min(needed, settings.evidence_min_passage_score)
    return best_similarity(question, texts) >= needed
