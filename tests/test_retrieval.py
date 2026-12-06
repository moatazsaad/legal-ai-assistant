"""Unit tests for retrieval scoring, ranking and prompt building.

A fake embedder maps text to fixed vectors, so the tests check the ranking
logic itself without downloading any model.
"""

import numpy as np
import pandas as pd
import pytest

from app.legal_assistant import SECTION_BOOST, SECTION_KEYWORDS, LegalAIAssistant


class FakeEmbedder:
    """Returns a preset unit vector for each known text."""

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        return np.array([self.vectors[t] for t in texts], dtype=np.float32)


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def make_assistant(vectors=None):
    # Bypass __init__ so no model is loaded.
    a = LegalAIAssistant.__new__(LegalAIAssistant)
    a.section_keywords = {k: list(v) for k, v in SECTION_KEYWORDS.items()}
    a.embed_model = FakeEmbedder(vectors or {})
    a.pipe = None
    return a


@pytest.fixture
def corpus():
    df = pd.DataFrame(
        {
            "provision": ["Delaware law governs.", "Notices must be in writing.", "Invalid terms are severed."],
            "section": ["Governing Laws", "Notices", "Severability"],
        }
    )
    embeddings = np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)])
    return df, embeddings


def test_clean_text_lowercases_and_collapses_spaces():
    assert make_assistant().clean_text("  Governing \n  LAW  ") == "governing law"


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Which court has jurisdiction?", ["governing laws"]),
        ("How do I send written notice?", ["notices"]),
        ("What if a term is unenforceable?", ["severability"]),
        ("What is the weather today?", []),
    ],
)
def test_infer_sections_from_question(question, expected):
    assert make_assistant().infer_sections_from_question(question) == expected


def test_question_can_match_several_sections():
    sections = make_assistant().infer_sections_from_question("Is there tax withholding on insurance premiums?")
    assert set(sections) == {"taxes", "insurances"}


def test_cosine_similarity_is_dot_product_of_normalized_vectors(corpus):
    _, embeddings = corpus
    sims = make_assistant().compute_similarities(unit(1, 1, 0), embeddings)
    np.testing.assert_allclose(sims, [0.7071, 0.7071, 0.0], atol=1e-4)


def test_empty_corpus_returns_empty_similarities():
    assert make_assistant().compute_similarities(unit(1, 0, 0), np.empty((0, 3))).size == 0


def test_highest_similarity_ranks_first_without_keywords(corpus):
    df, embeddings = corpus
    q = "Something about the second clause"
    a = make_assistant({q: unit(0.2, 1, 0.1)})
    results = a.retrieve_provisions(q, df, embeddings, top_k=3)
    assert [r["section"] for r in results] == ["Notices", "Governing Laws", "Severability"]
    assert all(r["final_score"] == pytest.approx(r["similarity"]) for r in results)


def test_section_keyword_boost_can_change_the_ranking(corpus):
    df, embeddings = corpus
    # Slightly closer to Notices by embedding, but the question names a court.
    q = "Which court hears disputes?"
    a = make_assistant({q: unit(0.9, 1, 0)})
    results = a.retrieve_provisions(q, df, embeddings, top_k=2)
    assert results[0]["section"] == "Governing Laws"
    assert results[0]["final_score"] == pytest.approx(results[0]["similarity"] + SECTION_BOOST)
    assert results[1]["final_score"] == pytest.approx(results[1]["similarity"])


def test_top_k_limits_results(corpus):
    df, embeddings = corpus
    q = "anything"
    results = make_assistant({q: unit(1, 1, 1)}).retrieve_provisions(q, df, embeddings, top_k=1)
    assert len(results) == 1


def test_prompt_contains_every_provision_and_the_fallback_instruction():
    items = [
        {"section": "Governing Laws", "provision": "Delaware law governs."},
        {"section": "Notices", "provision": "Notices must be in writing."},
    ]
    prompt = make_assistant().build_prompt("Which law applies?", items)
    assert "[Provision 1]" in prompt and "[Provision 2]" in prompt
    assert "Delaware law governs." in prompt
    assert "The context is insufficient." in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_blank_question_is_rejected_before_retrieval(corpus):
    df, embeddings = corpus
    answer, items = make_assistant().generate_answer("   ", df, embeddings)
    assert answer == "Please enter a valid question." and items == []


def test_prepare_embeddings_normalizes_rows():
    df = pd.DataFrame({"embedding": [[3.0, 4.0], [0.0, 2.0]]})
    out = make_assistant().prepare_embeddings(df)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 1.0], atol=1e-6)
