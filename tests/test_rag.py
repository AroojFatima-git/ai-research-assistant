import os
import unittest
from unittest import mock

from src.rag import (
    Chunk, ConversationHistory, answer, chunk_text, compare_documents,
    generate_report, llm_answer, retrieve, summarize,
)


def sample_chunks():
    return (
        chunk_text("Machine learning models learn patterns from data. "
                   "Neural networks are a type of machine learning model.",
                   "paper-a.pdf", 2)
        + chunk_text("Photosynthesis converts sunlight into chemical energy "
                     "in plant leaves.", "paper-b.pdf", 5)
    )


class TestRag(unittest.TestCase):
    def test_chunking_overlap(self):
        chunks = chunk_text(" ".join(f"word{i}" for i in range(2000)), "x.pdf", 1)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.page == 1 for c in chunks))

    def test_answer_has_citation(self):
        text, sources = answer("What do machine learning models learn?",
                               sample_chunks())
        self.assertIn("page 2", text)
        self.assertTrue(sources)

    def test_retrieval_ranks_relevant_first(self):
        hits = retrieve("photosynthesis sunlight energy", sample_chunks())
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].source, "paper-b.pdf")

    def test_no_relevant_answer(self):
        text, sources = answer("quantum chromodynamics lattice gauge",
                               sample_chunks())
        self.assertEqual(sources, [])

    def test_summarize(self):
        self.assertTrue(summarize(sample_chunks()))

    def test_compare_documents(self):
        a = chunk_text("Neural networks learn from training data and labels.",
                       "a.pdf", 1)
        b = chunk_text("Plants use sunlight and water for photosynthesis.",
                       "b.pdf", 1)
        result = compare_documents(a, b, "a.pdf", "b.pdf")
        self.assertIn("neural", result["only_in_a"])
        self.assertIn("photosynthesis", result["only_in_b"])

    def test_history_and_report(self):
        history = ConversationHistory()
        chunks = sample_chunks()
        text, sources = answer("machine learning patterns", chunks)
        history.add("machine learning patterns", text, sources)
        self.assertIn("Q1", history.to_markdown())
        report = generate_report(chunks, history)
        self.assertIn("# AI Research Report", report)
        self.assertIn("paper-a.pdf", report)

    def test_llm_not_configured_returns_none(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            hits = retrieve("machine learning", sample_chunks())
            self.assertIsNone(llm_answer("machine learning?", hits))


if __name__ == "__main__":
    unittest.main()
