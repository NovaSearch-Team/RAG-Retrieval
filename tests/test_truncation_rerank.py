from unittest.mock import Mock

import pytest

from rag_retrieval.infer.reranker_models.cross_encoder_ranker import CorssEncoderRanker
from rag_retrieval.infer.reranker_models.llm_rankers import LLMRanker


@pytest.mark.parametrize("ranker_type", [CorssEncoderRanker, LLMRanker])
@pytest.mark.parametrize(
    "docs, scores, expected",
    [
        (["one"], 0.75, [(0, "one", 0.75, 1)]),
        (["", "one"], 0.75, [(0, "one", 0.75, 1)]),
        (["one", "two"], [0.25, 0.75], [(1, "two", 0.75, 1), (0, "one", 0.25, 2)]),
    ],
)
def test_truncation_rerank(ranker_type, docs, scores, expected):
    ranker = object.__new__(ranker_type)
    ranker.verbose = 0
    ranker.compute_score = Mock(return_value=scores)
    ranked = ranker.rerank("query", docs, long_doc_process_strategy="max_length_truncation")
    assert [(r.doc_id, r.text, r.score, r.rank) for r in ranked.results] == expected
