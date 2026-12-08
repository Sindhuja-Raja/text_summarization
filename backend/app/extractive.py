import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.preprocessing import preprocess_tokens, split_sentences, unique_sentences


MAX_TEXTRANK_SENTENCES = 1_200


def summarize_extractive(text: str, target_words: int) -> str:
    sentences = unique_sentences(split_sentences(text))
    if not sentences:
        return ""
    if len(sentences) == 1:
        return sentences[0]

    rank_sentences = sentences
    if len(rank_sentences) > MAX_TEXTRANK_SENTENCES:
        rank_sentences = sorted(
            rank_sentences,
            key=lambda sentence: len(preprocess_tokens(sentence)),
            reverse=True,
        )[:MAX_TEXTRANK_SENTENCES]

    prepared = [" ".join(preprocess_tokens(sentence)) for sentence in rank_sentences]
    empty = [index for index, value in enumerate(prepared) if not value]
    for index in empty:
        prepared[index] = rank_sentences[index].lower()

    matrix = TfidfVectorizer().fit_transform(prepared)
    tfidf_scores = np.asarray(matrix.sum(axis=1)).ravel()
    similarities = cosine_similarity(matrix)
    np.fill_diagonal(similarities, 0)
    graph = nx.from_numpy_array(similarities)
    textrank = nx.pagerank(graph, weight="weight")
    rank_scores = np.array([textrank[index] for index in range(len(rank_sentences))])

    def normalize(scores: np.ndarray) -> np.ndarray:
        maximum = float(scores.max())
        return scores / maximum if maximum else scores

    scores = 0.45 * normalize(tfidf_scores) + 0.55 * normalize(rank_scores)
    ranked = sorted(range(len(rank_sentences)), key=lambda index: scores[index], reverse=True)

    selected: list[tuple[int, str]] = []
    words = 0
    for index in ranked:
        sentence = rank_sentences[index]
        sentence_words = len(sentence.split())
        if selected and words + sentence_words > target_words:
            continue
        selected.append((index, sentence))
        words += sentence_words
        if words >= target_words:
            break
    if not selected:
        selected.append((ranked[0], rank_sentences[ranked[0]]))
    return " ".join(sentence for _, sentence in sorted(selected))
