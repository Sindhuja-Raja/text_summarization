import importlib.util

from rouge_score import rouge_scorer


def evaluate_summaries(reference: str, summaries: dict[str, str], include_bertscore: bool = False):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results = {}
    for name, summary in summaries.items():
        scores = scorer.score(reference, summary)
        results[name] = {
            key: {
                "precision": round(value.precision, 4),
                "recall": round(value.recall, 4),
                "f1": round(value.fmeasure, 4),
            }
            for key, value in scores.items()
        }

    bertscore = {"available": False, "reason": "Not requested."}
    if include_bertscore:
        if importlib.util.find_spec("bert_score") is None:
            bertscore = {
                "available": False,
                "reason": "Install backend/requirements-bertscore.txt to enable BERTScore.",
            }
        else:
            from bert_score import score

            names = list(summaries)
            precision, recall, f1 = score(
                [summaries[name] for name in names],
                [reference] * len(names),
                lang="en",
                verbose=False,
            )
            bertscore = {
                "available": True,
                "scores": {
                    name: {
                        "precision": round(precision[index].item(), 4),
                        "recall": round(recall[index].item(), 4),
                        "f1": round(f1[index].item(), 4),
                    }
                    for index, name in enumerate(names)
                },
            }
    return {"rouge": results, "bertscore": bertscore}
