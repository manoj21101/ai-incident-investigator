from pathlib import Path

from .eval_schema import EvalQuestion


def load_corpus(corpus_dir: Path) -> dict[str, str]:
    docs = {
        p.stem: p.read_text(encoding="utf-8")
        for p in sorted(Path(corpus_dir).glob("*.md"))
    }
    if not docs:
        raise ValueError(f"no .md documents found in {corpus_dir}")
    return docs


def load_eval(path: Path) -> list[EvalQuestion]:
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            questions.append(EvalQuestion.model_validate_json(line))
    return questions


def validate_eval(questions: list[EvalQuestion], docs: dict[str, str]) -> None:
    problems = []
    seen = set()
    for q in questions:
        if q.id in seen:
            problems.append(f"duplicate question id: {q.id}")
        seen.add(q.id)
        for doc_id in q.gold_doc_ids:
            if doc_id not in docs:
                problems.append(f"{q.id}: unknown gold doc '{doc_id}'")
    if problems:
        raise ValueError("; ".join(problems))
