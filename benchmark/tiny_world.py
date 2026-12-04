"""A small synthetic world (6 documents, 9 questions) used by tests and quick demos.
It uses the fast HashingEmbedder, so no model download is needed."""

from target_app.embedder import HashingEmbedder
from target_app.eval_schema import EvalQuestion

from .faults import World, make_world

NAMES = ["zebra", "otter", "falcon", "maple", "cobalt", "quartz"]
DOCS = {
    n: f"{n.capitalize()} service limit: {n} requests are capped per minute "
    f"and {n} clients must wait before retrying."
    for n in NAMES
}


def _q(qid: str, text: str, gold: list[str]) -> EvalQuestion:
    return EvalQuestion(id=qid, question=text, gold_doc_ids=gold, gold_answer="x",
                        kind="single_fact")


QUESTIONS = [_q(f"s{i}", f"What caps {n} requests per minute?", [n]) for i, n in enumerate(NAMES)]
QUESTIONS += [
    _q("p1", "Compare the zebra and otter limits.", ["zebra", "otter"]),
    _q("p2", "Compare the falcon and maple limits.", ["falcon", "maple"]),
    _q("p3", "Compare the cobalt and quartz limits.", ["cobalt", "quartz"]),
]


def tiny_world() -> World:
    return make_world(DOCS, QUESTIONS, HashingEmbedder(), HashingEmbedder(salt="other"),
                      make_wrong=lambda salt: HashingEmbedder(salt=salt))
