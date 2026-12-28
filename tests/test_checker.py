"""The fact checker on made-up data and with a tiny network, so nothing has to be downloaded."""
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import BertConfig, BertModel, BertTokenizerFast

import compare_trainings
import evaluate_checker
import train_checker
from searchforge.api import create_app
from searchforge.claims import NO_PROOF, REFUTED, SUPPORTED, Claim, Row, clean_fever, scifact_row, tidy
from searchforge.data import folds_of, near_copies
from searchforge.engine import SearchEngine
from searchforge.neural import save_lora
from searchforge.verdict import HEADS, LIMIT, Checker, Reader, batches, decide, judge, proof_sentences, split_sentences

WORDS = "[PAD] [UNK] [CLS] [SEP] [MASK] cats dogs sleep eat a lot never always . title moon is red blue".split()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A BERT with two small layers and 19 words, saved like a downloaded model."""
    folder = tmp_path_factory.mktemp("tiny")
    (folder / "vocab.txt").write_text("\n".join(WORDS))
    BertTokenizerFast(str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(1)
    BertModel(BertConfig(vocab_size=len(WORDS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)).save_pretrained(folder)
    return str(folder)


def test_parser_marks_become_normal_text():
    assert tidy("Ann -LRB- born May 22 , 1986 -RRB- is `` great '' , is n't she ?") == 'Ann (born May 22, 1986) is "great", isn\'t she?'


def test_cleaning_drops_what_would_teach_something_wrong():
    line = lambda claim, label, *proof: {"claim": claim, "label": label, "evidence": [list(p) for p in proof]}
    a, b, c = (("Ann", str(i), s) for i, s in enumerate(("Ann was born in Rome in 1950 .", "She paints large pictures .", "Her brother owns a small farm .")))
    raw = [line("Ann was born in Rome.", "SUPPORTS", a), line("Ann was born in Rome!", "SUPPORTS", a),    # the same claim twice
           line("Ann is a farmer.", "SUPPORTS", c), line("Ann is a farmer.", "REFUTES", b),                  # two opposite labels
           line("Ann paints in Rome.", "SUPPORTS", a, ("Rome", "0", "Rome is a city in Italy .")),          # needs two pages
           line("Ann sings well.", "NOT ENOUGH INFO", b), line("Ann paints.", "SUPPORTS", b), line("Ann is old now.", "REFUTES", ("Ann", "9", ""))]
    rows, audit = clean_fever(raw, without_proof=1)
    assert {r.claim for r in rows} == {"Ann was born in Rome!", "Ann sings well."}
    assert audit["claims with more than one label"] == audit["proof from several pages"] == audit["same claim and proof again"] == 1
    born = [r for r in rows if "born" in r.claim]
    assert [r.label for r in born] == [SUPPORTED, NO_PROOF]  # once with the proof and once without it
    assert [born[0].sentences[i] for i in born[0].proof] == ["Ann was born in Rome in 1950."]
    assert born[1].sentences and not born[1].proof and not any("born" in s for s in born[1].sentences)
    assert len({r.held_out for r in rows}) == 1  # one page is never on both sides


def test_no_claim_has_a_twin_on_the_other_side():
    test = ["Vitamin D deficiency causes weak bones in old people."]
    assert near_copies(["vitamin d deficiency causes weak bones in OLD people", "Vitamin D deficiency causes weak bones in young people.", "Smoking causes lung cancer."], test) == {0, 1}
    claims = ["Smoking causes lung cancer in men.", "Smoking causes lung cancer in women.", "Tea is healthy.", "Coffee is bad.", "Milk is white."]
    where = folds_of(claims, [{"1"}, {"2"}, {"3"}, {"3"}, {"4"}], folds=3)  # the first two share words, the next two a paper
    assert where[0] == where[1] and where[2] == where[3] and len({where[0], where[2], where[4]}) == 3


def test_official_measures_by_hand():
    claims = [Claim("a", "", ("1", "2"), SUPPORTED, {"1": [frozenset({0, 1}), frozenset({3})]}), Claim("b", "", ("3",), REFUTED, {"3": [frozenset({0})]})]
    yes, no, nothing = np.array([.9, .05, .05]), np.array([.05, .9, .05]), np.array([.05, .05, .9])
    marks = lambda *named: np.array([.9 if i in named else .1 for i in range(4)])
    # claim a: right paper, half of one proof and all of the other, and a false alarm. Claim b: the right sentence with the wrong verdict
    said = {("a", "1"): (yes, marks(0, 3)), ("a", "2"): (no, marks(2)), ("b", "3"): (yes, marks(0)), ("b", "4"): (nothing, marks())}
    limits = type("", (), {"limit": .5, "mark_limit": .5})
    got = evaluate_checker.official(claims, {"a": ["1", "2"], "b": ["3", "4"]}, said, limits)
    parts = {name: (round(r["precision"] * 3 if "papers" in name else r["precision"] * 4), round(r["recall"] * (2 if "papers" in name else 4))) for name, r in got.items()}
    assert parts == {"papers, verdict": (1, 1), "papers, verdict and proof": (1, 1), "sentences, proof": (2, 2), "sentences, proof and verdict": (1, 1)}


def test_a_paper_without_proof_is_no_proof_even_if_another_one_refutes():
    claim = Claim("1", "Cats sleep.", ("x", "y"), REFUTED, {"x": [frozenset({1}), frozenset({2, 3})]})
    papers = {"x": ("t", ("a", "b", "c", "d")), "y": ("t", ("a",))}
    assert (scifact_row(claim, "x", papers).label, scifact_row(claim, "x", papers).proof) == (REFUTED, {1, 2, 3})
    assert (scifact_row(claim, "y", papers).label, scifact_row(claim, "y", papers).proof) == (NO_PROOF, frozenset())


def test_long_papers_are_split_and_no_sentence_is_lost(tiny):
    reader = Reader(tiny)
    sentences = ["cats sleep a lot ."] * 200 + ["dogs " * 900] + ["moon is red ."]
    windows = reader.windows("cats " * 300, "title " * 100, sentences)
    assert len(windows) > 2 and all(len(w.ids) <= LIMIT for w in windows)
    assert [n for w in windows for n in w.sentences] == list(range(len(sentences)))
    assert all(w.ids[end - 1] == reader.tok.sep_token_id for w in windows for _, end in w.spans)
    assert [w.ids[a:b] for w in windows for a, b in w.spans][-1] == reader.pieces("moon is red .", LIMIT)
    assert sorted(i for part in batches(windows, 1024) for i in part) == list(range(len(windows)))
    assert batches([], 10) == [] and len(reader.windows("cats", "title", [])) == 1


def test_the_paper_with_the_clearest_proof_decides():
    unsure, no, yes = [0.3, 0.1, 0.6], [0.05, 0.9, 0.05], [0.8, 0.0, 0.2]
    assert decide([unsure, no, yes], 0.5) == (REFUTED, 1) and decide([unsure, yes], 0.5) == (SUPPORTED, 1)
    assert decide([unsure], 0.5) == (NO_PROOF, None) and decide([], 0.5) == (NO_PROOF, None)
    assert proof_sentences(np.array([0.1, 0.9, 0.7, 0.8, 0.95]), 0.5) == [4, 1, 3] and proof_sentences(np.array([0.1, 0.2]), 0.5) == [1]


def test_sentences():
    assert split_sentences("It rose by 1.5 points. The rest fell! Why?  (Nobody knows.) ") == ["It rose by 1.5 points.", "The rest fell!", "Why?", "(Nobody knows.)"]


def test_every_sentence_gets_the_mean_of_its_own_words(tiny):
    net, reader = train_checker.new_net(tiny, "cpu")
    net.eval()
    windows = reader.windows("cats sleep", "title", ["dogs eat a lot .", "moon is red ."]) + reader.windows("cats", "title", []) + reader.windows("cats", "title", ["dogs sleep ."])
    _, together = net(windows)
    alone = [net([w])[1] for w in windows]
    assert [len(a) for a in alone] == [2, 0, 1] and torch.allclose(together, torch.cat(alone), atol=1e-5)
    ids = torch.tensor([windows[0].ids])
    kinds = (torch.arange(ids.shape[1]) >= windows[0].claim_length).long()[None]
    hidden = net.body(input_ids=ids, token_type_ids=kinds).last_hidden_state[0]
    assert torch.allclose(alone[0], torch.stack([net.mark(hidden[a:b].mean(0))[0] for a, b in windows[0].spans]), atol=1e-5)
    assert train_checker.shared_words("Cats sleep a lot.", ["Dogs eat.", "Cats always sleep.", "The moon is red."]).tolist() == [0, 2, 0]


def test_scores_by_hand():
    s = train_checker.scores([0, 0, 1, 2], [0, 1, 1, 2])
    assert s["right"] == 0.75 and s["f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3) and s["refuted_f1"] == pytest.approx(2 / 3)
    # two of three proof sentences named, and one that is none
    assert train_checker.sentence_f1([(frozenset({0, 1}), np.array([.9, .1, .8])), (frozenset({1}), np.array([.1, .6]))], .5) == pytest.approx(2 * 2 / (3 + 3))


def test_the_folds_run_from_start_to_end(tiny, monkeypatch):
    monkeypatch.setattr(train_checker, "SCIFACT_EPOCHS", 2)
    papers = {str(i): ("title", ("cats sleep a lot .", "moon is red ." if i % 2 else "moon is blue .", "dogs eat .")) for i in range(10)}
    claims = [Claim(str(i), "moon is red", (str(i),), (NO_PROOF, SUPPORTED, REFUTED)[i % 3], {} if i % 3 == 0 else {str(i): [frozenset({1})]}, i % 5) for i in range(10)]
    found = {c.id: [c.id, str((int(c.id) + 1) % 10)] for c in claims}
    net, reader = train_checker.new_net(tiny, "cpu")
    before = train_checker.state(net)
    answers, out = train_checker.cross_validate(net, reader, claims, papers, found)
    assert len(answers) == 3 and all(a.keys() == {c.id for c in claims} for a in answers) and out["epochs"] in (1, 2)
    assert np.array(out["table"]).sum(1).tolist() == [3, 3, 4] and out["sentence_f1 by shared words"] == pytest.approx(2 * 6 / (6 + 18))
    assert set(out["settings chosen on the other parts"]) == {"right", "f1", "refuted_f1"}
    assert all(torch.equal(before[n], p) for n, p in train_checker.state(net).items())  # the final model starts without having seen a claim


def test_a_better_training_wins_the_comparison_and_an_equal_one_does_not():
    claims = [Claim(i, "moon is red", (i,), (NO_PROOF, SUPPORTED, REFUTED)[i % 3], {} if i % 3 == 0 else {i: [frozenset({1})]}, i % 5) for i in range(30)]
    right = {c.id: {c.id: (np.eye(3)[c.verdict] * .8 + .1, np.array([.1, .9]))} for c in claims}
    wrong = {c.id: {c.id: (np.eye(3)[(c.verdict + 1) % 3] * .8 + .1, np.array([.9, .1]))} for c in claims}
    out = compare_trainings.compare(claims, {"a": [right, right], "same": [right, right], "b": [wrong, wrong]}, draws=50)
    assert out["a"]["f1"]["value"] == out["a"]["sentence_f1"]["value"] == 1 and out["same"]["f1"]["ci95"] == [0, 0]
    assert out["b"]["f1"]["ci95"][0] > 0 and out["b"]["sentence_f1"]["first is better by"] == pytest.approx(1 - 2 / 3)  # the best it can do is to mark both sentences


def test_sentences_of_papers_without_proof_do_not_teach_the_marks(tiny):
    grown = []
    for rows in ([Row("cats", "title", ("dogs sleep .", "moon is red ."), frozenset(), NO_PROOF)], [Row("cats", "title", ("dogs sleep .", "moon is red ."), frozenset({1}), SUPPORTED)]):
        net, reader = train_checker.new_net(tiny, "cpu")
        before = net.mark.bias.item()
        train_checker.fit(net, reader, [rows], 1e-2, lambda number: False, seed=0)
        grown.append(abs(net.mark.bias.item() - before) > 1e-3)
    assert grown == [False, True]


def test_it_learns_a_rule_and_gives_the_same_answers_after_saving(tiny, tmp_path):
    """The moon sentence is the proof: red supports, blue refutes, without it there is no proof."""
    other = ["cats sleep a lot .", "dogs eat a lot .", "cats never eat .", "dogs always sleep ."]
    rows = []
    for i in range(240):
        rest = [other[(i + j) % 4] for j in range(i % 3 + 1)]
        label, place = i % 3, i % (len(rest) + 1)
        if label != NO_PROOF:
            rest.insert(place, "moon is red ." if label == SUPPORTED else "moon is blue .")
        rows.append(Row("moon is red", "title", tuple(rest), frozenset({place}) if label != NO_PROOF else frozenset(), label))
    net, reader = train_checker.new_net(tiny, "cpu")
    frozen = net.body.encoder.layer[0].attention.self.query.base.weight.clone()
    epochs = []
    train_checker.fit(net, reader, [rows] * 72, 3e-3, epochs.append, seed=0, tokens=400)  # 1e-2 learned it with 1 random start of 8
    assert epochs == list(range(72)) and torch.equal(frozen, net.body.encoder.layer[0].attention.self.query.base.weight)
    pairs = [(r.claim, r.title, r.sentences) for r in rows]
    found = judge(net, reader, pairs)
    assert np.mean([c.argmax() == r.label for r, (c, _) in zip(rows, found)]) > 0.95
    assert np.mean([int(m.argmax()) in r.proof for r, (_, m) in zip(rows, found) if r.proof]) > 0.95

    save_lora(net.body, tmp_path / "c.npz", base=tiny, limit=0.5, mark_limit=0.5, **{n: net.get_parameter(n).detach().numpy() for n in HEADS})
    checker = Checker(tmp_path / "c.npz")
    again = judge(checker.net, checker.reader, pairs)
    assert max(np.abs(a[0] - b[0]).max() for a, b in zip(found, again)) < 0.02
    nothing, blue = (next(r for r in rows if r.label == v) for v in (NO_PROOF, REFUTED))
    verdict, by_paper = checker.check("moon is red", [("title", nothing.sentences), ("title", blue.sentences)])
    assert verdict == by_paper[1][0] == REFUTED and by_paper[0][2] == [] and set(by_paper[1][2]) == blue.proof
    assert checker.check("moon is red", []) == (NO_PROOF, [])

    db = SearchEngine(tmp_path / "db", lambda texts: np.ones((len(texts), 4), np.float32) / 2)
    assert TestClient(create_app(db)).post("/check", json={"claim": "moon is red"}).status_code == 501
    client = TestClient(create_app(db, checker))
    assert client.post("/check", json={"claim": "moon is red"}).json() == {"claim": "moon is red", "verdict": "no proof", "papers": []}
    capital = lambda sentences: " ".join(s[0].upper() + s[1:-2] + "." for s in sentences)  # as people write
    db.upsert([{"id": "n", "text": "title. " + capital(nothing.sentences), "meta": {"title": "title"}}, {"id": "b", "text": capital(blue.sentences), "meta": {"title": "title"}}])
    assert client.post("/check", json={"claim": "?"}).status_code == client.post("/check", json={"claim": "moon is red " * 60}).status_code == 422
    answer = client.post("/check", json={"claim": "moon is red"}).json()
    first = answer["papers"][0]
    assert answer["verdict"] == first["verdict"] == "refuted" and [p["id"] for p in answer["papers"]] == ["b", "n"]
    assert [first["sentences"][i] for i in first["proof"]] == ["Moon is blue."] and answer["papers"][1]["proof"] == []
    db.close()
