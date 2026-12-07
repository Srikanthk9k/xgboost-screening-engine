import json

from screener.data.generate import LOGIC_USER, generate, run
from screener.data.io import load_pairs, split_pairs

PAIR_FIELDS = {"left", "right", "judgement", "left_cluster", "right_cluster", "user", "created_at"}


def test_generate_is_deterministic():
    a_sources, a_pairs = generate(n_entities=50, seed=1)
    b_sources, b_pairs = generate(n_entities=50, seed=1)
    assert [s.to_dict() for s in a_sources] == [s.to_dict() for s in b_sources]
    assert a_pairs == b_pairs


def test_pairs_follow_matcher_training_format():
    _, pairs = generate(n_entities=80, seed=2)
    assert pairs
    for row in pairs:
        assert PAIR_FIELDS <= set(row)
        assert row["judgement"] in {"positive", "negative", "unsure"}
        if row["judgement"] == "positive":
            assert row["left_cluster"] == row["right_cluster"]
    assert any(row["user"] == LOGIC_USER for row in pairs)


def test_run_writes_files(tmp_path):
    counts = run(tmp_path, n_entities=40, seed=3)
    assert (tmp_path / "sources.jsonl").exists()
    assert json.loads((tmp_path / "summary.json").read_text()) == counts


def test_load_pairs_labels(tmp_path):
    run(tmp_path, n_entities=60, seed=4)
    df = load_pairs(tmp_path / "pairs.jsonl")
    assert set(df["label"].unique()) <= {0, 1}
    assert (df.loc[df["judgement"] == "positive", "label"] == 1).all()


def test_split_has_no_cluster_leakage(tmp_path):
    """No real-world entity may have evidence on both sides of the split.

    See "Identity rules" in opensanctions/contrib/matcher_training/DATA.md.
    """
    run(tmp_path, n_entities=200, seed=5)
    df = load_pairs(tmp_path / "pairs.jsonl")
    train, test = split_pairs(df, test_size=0.25, seed=5)
    train_clusters = set(train["left_cluster"]) | set(train["right_cluster"])
    test_clusters = set(test["left_cluster"]) | set(test["right_cluster"])
    assert not train_clusters & test_clusters
    assert len(test) > 0.1 * len(df)
