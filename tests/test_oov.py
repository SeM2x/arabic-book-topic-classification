from src.oov import coverage_rate, oov_rates, raw_tokens, normalised_tokens
from src.preprocessing import word_tokens
from src.representations import make_representation


def test_oov_progressive_improvement_from_normalisation_and_clitics():
    train = ["المكتبات القديمة"]
    test = ["وبالمكتبات القديمه"]
    rates = oov_rates(train, test)
    assert rates["raw_oov_rate"] == 1.0
    assert rates["normalised_oov_rate"] == 0.5
    assert rates["oov_rate"] == 0.0
    assert rates["oov_tokens"] == 0


def test_oov_rates_columns_and_token_counts():
    train = ["السياسة الدولية"]
    test = ["السياسة الدولية والعلاقات"]
    rates = oov_rates(train, test)
    for key in [
        "raw_oov_rate",
        "normalised_oov_rate",
        "oov_rate",
        "oov_tokens",
        "total_tokens",
        "train_word_vocab_size",
    ]:
        assert key in rates
    assert rates["oov_tokens"] >= 1
    assert rates["total_tokens"] == len(word_tokens(test[0]))
    assert raw_tokens("(إلى، 2020)") == ["إلى"]
    assert normalised_tokens("إلى المدرسة") == ["الي", "المدرسه"]


def test_coverage_bow_vs_char_ngram_for_unseen_clitic():
    train = ["المكتبات الحديثة"] * 3
    # "الحديثات" is an unseen inflected form that shares character n-grams
    # with "الحديثة" but is a different canonical word.
    test = ["المكتبات الحديثات"]
    bow = make_representation("bow", {"min_df": 1}).fit(train)
    char_only = make_representation("hybrid_oov", {"mode": "char_only", "min_df": 1, "char_ngram": (3, 5)}).fit(train)
    assert coverage_rate(bow, test) == 0.5
    assert coverage_rate(char_only, test) > coverage_rate(bow, test)
