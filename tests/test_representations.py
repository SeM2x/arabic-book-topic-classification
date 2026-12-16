import numpy as np
from scipy import sparse
from sklearn.exceptions import NotFittedError

from src.oov import coverage_rate, oov_rates
from src.representations import make_representation

TOY_TEXTS = [
    "السياسة الدولية والعلاقات الدبلوماسية بين الدول والحكومات والبرلمان",
    "السياسة العامة وحقوق المواطنين والدستور والقوانين الانتخابية",
    "السياسة الخارجية والتحالفات والمعاهدات الدولية والسلام",
    "السياسة الاقتصادية والتنمية والميزانية العامة والضرائب",
    "إدارة الأعمال والتخطيط الاستراتيجي والقيادة واتخاذ القرارات",
    "إدارة الموارد البشرية والتسويق والمبيعات وخدمة العملاء",
    "إدارة المشاريع والميزانيات والجداول الزمنية وفرق العمل",
    "ريادة الأعمال والشركات الناشئة والابتكار ونماذج العمل",
    "التمويل والاستثمار والأسواق المالية والمحاسبة والتكاليف",
    "القيادة الإدارية والتنظيم والرقابة وتقييم الأداء المؤسسي",
]
TRAIN = TOY_TEXTS[:8]
TEST = TOY_TEXTS[8:]


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def test_bow_shape_and_values():
    rep = make_representation("bow", {"min_df": 1, "max_features": 1000})
    x = rep.fit_transform(TRAIN)
    x_test = rep.transform(TEST)
    assert x.shape[0] == len(TRAIN) and x_test.shape[0] == len(TEST)
    assert x_test.nnz > 0
    assert np.isfinite(_dense(x)).all()
    assert x.dtype.kind in "iu"


def test_tfidf_rows_are_l2_normalised():
    rep = make_representation("tfidf", {"min_df": 1, "max_features": 1000})
    x = rep.fit_transform(TRAIN)
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert np.isfinite(_dense(x)).all()


def test_unseen_word_is_not_in_bow_or_tfidf_vocabulary():
    train = ["السياسة الدولية والعلاقات الدبلوماسية"] * 2
    test = ["السياسة الخارجية والمصطلحالجديدغيرالمعروف"]
    for name in ("bow", "tfidf"):
        rep = make_representation(name, {"min_df": 1})
        rep.fit(train)
        assert "المصطلحالجديدغيرالمعروف" not in rep.vec_.vocabulary_
        assert rep.transform(test).shape[0] == 1


def test_word2vec_shape_norm_and_determinism():
    params = {"vector_size": 20, "min_count": 1, "epochs": 3, "window": 3, "chunk_tokens": 6}
    rep1 = make_representation("word2vec", params)
    x1 = rep1.fit_transform(TRAIN)
    rep2 = make_representation("word2vec", params)
    x2 = rep2.fit_transform(TRAIN)
    xt = rep1.transform(TEST)
    assert x1.shape == (len(TRAIN), 20)
    assert xt.shape == (len(TEST), 20)
    assert np.isfinite(x1).all() and np.isfinite(xt).all()
    norms = np.linalg.norm(xt, axis=1)
    assert np.all((np.isclose(norms, 0.0)) | (np.isclose(norms, 1.0, atol=1e-5)))
    assert np.allclose(x1, x2, atol=1e-6)


def test_hybrid_modes_and_feature_blocks():
    full = make_representation("hybrid_oov", {"min_df": 1, "max_features_word": 500, "max_features_char": 1000})
    x = full.fit_transform(TRAIN)
    xt = full.transform(TEST)
    assert sparse.issparse(x) and x.shape[0] == len(TRAIN) and xt.shape[0] == len(TEST)
    assert np.isfinite(xt.data).all() and xt.nnz > 0
    assert xt.shape[1] == x.shape[1]
    assert xt.shape[1] == x.shape[1]

    word_only = make_representation("hybrid_oov", {"mode": "word_only", "min_df": 1})
    char_only = make_representation("hybrid_oov", {"mode": "char_only", "min_df": 1})
    xw = word_only.fit_transform(TRAIN)
    xc = char_only.fit_transform(TRAIN)
    assert xw.shape[1] == len(word_only.word_vec_.vocabulary_)
    assert xc.shape[1] == len(char_only.char_vec_.vocabulary_)
    assert not hasattr(word_only, "char_vec_")
    assert not hasattr(char_only, "word_vec_")


def test_hybrid_covers_unseen_word_with_character_ngrams():
    train = ["السياسة الدولية والعلاقات الدبلوماسية"] * 2
    test = ["السياسة الدولية والعلاقةالدبلوماسيهالجديدة"]
    rep = make_representation(
        "hybrid_oov",
        {"min_df": 1, "char_ngram": (3, 5), "word_ngram": (1, 1), "alpha": 0.5},
    )
    rep.fit(train)
    # The long unseen token has many known Arabic character n-grams.
    assert coverage_rate(rep, test) > 0.5
    rates = oov_rates(train, test)
    assert "raw_oov_rate" in rates and "normalised_oov_rate" in rates and "oov_rate" in rates


def test_unfitted_transform_raises():
    rep = make_representation("tfidf")
    try:
        rep.transform(TEST)
    except NotFittedError:
        pass
    else:
        raise AssertionError("transform before fit should raise NotFittedError")
