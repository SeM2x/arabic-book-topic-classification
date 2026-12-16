from src.preprocessing import (
    normalize_arabic,
    preprocess_for_chars,
    preprocess_for_words,
    strip_clitics,
    tokenize,
    word_tokens,
)


def test_normalize_removes_diacritics_and_tatweel():
    assert normalize_arabic("كِتَابٌ") == "كتاب"
    assert normalize_arabic("كتـــاب") == "كتاب"


def test_normalize_unifies_orthographic_variants():
    assert normalize_arabic("إلى") == "الي"
    assert normalize_arabic("الى") == "الي"
    assert normalize_arabic("مكتبة") == "مكتبه"
    assert normalize_arabic("مكتبه") == "مكتبه"


def test_normalize_keeps_only_arabic_letters_and_single_spaces():
    text = normalize_arabic("  (تاريخ، 2020)  Hello\r\n  مصر!  ")
    assert text == "تاريخ مصر"
    assert "  " not in text
    assert all("\u0600" <= ch <= "\u06FF" or ch == " " for ch in text)


def test_normalize_is_idempotent():
    sample = "إلى المَدْرَسَةِ الجَديدَةِ، يا صديقي!"
    once = normalize_arabic(sample)
    assert normalize_arabic(once) == once


def test_empty_inputs_do_not_crash():
    assert normalize_arabic("") == ""
    assert tokenize("   \n\t") == []
    assert preprocess_for_words("") == ""
    assert preprocess_for_chars("") == ""


def test_clitic_stripping_respects_min_length():
    assert strip_clitics("و") == "و"
    assert strip_clitics("لا") == "لا"
    assert strip_clitics("لم") == "لم"
    assert strip_clitics("وبالمكتبات") == "مكتبات"
    assert strip_clitics(normalize_arabic("والسياسة")) == "سياسه"
    assert strip_clitics("كتاب") == "كتاب"
    assert strip_clitics("كلمات") == "كلمات"
    assert strip_clitics("برنامج") == "برنامج"
    assert strip_clitics("بمكتبات") == "مكتبات"
    assert strip_clitics("للمكتبات") == "مكتبات"
    assert strip_clitics(normalize_arabic("بالمكتبة")) == "مكتبه"


def test_word_and_char_views():
    text = "وبالمكتبات العربية!"
    assert preprocess_for_chars(text) == "وبالمكتبات العربيه"
    assert preprocess_for_words(text) == "مكتبات عربيه"
    assert word_tokens(text) == ["مكتبات", "عربيه"]
    assert len(tokenize("تاريخ مصر الحديث")) == 3


def test_preprocessing_example_documented_in_report():
    raw = "إلى المَدْرَسَةِ الجَديدَةِ، يا صديقي!"
    assert normalize_arabic(raw) == "الي المدرسه الجديده يا صديقي"
