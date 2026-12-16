from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "streamlit_app.py"
RESULTS_READY = (ROOT / "results" / "metrics_summary.csv").exists()
MODEL_READY = (ROOT / "app" / "model.joblib").exists()

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

POLITICS_SAMPLE = (
    "تتناول هذه الدراسة السياسة الخارجية للدول الكبرى وتوازن القوى في النظام الدولي، "
    "وتحليل العلاقات الدبلوماسية والتحالفات والمعاهدات الدولية. كما تناقش دور المؤسسات "
    "السياسية والبرلمان والحكومات في صناعة القرار العام، وأثر الانتخابات والرأي العام "
    "في الشرعية السياسية وحقوق المواطنين."
)


def test_corpus_page_renders():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    assert not app.exception
    metric_labels = [metric.label for metric in app.metric]
    assert "Valid books" in metric_labels
    assert "Total words" in metric_labels
    valid = next(m for m in app.metric if m.label == "Valid books")
    assert int(valid.value) >= 50


@pytest.mark.skipif(not RESULTS_READY, reason="experiment results not generated yet")
def test_results_page_renders():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.radio[0].set_value("📊 Results dashboard").run()
    assert not app.exception
    metric_labels = [metric.label for metric in app.metric]
    assert "Best macro-F1" in metric_labels
    assert "Best classifier" in metric_labels


@pytest.mark.skipif(not MODEL_READY, reason="demo model not trained yet")
def test_try_text_page_renders_and_predicts():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.radio[0].set_value("✍️ Try a text").run()
    assert not app.exception
    app.text_area[0].input(POLITICS_SAMPLE)
    button = next(b for b in app.button if b.label == "Classify text")
    button.click().run()
    assert not app.exception
    assert any("Predicted category" in markdown.value for markdown in app.markdown)


@pytest.mark.skipif(not MODEL_READY, reason="demo model not trained yet")
def test_try_text_empty_input_is_handled():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.radio[0].set_value("✍️ Try a text").run()
    app.text_area[0].input("")
    button = next(b for b in app.button if b.label == "Classify text")
    button.click().run()
    assert not app.exception
    assert any("enter some Arabic text" in warning.value for warning in app.warning)
