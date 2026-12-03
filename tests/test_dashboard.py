from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_dashboard_all_pages_render_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Initial dashboard load failed: {at.exception}"

    options = list(at.sidebar.radio[0].options)
    assert len(options) == 10

    # Load bundled sample binary via Page 2 button
    at.sidebar.radio[0].set_value("2. Binary Upload").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["static_result"] is not None

    for page_name in options:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception rendering {page_name}: {at.exception}"


def test_dashboard_ember_sample_classification_and_shap():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.sidebar.radio[0].set_value("6. ML Classification").run()
    assert not at.exception

    # Switch to EMBER-2018 PE Test Sample mode
    at.radio[0].set_value("Held-Out EMBER-2018 PE Test Sample").run()
    assert not at.exception
    assert "ember_sample_explanation" in at.session_state

    at.sidebar.radio[0].set_value("8. SHAP Explainability").run()
    assert not at.exception
