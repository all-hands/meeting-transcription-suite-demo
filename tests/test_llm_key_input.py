from __future__ import annotations

from streamlit.testing.v1 import AppTest

SECRET = "OPERATOR-ENV-SECRET"


def _app():
    import streamlit as st
    from widgets import key_input
    got = key_input("Groq API Key", "GROQ_API_KEY", "groq_api_key",
                    "groq_key_input")
    st.markdown("resolved-ok" if got else "resolved-empty")


def _run(**session):
    at = AppTest.from_function(_app, default_timeout=30)
    for k, v in session.items():
        at.session_state[k] = v
    return at.run()


def test_env_key_is_not_put_into_the_widget(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    at = _run()
    assert not at.exception
    ti = at.text_input[0]
    assert SECRET not in str(ti.proto)
    assert ti.value == ""
    assert any("GROQ_API_KEY" in c.value and "override" in c.value
               for c in at.caption)
    assert at.markdown[0].value == "resolved-ok"
    assert SECRET not in str([m.proto for m in at.markdown])


def test_session_key_seeds_the_field_and_hides_the_caption(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    at = _run(groq_api_key="typed-by-this-user")
    assert at.text_input[0].value == "typed-by-this-user"
    assert not any("GROQ_API_KEY" in c.value for c in at.caption)


def test_no_env_no_session_is_empty(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = _run()
    assert at.markdown[0].value == "resolved-empty"
    assert not at.caption


def test_resolvers_keep_session_then_env_order(monkeypatch):
    import streamlit as st
    import llm_widgets

    monkeypatch.setenv("GROQ_API_KEY", "env-groq")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-anth")
    try:
        st.session_state["groq_api_key"] = ""
        st.session_state["anthropic_api_key"] = ""
        assert llm_widgets.cloud_key("groq") == "env-groq"
        assert llm_widgets.provider_key("anthropic") == "env-anth"
        st.session_state["groq_api_key"] = "sess-groq"
        st.session_state["anthropic_api_key"] = "sess-anth"
        assert llm_widgets.cloud_key("groq") == "sess-groq"
        assert llm_widgets.provider_key("anthropic") == "sess-anth"
    finally:
        st.session_state.pop("groq_api_key", None)
        st.session_state.pop("anthropic_api_key", None)
