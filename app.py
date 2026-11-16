import re

import groq
import streamlit as st

from agent import FALLBACK_REPLY, initial_messages, run_turn
from exam_tools import ExamSession

st.set_page_config(page_title="AI Examiner — Математика", page_icon="📐")


def esc(text: str) -> str:
    """Екранує символи markdown, щоб 2*3, x_1 чи $ не ламали відображення."""
    return re.sub(r"([\\`*_$~#])", r"\\\1", text)


if "api_key" not in st.session_state:
    st.title("📐 AI Examiner")
    st.subheader("Іспит зі шкільної математики")
    st.write("Щоб почати, введіть ваш Groq API key. Ключ зберігається лише "
             "в пам'яті поточної сесії.")

    with st.form("key_form"):
        key = st.text_input("Groq API key", type="password", placeholder="gsk_...")
        submitted = st.form_submit_button("Почати іспит", type="primary")

    if submitted:
        key = key.strip()
        if not key:
            st.error("Введіть API key.")
        else:
            try:
                with st.spinner("Перевіряю ключ…"):
                    groq.Groq(api_key=key).models.list()
                st.session_state.api_key = key
                st.rerun()
            except groq.AuthenticationError:
                st.error("Невірний API key. Перевірте ключ і спробуйте ще раз.")
            except groq.APIError as e:
                st.error(f"Не вдалося перевірити ключ: {e}")
    st.stop()

api_key = st.session_state.api_key

st.title("📐 AI Examiner: іспит зі шкільної математики")
st.caption("LLM-агент проводить усний іспит у форматі діалогу: питає ім'я та email, "
           "перевіряє учня в базі, обирає теми, ставить задачі та виставляє оцінку 0–10.")

with st.sidebar:
    if st.button("Почати заново"):
        st.session_state.clear()
        st.session_state.api_key = api_key
        st.rerun()
    if st.button("Змінити API key"):
        st.session_state.clear()
        st.rerun()

if "chat" not in st.session_state:
    st.session_state.chat = [("assistant",
        "Привіт! Я AI-екзаменатор зі шкільної математики. Назвіть, будь ласка, ваше ім'я та email.")]
    st.session_state.api_messages = initial_messages()
    st.session_state.session = ExamSession()

for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(esc(text))

if st.session_state.session.finished:
    st.success("Іспит завершено, результат записано. Натисніть «Почати заново», щоб пройти ще раз.")
    st.stop()

if prompt := st.chat_input("Ваша відповідь…"):
    st.session_state.chat.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(esc(prompt))
    st.session_state.api_messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Думаю…"):
            try:
                texts = run_turn(groq.Groq(api_key=api_key),
                                 st.session_state.api_messages,
                                 st.session_state.session)
            except groq.AuthenticationError:
                st.error("Невірний API key. Натисніть «Змінити API key» у бічній панелі.")
                st.stop()
            except groq.RateLimitError:
                st.error("Ліміт запитів Groq вичерпано. Зачекайте хвилину й спробуйте ще раз.")
                st.stop()
            except groq.APIError as e:
                st.error(f"Помилка API: {e}")
                st.stop()
        for t in texts:
            st.markdown(esc(t))
            if t != FALLBACK_REPLY:
                st.session_state.chat.append(("assistant", t))

    if st.session_state.session.finished:
        st.rerun()