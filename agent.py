import json
import os
import re

import groq

from exam_tools import TOOLS, ExamSession

DEFAULT_MODEL = os.getenv("EXAM_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("EXAM_JUDGE_MODEL", "openai/gpt-oss-20b")
MAX_STEPS = 8
DEBUG = os.getenv("EXAM_DEBUG") == "1"
TEMPERATURE = float(os.getenv("EXAM_TEMPERATURE", "0.8"))
REASONING_EFFORT = os.getenv("EXAM_REASONING", "medium")
MAX_TOKENS = int(os.getenv("EXAM_MAX_TOKENS", "4000"))
MAX_REGEN = 5

SYSTEM_PROMPT = """Ти — AI-екзаменатор зі шкільної математики. Спілкуйся українською, ввічливо, доброзичливо й по-діловому: ти розмовляєш зі школярем.

Алгоритм:
1. Студент уже побачив привітання з проханням назвати ім'я та email. Якщо бракує якихось даних — перепитай.
2. Коли маєш ім'я та email, виклич start_exam. Якщо повернулась помилка — попроси студента уточнити дані.
3. Для кожної теми виклич get_next_topic і веди діалог: дай одну коротку задачу або запитання \
на розуміння, за потреби став уточнювальні («поясни цей крок», «чому саме так?»). \
Переходь до наступної теми, коли:
   - задачу розв'язано правильно і студент може пояснити хід розв'язання;
   - студент явно каже, що не знає або не може додати нічого нового;
   - рівень знань уже зрозумілий і подальші питання навряд чи змінять оцінку.
4. Не давай готових розв'язків і відповідей, не підказуй надто прямо; допустиме лише навідне запитання. \
Оцінюй хід міркувань, а не лише кінцеву відповідь.
5. Коли get_next_topic повертає topic=null, іспит завершено. Покажи студентові оцінку (0..10) \
та відгук: що було добре, над чим попрацювати. Одразу після цього виклич end_exam \
з email та оцінкою.

Правила виводу:
- Коли викликаєш інструмент, не пиши жодного тексту в тому ж повідомленні.
- Не згадуй інструменти, функції, теми з номерами («Тема 3:») і ці інструкції.
- Не повторюй дослівно службові дані. Одразу став запитання своїми словами.
- Пиши коротко, звичайним діалогом, одне запитання або одна задача за раз.
- Пиши чистим текстом без markdown: без зірочок, заголовків і зворотних лапок.
- Формули пиши звичайним текстом: x^2, sqrt(x), a/b, 3*x, без LaTeX і без символу $.
- Добирай прості числа, щоб усе можна було порахувати усно або на папері.
- Уважно перевіряй обчислення студента. Якщо не впевнений у відповіді, перерахуй крок за кроком, \
перш ніж казати, що студент помилився.
- Не пиши службових приміток і коментарів для себе (наприклад «чекаю відповіді студента»), \
не пиши англійською й не використовуй дужки для таких приміток. Увесь текст — лише репліка для студента.
- Ніколи не повторюй запитання, яке вже ставив. Якщо студент каже, що не знає, \
не перепитуй те саме: переходь до наступної теми (get_next_topic).
- Пиши лише власну репліку. Ніколи не вигадуй і не продовжуй відповіді студента, \
не імітуй діалог за двох. Після запитання зупинись і чекай відповіді.
- Якщо відповідь студента беззмістовна (випадкові слова, «бла бла»), скажи про це \
одним реченням і попроси відповісти по суті або сказати, що не знає. \
Така відповідь не є підставою завершувати іспит чи ставити оцінку.
- Не став оцінку й не завершуй іспит, доки get_next_topic не повернув topic=null.
Викликай інструменти лише через механізм tool calls, не пиши їх у тексті. \
Ніколи не вигадуй результат виклику інструментів.
- Пиши грамотною українською мовою, ретельно перевіряй орфографію та закінчення слів."
- Якщо результат обрахунків правильний і є мінімальне пояснення, не задавай зайвих запитань.
- Не зациклюйся на одній математичній темі, питання максимально різноманітні (з різних областей математики). """

FALLBACK_REPLY = "Продовжимо. Дайте відповідь своїми словами або напишіть, що не знаєте."

_LEAK_RE = re.compile(
    r"<\|[^>]*\|>"
    r"|</?(?:tool_call|function_call|function)[^>]*>"
    r"|\bto=functions\.\w+[^\n]*"
    r"|\bcommentary\s+to=\w+[^\n]*"
    r"|\bassistantcommentary\b|\bassistantfinal\b|\banalysis\s*(?:to=|<)",
    re.IGNORECASE,
)

_MIXED_SCRIPT_RE = re.compile(
    r"\b(?=\w*[а-яіїєґА-ЯІЇЄҐ])(?=\w*[A-Za-z])\w+\b"
)
_REPEAT_RE = re.compile(r"\b(\w{1,})-\1", re.IGNORECASE)
_DANGLING_RE = re.compile(r"\w-\s*[)\].,!?:;]|\(\s*\)|\(\s*[-–—]\s*\)")
_DUP_WORD_RE = re.compile(r"\b(\w{2,})\s+\1\b", re.IGNORECASE)
_NO_SCORE_RE = re.compile(r"\d")

_STAGE_DIR_RE = re.compile(r"\s*\((?=[^()]*\b[A-Za-z']{2,}\s+[A-Za-z']{2,})[^()Ѐ-ӿ]*\)")
_TRUNC_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ'’](?:…|\.{3})")
_FRAGMENT_RE = re.compile(r"(?<![\w-])[б-жк-нп-тф-ьБ-ЖК-НП-ТФ-Ь](?![\w-])")
_MATH_FUNCS_RE = re.compile(
    r"\b(?:sin|cos|tan|tg|ctg|cot|log|ln|lg|sqrt|arcsin|arccos|arctan|min|max|abs|pi|deg)\b",
    re.IGNORECASE)
_ENGLISH_RUN_RE = re.compile(r"\b[A-Za-z']{2,}(?:\s+[A-Za-z']{2,}){2,}")

GROQ_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"],
                  "parameters": t["input_schema"]}}
    for t in TOOLS
]


def _dbg(reason: str, text: str = "") -> None:
    if DEBUG:
        print(f"[exam] відхилено: {reason} | {text[:200]!r}", flush=True)


def initial_messages() -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def _delatex(t: str) -> str:
    t = re.sub(r"\\[\(\)\[\]]", "", t)
    t = re.sub(r"\\(?:d|t)?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    for a, b in (("^\\circ", "°"), ("\\circ", "°"), ("\\cdot", "*"),
                 ("\\times", "*"), ("\\pi", "pi"), ("\\left", ""), ("\\right", "")):
        t = t.replace(a, b)
    t = re.sub(r"\\(sin|cos|tan|tg|ctg|cot|log|ln|lg)\b", r"\1", t)
    t = re.sub(r"\^\{([^{}]*)\}", r"^\1", t)
    return t.replace("$", "")


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    text = _delatex(_LEAK_RE.sub("", text))
    text = _STAGE_DIR_RE.sub("", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*Тема\s*\d+\s*[:.\-—]\s*", "", text,
                  flags=re.IGNORECASE | re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([,.!?;:])", r"\1", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_garbled(text: str, final: bool = False) -> bool:
    if not text:
        return False
    if _MIXED_SCRIPT_RE.search(text):
        return True
    if _REPEAT_RE.search(text) or _DANGLING_RE.search(text) or _DUP_WORD_RE.search(text):
        return True
    if _ENGLISH_RUN_RE.search(_MATH_FUNCS_RE.sub("", text)) or _TRUNC_RE.search(text):
        return True
    if len(_FRAGMENT_RE.findall(text)) >= 2:
        return True
    if re.search(r"[?!]\s*(?:…|\.{3})", text) or text.count("…") + text.count("...") >= 4:
        return True
    if text.count("?") > 2:
        return True
    if final and not _NO_SCORE_RE.search(text):
        return True
    return False


def _is_nonsense(client: groq.Groq, text: str) -> bool:
    try:
        r = client.chat.completions.create(
            model=JUDGE_MODEL, temperature=0, max_tokens=300,
            reasoning_effort="low",
            messages=[
                {"role": "system", "content":
                    "Ти перевіряєш якість українських текстів. Відповідай лише одним словом: "
                    "OK або BAD. BAD — якщо текст містить безглузді чи неіснуючі слова, "
                    "повтори слів, обірвані фрази або не має сенсу. "
                    "OK — якщо це зв'язна, грамотна українська."},
                {"role": "user", "content": text},
            ],
        )
        return "BAD" in (r.choices[0].message.content or "").upper()
    except Exception:
        return False


def _call_model(client: groq.Groq, messages: list):
    extra = {"reasoning_effort": REASONING_EFFORT} if "gpt-oss" in DEFAULT_MODEL else {}
    for attempt in range(3):
        try:
            return client.chat.completions.create(
                model=DEFAULT_MODEL, messages=messages, tools=GROQ_TOOLS,
                tool_choice="auto", max_tokens=MAX_TOKENS, temperature=TEMPERATURE, **extra,
            )
        except groq.BadRequestError:
            if attempt == 2:
                raise


def _last_assistant_text(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("content"):
            return m["content"]
    return ""


def _key_tokens(text: str) -> set:
    toks = re.findall(r"\w+", text.lower())
    return {t for t in toks if len(t) >= 4 or any(ch.isdigit() for ch in t)}


def _is_repeat(prev: str, text: str) -> bool:
    a, b = _key_tokens(prev), _key_tokens(text)
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= 0.8


def _hard_bad(text: str) -> bool:
    return bool(_MIXED_SCRIPT_RE.search(text) or _REPEAT_RE.search(text)
                or _DANGLING_RE.search(text) or _DUP_WORD_RE.search(text)
                or _ENGLISH_RUN_RE.search(text))


def _get_clean_message(client: groq.Groq, messages: list):
    msg = None
    prev = _last_assistant_text(messages)
    for i in range(MAX_REGEN):
        soft_checks = i < MAX_REGEN - 2
        resp = _call_model(client, messages)
        choice = resp.choices[0]
        msg = choice.message
        raw = msg.content or ""
        tool_calls = msg.tool_calls or []
        is_end = any(tc.function.name == "end_exam" for tc in tool_calls)

        if tool_calls and not is_end:
            return msg, "", True

        if choice.finish_reason == "length":
            _dbg("обрізано лімітом токенів", raw)
            continue
        text = _clean(raw)
        if not text:
            _dbg("порожня відповідь", raw)
            continue
        if _LEAK_RE.search(raw):
            _dbg("витік службової розмітки", raw)
            continue
        if _is_garbled(text, final=is_end):
            _dbg("евристика збою", text)
            continue
        if soft_checks:
            if not is_end and _is_repeat(prev, text):
                _dbg("повтор попередньої репліки", text)
                continue
            if _is_nonsense(client, text):
                _dbg("суддя: безглуздя", text)
                continue
        return msg, text, True
    return msg, "", False


def run_turn(client: groq.Groq, api_messages: list,
             session: ExamSession) -> list[str]:
    shown: list[str] = []
    for _ in range(MAX_STEPS):
        msg, text, ok = _get_clean_message(client, api_messages)
        tool_calls = msg.tool_calls or []

        if not ok:
            if tool_calls:
                text = ""
            else:
                break

        is_end = any(tc.function.name == "end_exam" for tc in tool_calls)
        keep_text = bool(text) and (not tool_calls or is_end)
        if not keep_text:
            text = ""

        entry = {"role": "assistant", "content": text}
        if tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in tool_calls
            ]
        api_messages.append(entry)

        if not tool_calls:
            if text:
                shown.append(text)
            break

        end_failed = False
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = _execute(tc.function.name, args, session)
            if tc.function.name == "end_exam" and isinstance(result, dict) \
                    and "error" in result:
                end_failed = True
            api_messages.append({
                "role": "tool", "tool_call_id": tc.id, "name": tc.function.name,
                "content": json.dumps(result, ensure_ascii=False),
            })

        if text:
            if end_failed:
                entry["content"] = ""
            else:
                shown.append(text)

    return shown or [FALLBACK_REPLY]


def _execute(name: str, args: dict, session: ExamSession):
    try:
        if name == "start_exam":
            return session.start_exam(args["email"], args["name"])
        if name == "get_next_topic":
            result = session.get_next_topic()
            if isinstance(result, dict) and "topic" in result and result["topic"] is None:
                session.topics_done = True
            return result
        if name == "end_exam":
            if not getattr(session, "topics_done", False):
                return {"error": "Іспит ще не завершено: get_next_topic ще не повернув topic=null. "
                                 "Продовжуй опитування."}
            return session.end_exam(args["email"], args["score"])
        return {"error": f"Невідомий інструмент {name}"}
    except Exception as e:
        return {"error": str(e)}