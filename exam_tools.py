import json
import random
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"


class ExamSession:

    def __init__(self):
        self.email: str | None = None
        self.queue: list[str] = []
        self.started_at: str | None = None
        self.finished = False

    def start_exam(self, email: str, name: str) -> dict:
        students = json.loads((DATA / "students.json").read_text("utf-8"))
        email_n = email.strip().lower()
        match = next((s for s in students if s["email"].lower() == email_n), None)
        if match is None:
            return {"error": "Студента з таким email не знайдено в базі. "
                             "Попросіть студента перевірити email."}
        topics = json.loads((DATA / "topics.json").read_text("utf-8"))
        self.queue = random.sample(topics, k=random.choice([2, 3]))
        self.email = email_n
        self.started_at = datetime.now().isoformat(timespec="seconds")
        return {"topics": list(self.queue), "student": match["name"]}

    def get_next_topic(self) -> dict:
        if self.email is None:
            return {"error": "Іспит ще не розпочато (спочатку start_exam)."}
        if not self.queue:
            return {"topic": None, "message": "Теми закінчилися. Виставте оцінку й викличте end_exam."}
        return {"topic": self.queue.pop(0), "remaining_after": len(self.queue)}

    def end_exam(self, email: str, score: float) -> dict:
        if self.finished:
            return {"error": "Іспит уже завершено."}
        RESULTS.mkdir(exist_ok=True)
        record = {
            "email": email,
            "score": float(score),
            "started_at": self.started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        fname = f"{email.replace('@', '_at_')}_{datetime.now():%Y%m%d_%H%M%S}.json"
        (RESULTS / fname).write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
        self.finished = True
        return {"status": "saved", "file": fname}


TOOLS = [
    {
        "name": "start_exam",
        "description": "Розпочати іспит. Викликати, коли відомі ім'я та email студента. "
                       "Повертає список тем або помилку, якщо студента не знайдено.",
        "input_schema": {
            "type": "object",
            "properties": {"email": {"type": "string"}, "name": {"type": "string"}},
            "required": ["email", "name"],
        },
    },
    {
        "name": "get_next_topic",
        "description": "Отримати наступну тему для опитування. Викликати перед кожною новою темою.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "end_exam",
        "description": "Записати результат іспиту. Викликати ОДИН раз, після того як ви "
                       "показали студентові оцінку та відгук.",
        "input_schema": {
            "type": "object",
            "properties": {
                "email": {"type": "string"},
                "score": {"type": "number", "description": "Оцінка за шкалою 0..10"},
            },
            "required": ["email", "score"],
        },
    },
]