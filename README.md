# AI Examiner

An LLM agent that runs an oral school math exam in a chat. It asks problems, has the student explain their reasoning, and gives a score from 0 to 10.

**[Demo](https://ai-math-examiner-sofia.streamlit.app)**

> The interface is in Ukrainian. To try it, you need your own Groq API key and the name and email of any student from `data/students.json`.
## Screenshots

### Start screen
The user enters a Groq API key, which is kept only in the current session’s memory.

![Start screen with API key field](screenshots/img1.png)

### Main page
A short description and a sidebar to restart the exam or change the key.

![Main page with sidebar](screenshots/img2.png)

### Exam
The agent identifies the student, gives a problem and asks them to explain their solution.

![Dialogue with the agent](screenshots/img3.png)

### Result
After the last topic the agent gives a score and feedback.

![Score and feedback](screenshots/img4.png)

## How it works

1. The agent asks for a name and email and looks up the student.
2. It picks 2–3 random topics.
3. For each topic it asks a problem and follow-up questions without giving away the solution.
4. It gives a score with feedback and saves the result.

## Agent tools

| Tool | Purpose |
|---|---|
| `start_exam` | Checks the student and starts the exam |
| `get_next_topic` | Returns the next topic |
| `end_exam` | Saves the score |

## Tech stack

- **Language:** Python
- **UI:** Streamlit
- **Model:** `openai/gpt-oss-120b` via Groq API
- **Storage:** files

## Project structure

```text
├── app.py              # web interface
├── agent.py            # prompt, model calls, response checks
├── exam_tools.py       # exam state and tools
├── data/               # students and topics
├── screenshots/
└── requirements.txt
```

## Run locally

Commands for Windows, from the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Enter the API key on the start screen.