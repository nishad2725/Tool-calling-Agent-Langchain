# Tool-calling Agent with LangChain

Small demo project showing tool-calling with LangChain.

- Purpose: Build a research assistant that can call tools (web search, Wikipedia, save results) and return structured output.
- What I worked on: wiring tools into an agent, handling LangChain API differences, and fixing tool integration issues (ddgs dependency, schema inference).

Quick run notes:
- Create a virtualenv and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

- Create a `.env` file with your API keys (do NOT commit `.env`). Example keys in `.env.example`.

- Run the script:

```bash
python main.py
```

If you need me to pin specific `langchain` versions or push the repo with a different branch name, tell me and I'll update accordingly.
