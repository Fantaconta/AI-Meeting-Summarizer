"""Entry point for the Meeting Summarizer API.

    python api.py                      # starts the API at http://localhost:8000 (docs at /docs)
    uvicorn api:app --reload           # same thing, with auto-reload while you edit code

The API itself lives in the `app/` package (app/main.py). This file just makes it easy to start.
"""
import uvicorn

from app.main import app  # noqa: F401  (re-exported so `uvicorn api:app` works)

if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000)
