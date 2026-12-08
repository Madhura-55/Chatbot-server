"""Run the Deligo chatbot server: `python main.py` (or `uvicorn chatbot.main:app`)."""
import uvicorn

from chatbot.config import get_settings

if __name__ == "__main__":
    s = get_settings()
    uvicorn.run("chatbot.main:app", host=s.host, port=s.port, reload=s.debug, factory=False)
