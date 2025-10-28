from fastapi import FastAPI
from pydantic import BaseModel
from src.infer.generate_answer import answer

app = FastAPI()

class ChatReq(BaseModel):
    query: str
    temperature: float | None = 0.7
    max_new_tokens: int | None = 256

@app.post("/chat")
def chat(req: ChatReq):
    ans = answer(req.query, max_new_tokens=req.max_new_tokens, temperature=req.temperature)
    return {"answer": ans}
