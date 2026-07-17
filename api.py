from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
import os
import json

load_dotenv()

client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

app = FastAPI()


# Input from caller
class Review(BaseModel):
    text: str


# Output schema
class Analysis(BaseModel):
    label: str   # positive, negative, neutral
    score: int   # 1-5
    theme: str   # delivery, taste, price, service...


@app.post("/analyze")
def analyze(review: Review):

    prompt = f"""
Analyze this customer review.

Return ONLY a valid JSON object.

Rules:
- label must be "positive", "negative", or "neutral"
- score must be an integer from 1 to 5
- theme must be ONE lowercase word
  (examples: delivery, taste, price, service, quality)

Review:
{review.text}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",   # or any Groq model you're using
        messages=[
            {
                "role": "system",
                "content": "You are a customer review analyzer. Always return valid JSON only."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)

    return result