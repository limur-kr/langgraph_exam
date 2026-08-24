from google import genai
from google.genai import types
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY가 환경변수에 없습니다.")

# gemini api key
client = genai.Client(api_key=api_key)

interaction = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents="안녕",
    config=types.GenerateContentConfig(temperature=0.0),
)
print(interaction.text)