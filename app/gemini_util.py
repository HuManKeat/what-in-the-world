import os
from google import genai
from google.genai import types

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
GEMMA_CHAT_MODEL = "gemma-3-4b-it"
GEMMA_SPEECH_MODEL = "gemma-3n-e4b-it"

def prompt(parts) -> str:
    config = types.GenerateContentConfig(
        max_output_tokens=1000,
        top_p=0.4,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    resp = gemini_client.models.generate_content(model=GEMINI_MODEL, contents=parts, config=config)
    return resp.text

def transcribe_audio(audio_bytes: bytes) -> str:
    resp = gemini_client.models.generate_content(
        model=GEMMA_SPEECH_MODEL,
        contents=[{"mime_type": "audio/wav", "data": audio_bytes}],
    )
    return resp.text

def gemma_chat(messages: list[dict]) -> str:
    config = types.GenerateContentConfig(
        max_output_tokens=512,
        top_p=0.9,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    # messages = [{"role": "user"|"model", "content": "..."}]
    contents = [{"role": m["role"], "parts": [{"text": m["content"]}]} for m in messages]
    resp = gemini_client.models.generate_content(
        model=GEMMA_CHAT_MODEL,
        contents=contents,
        config=config,
    )
    return resp.text
