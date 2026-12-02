"""Gemini multimodal formula transcription and explanation."""

from google import genai
from google.genai import types


MODEL_NAME = "gemini-3.8-flash"

_BASE_PROMPT = """Siz matematik formulalarni tasvirdan o'qish va tushuntirishga
ixtisoslashgan yordamchisiz. Javobni o'zbek tilida yozing.

Quyidagi tartibda javob bering:
1. **Transkripsiya (LaTeX):** formulani LaTeX ko'rinishida yozing.
2. **Matnli ko'rinish:** formulani oddiy matn bilan ifodalang.
3. **Tushuntirish:** belgilar, amallar va formula nimani anglatishini izohlang.

Rasmda bir nechta formula bo'lsa, ularni alohida raqamlang. Noaniq yoki
ko'rinmayotgan belgilarni taxmin qilmang; noaniqlikni aniq ko'rsating.
Masalani yechishni foydalanuvchi so'ramagan bo'lsa, formulani faqat
tushuntiring."""


def analyze_formula(
    image_bytes: bytes,
    mime_type: str,
    user_question: str,
    api_key: str,
) -> str:
    """Send an image and a text prompt to Gemini and return its response."""
    client = genai.Client(api_key=api_key)
    prompt = _BASE_PROMPT
    if user_question.strip():
        prompt += f"\n\nFoydalanuvchining qo'shimcha so'rovi:\n{user_question.strip()}"

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            prompt,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(temperature=0.2),
    )
    if not response.text:
        raise RuntimeError("Gemini bo'sh javob qaytardi. Boshqa rasm yoki so'rovni sinab ko'ring.")
    return response.text.strip()
