"""Streamlit interface for extracting and explaining formulas from images."""

import os
import mimetypes
from datetime import datetime
from pathlib import Path

import streamlit as st
from google.genai.errors import APIError

from gemini_service import analyze_formula
from image_processing import preprocess_image


st.set_page_config(page_title="Matematik formula tahlilchisi", page_icon="∑", layout="wide")


def _configured_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    secrets_file = Path(".streamlit") / "secrets.toml"
    if not key and secrets_file.is_file():
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    return key


def _api_error_message(error: APIError) -> str:
    message = (error.message or "").lower()
    status = (error.status or "").lower()
    if "api key not valid" in message or status == "api_key_invalid":
        return (
            "Gemini API kaliti yaroqsiz. Google AI Studio'dan yangi kalit yarating "
            "va yon panelga kiriting."
        )
    if error.code in (401, 403):
        return "API kaliti yoki Gemini API ruxsatlarini tekshiring."
    if error.code == 429:
        return "So'rovlar limiti tugadi. Birozdan keyin qayta urinib ko'ring."
    if error.code == 404:
        return (
            "Gemini modeli topilmadi yoki bu kalit uchun mavjud emas. "
            "AI Studio'dan olingan API kalitni tekshiring."
        )
    if error.code >= 500:
        return "Gemini xizmati vaqtincha ishlamayapti. Keyinroq qayta urinib ko'ring."
    return f"Gemini so'rovini bajarib bo'lmadi (xato kodi {error.code})."


st.title("Matematik formulalarni tahlil qilish")
st.write("Rasm yuklang — formulani LaTeX ko'rinishida oling va izohini ko'ring.")

with st.sidebar:
    st.header("Sozlamalar")
    st.caption("Kalit GEMINI_API_KEY sozlamasidan olinadi yoki shu yerga kiritiladi.")
    api_key = _configured_api_key()
    if not api_key:
        api_key = st.text_input("Gemini API kaliti", type="password").strip()
    st.caption("Kalit faylga yozilmaydi.")

uploaded_file = st.file_uploader(
    "Formula rasmini tanlang",
    type=["jpg", "jpeg", "png"],
    help="Qo'llab-quvvatlanadigan formatlar: JPG, JPEG va PNG.",
)
user_question = st.text_area(
    "Qo'shimcha so'rov (ixtiyoriy)",
    placeholder="Masalan: kasr chizig'i ostidagi ifodani alohida tushuntiring.",
)

if uploaded_file is not None:
    original_bytes = uploaded_file.getvalue()
    try:
        processed_bytes = preprocess_image(original_bytes)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        st.stop()

    original_column, processed_column = st.columns(2)
    with original_column:
        st.subheader("Asl rasm")
        st.image(original_bytes, use_container_width=True)
    with processed_column:
        st.subheader("OpenCV bilan qayta ishlangan rasm")
        st.image(processed_bytes, use_container_width=True)

    image_choice = st.radio(
        "Gemini'ga yuboriladigan tasvir",
        ["Qayta ishlangan rasm", "Asl rasm"],
        horizontal=True,
    )

    if st.button("Formulani tahlil qilish", type="primary"):
        if not api_key:
            st.error(
                "Gemini API kaliti topilmadi. GEMINI_API_KEY muhit o'zgaruvchisini "
                "sozlang yoki yon panelga kalit kiriting."
            )
        else:
            image_for_model = (
                processed_bytes if image_choice == "Qayta ishlangan rasm" else original_bytes
            )
            mime_type = (
                "image/png"
                if image_choice == "Qayta ishlangan rasm"
                else uploaded_file.type
                or mimetypes.guess_type(uploaded_file.name)[0]
                or "image/jpeg"
            )
            with st.spinner("Gemini formulani tahlil qilmoqda..."):
                try:
                    result = analyze_formula(
                        image_bytes=image_for_model,
                        mime_type=mime_type,
                        user_question=user_question,
                        api_key=api_key,
                    )
                except APIError as error:
                    st.error(_api_error_message(error))
                except RuntimeError as error:
                    st.error(str(error))
                else:
                    st.subheader("Tahlil natijasi")
                    st.markdown(result)
                    result_file = (
                        f"formula_tahlili_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
                    )
                    st.download_button(
                        "Natijani Markdown fayli sifatida saqlash",
                        data=result,
                        file_name=result_file,
                        mime="text/markdown",
                    )
else:
    st.info("Boshlash uchun JPG, JPEG yoki PNG formatidagi rasmni yuklang.")
