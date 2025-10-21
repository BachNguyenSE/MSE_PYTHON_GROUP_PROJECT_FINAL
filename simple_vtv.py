import os
import re
import time
import json
import requests
from dotenv import load_dotenv

import gradio as gr
import assemblyai as aai
from translate import Translator
from elevenlabs.client import ElevenLabs
from elevenlabs import VoiceSettings
from pydub import AudioSegment

# ======================
# 1️⃣ Load API keys
# ======================
load_dotenv(override=True)

def _get_keys():
    aai_key = os.getenv("ASSEMBLYAI_API_KEY")
    el_key  = os.getenv("ELEVENLABS_API_KEY")
    zalo_key = os.getenv("ZALO_TTS_KEY")
    if not aai_key or not el_key or not zalo_key:
        raise RuntimeError("Thiếu ASSEMBLYAI_API_KEY hoặc ELEVENLABS_API_KEY hoặc ZALO_TTS_KEY trong .env")
    return aai_key, el_key, zalo_key

def _init_clients():
    aai_key, el_key, _ = _get_keys()
    aai.settings.api_key = aai_key
    return ElevenLabs(api_key=el_key)

el_client = _init_clients()

# ======================
# 2️⃣ Voice map & languages
# ======================
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel

VOICE_MAP = {
    "es": "21m00Tcm4TlvDq8ikWAM",  # Spanish
    "ja": "ErXwobaYiN019PkySvjV",  # Japanese
    "en": "21m00Tcm4TlvDq8ikWAM",  # English
    "fr": "21m00Tcm4TlvDq8ikWAM",
    "de": "21m00Tcm4TlvDq8ikWAM",
    "pt": "21m00Tcm4TlvDq8ikWAM",
    "it": "21m00Tcm4TlvDq8ikWAM",
    "ko": "21m00Tcm4TlvDq8ikWAM",
    "zh": "21m00Tcm4TlvDq8ikWAM",
    "hi": "21m00Tcm4TlvDq8ikWAM",
    "th": "21m00Tcm4TlvDq8ikWAM",
    "ru": "21m00Tcm4TlvDq8ikWAM",
    "ar": "21m00Tcm4TlvDq8ikWAM",
}

# Ngôn ngữ hiển thị trong dropdown; gồm cả "vi" (đặc biệt: dùng Zalo TTS)
LANG_CHOICES = [
    ("vi", "Vietnamese (Zalo)"),
    ("en", "English"),
    ("es", "Spanish"),
    ("ja", "Japanese"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("hi", "Hindi"),
    ("th", "Thai"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
]

# ======================
# 3️⃣ Utils
# ======================
def _soft_punctuate(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"\b(và|nhưng|tuy nhiên|sau đó|tiếp theo)\b", r", \1", t, flags=re.IGNORECASE)
    if t and not re.search(r"[\.!?…]$", t):
        t = t + "."
    if t:
        t = t[0].upper() + t[1:]
    return t

def _boost_volume(mp3_path: str, gain_db: float = 3.0) -> str:
    audio = AudioSegment.from_file(mp3_path)
    louder = audio.apply_gain(gain_db)
    louder.export(mp3_path, format="mp3")
    return mp3_path

# ======================
# 4️⃣ STT (AssemblyAI)
# ======================
def audio_transcription(audio_file_path: str):
    transcriber = aai.Transcriber()
    return transcriber.transcribe(audio_file_path)

# ======================
# 5️⃣ Translation
# ======================
def translate_text_from_en(text: str, to_lang: str) -> str:
    try:
        tx = Translator(from_lang="en", to_lang=to_lang).translate(text)
        return _soft_punctuate(tx)
    except Exception:
        return _soft_punctuate(text)

# ======================
# 6️⃣ TTS ElevenLabs (đa ngôn ngữ)
# ======================
def text_to_speech_el(text: str, out_path: str, voice_id: str = None):
    voice_id = voice_id or DEFAULT_VOICE_ID
    stream = el_client.text_to_speech.convert(
        voice_id=voice_id,
        model_id="eleven_multilingual_v2",
        output_format="mp3_44100_128",
        text=text,
        voice_settings=VoiceSettings(
            stability=0.55,
            similarity_boost=0.6,
            style=0.55,
            use_speaker_boost=False,
        ),
    )
    with open(out_path, "wb") as f:
        for chunk in stream:
            if chunk:
                f.write(chunk)
    _boost_volume(out_path, gain_db=3.0)
    return out_path

# ======================
# 7️⃣ TTS Zalo (Vietnamese)
# ======================
def text_to_speech_vi_zalo(text: str, out_path: str, speaker_id: str = "1", speed: str = "1.0"):
    zalo_key = os.getenv("ZALO_TTS_KEY")
    if not zalo_key:
        raise RuntimeError("Thiếu ZALO_TTS_KEY trong .env")

    url = "https://api.zalo.ai/v1/tts/synthesize"
    headers = {"apikey": zalo_key}
    data = {
        "input": text,
        "speaker_id": str(speaker_id),  # 1 Nữ Bắc, 2 Nam Bắc, 3 Nữ Nam, 4 Nam Nam
        "speed": str(speed),
    }

    try:
        resp = requests.post(url, headers=headers, data=data, timeout=10)
        if resp.status_code != 200:
            raise Exception(f"Zalo API lỗi: {resp.text}")

        audio_url = resp.json().get("data", {}).get("url")
        if not audio_url:
            raise Exception("Không nhận được url từ Zalo API")

        for _ in range(12):
            time.sleep(1)
            r = requests.get(audio_url, timeout=10)
            if r.ok and len(r.content) > 5000:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                _boost_volume(out_path, gain_db=3.0)
                return out_path
        raise Exception("Zalo TTS timeout sau nhiều lần thử")
    except Exception as e:
        print(f"Zalo TTS lỗi: {e}")
        # fallback ElevenLabs cho VI nếu Zalo lỗi
        return text_to_speech_el(text, out_path, voice_id=DEFAULT_VOICE_ID)

# ======================
# 8️⃣ Pipeline đơn giản — chọn tối đa 4 ngôn ngữ
# ======================
MAX_OUTPUTS = 4

def voice_to_voice_simple(audio_file, selected_langs):
    """
    - Ghi âm/Upload 1 audio (giữ như bản cũ)
    - Chọn tối đa 4 ngôn ngữ đầu ra (bao gồm 'vi' nếu muốn)
      * 'vi' → Zalo TTS
      * ngôn ngữ khác → ElevenLabs
    - Trả về: 4 slot audio (có thể rỗng nếu chọn ít hơn) + JSON mapping slot→lang
    """
    # Validate lựa chọn
    selected_langs = selected_langs or []
    if len(selected_langs) == 0:
        raise gr.Error("Chọn ít nhất 1 ngôn ngữ đầu ra.")
    if len(selected_langs) > MAX_OUTPUTS:
        raise gr.Error(f"Chỉ chọn tối đa {MAX_OUTPUTS} ngôn ngữ.")

    # 1) STT
    tx = audio_transcription(audio_file)
    if tx.error:
        raise gr.Error(tx.error)
    text_en = tx.text or ""
    if not text_en:
        raise gr.Error("Không nhận được nội dung từ audio.")

    # 2) Generate outputs theo thứ tự lựa chọn
    outputs = [None] * MAX_OUTPUTS
    slot_map = {}  # slot_i -> lang_code

    for idx, lang_code in enumerate(selected_langs):
        if lang_code == "vi":
            vi_text = translate_text_from_en(text_en, "vi")
            out_path = f"vi_translation.mp3"
            text_to_speech_vi_zalo(vi_text, out_path, speaker_id="1", speed="1.0")
        else:
            t_text = translate_text_from_en(text_en, lang_code)
            out_path = f"{lang_code}_translation.mp3"
            voice_id = VOICE_MAP.get(lang_code, DEFAULT_VOICE_ID)
            text_to_speech_el(t_text, out_path, voice_id=voice_id)

        outputs[idx] = out_path
        slot_map[f"slot_{idx+1}"] = lang_code

    mapping_json = json.dumps({"slots": slot_map}, ensure_ascii=False)

    # Trả đủ 4 slot + mapping
    return outputs[0], outputs[1], outputs[2], outputs[3], mapping_json

# ======================
# 9️⃣ Gradio UI — giữ đơn giản như bản cũ
# ======================
audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath")

demo = gr.Interface(
    fn=voice_to_voice_simple,
    inputs=[
        audio_input,
        gr.Dropdown(
            choices=[code for code, _ in LANG_CHOICES],
            value=["vi", "es"],
            multiselect=True,
            label="Chọn ngôn ngữ đầu ra (tối đa 4; 'vi' dùng Zalo, còn lại ElevenLabs)"
        ),
    ],
    outputs=[
        gr.Audio(label="Output slot 1", type="filepath"),
        gr.Audio(label="Output slot 2", type="filepath"),
        gr.Audio(label="Output slot 3", type="filepath"),
        gr.Audio(label="Output slot 4", type="filepath"),
    ],
    title="Voice → Text → Translate → Voice (Simple)",
    description="Ghi âm/Upload 1 file. Chọn tối đa 4 ngôn ngữ đầu ra. 'vi' đọc bằng Zalo TTS; ngôn ngữ khác dùng ElevenLabs."
)

if __name__ == "__main__":
    demo.launch()
