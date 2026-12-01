import os
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import speech_recognition as sr

app = FastAPI(title="Ak-bot STT Service")

@app.get("/")
def health_check():
    return {"status": "ok", "service": "ak-bot-stt"}

@app.post("/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    try:
        raw_bytes = await audio.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Bos ses dosyasi")

        recognizer = sr.Recognizer()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        try:
            with sr.AudioFile(tmp_path) as source:
                audio_data = recognizer.record(source)

            text = recognizer.recognize_google(audio_data, language="tr-TR")
            return JSONResponse(content={"ok": True, "text": text})
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    except sr.UnknownValueError:
        return JSONResponse(content={"ok": False, "text": "", "error": "Ses anlasilamadi"})
    except sr.RequestError as e:
        raise HTTPException(status_code=503, detail=f"STT servis hatasi: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
