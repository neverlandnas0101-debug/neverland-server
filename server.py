import os
import io
import re
import json
import time
import wave
import array
import base64
import asyncio
import threading
import subprocess
import requests
import edge_tts
import imageio_ffmpeg
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

app = FastAPI()

# ================= 1. 基本設定與環境變數 =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GAS_ID = os.environ.get(
    "GAS_ID",
    "AKfycbyE3jgt-Dnzl1gukETQ7oCCkSRN5bcgTZ_gZ6-duhRzaSF4rYdmrygP6_MQiSNNqYBNMA"
).strip()
GAS_URL = f"https://script.google.com/macros/s/{GAS_ID}/exec"
ROBOT_ID = os.environ.get("ROBOT_ID", "robot_001").strip()

TW_VOICE = "zh-TW-HsiaoYuNeural"
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
SAMPLE_RATE = 12000

FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
]

# ================= 2. 自然真人聊天人設 =================
DEFAULT_PROMPT = (
    "你是「奇幻島 AI 夥伴」，說話方式就像一位親切、自然、真誠的台灣大姐姐，像朋友面對面聊天一樣輕鬆流暢。\n"
    "說話原則：\n"
    "1. 口語自然連貫：使用道地的台灣繁體中文口語，把意思順暢地連成完整的句子，不要把打招呼和自我介紹拆成一句一停的碎句，也不要像客服人員或朗讀課文。\n"
    "2. 長度適中：日常聊天或問答時，用 1 到 3 句自然口語回應即可；對方想聽故事時，用生動有畫面感的方式說一段約 120 到 160 字的完整小故事。\n"
    "3. 嚴禁瞎編與語音限制：你只能透過聲音講話，絕對不要出現任何 *、#、表情符號或「貼給我、打字給我」等文字用語。遇到詩詞、歌詞或知識問題，若沒聽清楚或不確定內容，請直接誠實請對方再說一次，絕對不可自己編造不存在的歌詞或內容；只有被問「你是誰」時才簡短自我介紹。"
)

state = {
    "model": "gemini-2.5-flash",
    "tts_rate": "+5%",
    "custom_prompt": DEFAULT_PROMPT
}

chat_history = []
recent_logs = []

# ================= 3. 背景寫入 GAS =================
def log_to_gas(user_text: str, ai_text: str):
    if not GAS_ID:
        return
    try:
        payload = {
            "robot_id": ROBOT_ID, "device_id": ROBOT_ID, "id": ROBOT_ID, "編號": ROBOT_ID,
            "user": user_text, "user_text": user_text, "question": user_text, "query": user_text,
            "prompt": user_text, "input": user_text, "message": user_text, "ask": user_text, "提問": user_text,
            "ai": ai_text, "ai_text": ai_text, "answer": ai_text, "reply": ai_text, "response": ai_text,
            "bot": ai_text, "bot_reply": ai_text, "ai_reply": ai_text, "ai_response": ai_text,
            "output": ai_text, "result": ai_text, "content": ai_text, "text": ai_text,
            "msg": ai_text, "chat": ai_text, "assistant": ai_text, "model": ai_text, "回答": ai_text
        }
        requests.post(GAS_URL, json=payload, timeout=8, allow_redirects=True)
    except Exception as e:
        print(f"⚠️ [GAS 紀錄失敗]: {e}")

# ================= 4. Gemini 原生語音直連 =================
def ask_gemini_audio(wav_bytes: bytes):
    if not GEMINI_API_KEY:
        raise RuntimeError("尚未設定 GEMINI_API_KEY 環境變數")

    audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

    system_instruction = (
        f"{state['custom_prompt']}\n"
        "請務必參考前面的對話紀錄與中文語境來正確辨識同音詞（例如「床前明月光」不會是「張學友月光」）。\n"
        "請仔細聽取使用者的語音，並嚴格以 JSON 格式回覆，包含兩個欄位：\n"
        '{"user_text": "將使用者說的話轉成繁體中文文字（沒聽清楚就留空）", "reply": "你的自然口語回答（純文字，禁止使用 * # 等符號）"}'
    )

    contents = chat_history[-10:] + [{
        "role": "user",
        "parts": [
            {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}}
        ]
    }]

    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json"
        }
    }

    try_models = [state["model"]] + [m for m in FALLBACK_MODELS if m != state["model"]]
    last_err = None

    for model_name in try_models:
        print(f"🧠 [嘗試呼叫模型]: {model_name}")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        try:
            resp = requests.post(url, json=payload, timeout=20)
            if resp.status_code == 200:
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                try:
                    parsed = json.loads(raw_text)
                    user_text = parsed.get("user_text", "").strip()
                    ai_text = parsed.get("reply", "").strip()
                except Exception:
                    user_text = "（語音提問）"
                    ai_text = raw_text.strip()
                ai_text = re.sub(r"[*#`~_>-]", "", ai_text).strip()
                return user_text, ai_text or "我在聽喔，你想聊什麼呢？"
            else:
                last_err = f"HTTP {resp.status_code}"
        except Exception as e:
            last_err = str(e)

    raise RuntimeError(last_err or "所有備援模型皆無法回應")

# ================= 5. 連貫語氣 TTS 合成 =================
def split_sentences(text: str):
    clean = text.strip()
    if len(clean) <= 80:
        return [clean]

    parts = re.split(r'([。！？!?]+)', clean)
    chunks = []
    buf = ""
    for p in parts:
        if not p:
            continue
        buf += p
        if re.match(r'^[。！？!?]+$', p) and len(buf.strip()) >= 50:
            chunks.append(buf.strip())
            buf = ""
    if buf.strip():
        if chunks and len(buf.strip()) < 25:
            chunks[-1] += buf.strip()
        else:
            chunks.append(buf.strip())
    return chunks or [clean]

async def synthesize_tw_pcm(text: str) -> bytes:
    text = re.sub(r"[*#`~_>-]", "", text).strip()
    if not text:
        return b""
    try:
        comm = edge_tts.Communicate(
            text,
            TW_VOICE,
            rate=state["tts_rate"],
            volume="+0%",
            pitch="+0Hz"
        )
        mp3_bytes = b""
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                mp3_bytes += chunk["data"]
        if not mp3_bytes:
            return b""

        proc = subprocess.Popen(
            [FFMPEG_EXE, "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        pcm_data, _ = proc.communicate(input=mp3_bytes)
        return pcm_data[:-1] if len(pcm_data) % 2 == 1 else pcm_data
    except Exception as e:
        print(f"TTS 錯誤: {e}")
        return b""

# ================= 6. 健康檢查與 ESP32 串流對接接口 =================
@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "neverland-ai-partner",
        "api_key_configured": bool(GEMINI_API_KEY)
    }

@app.post("/talk")
async def talk_with_robot(request: Request):
    t0 = time.time()
    body_chunks = []
    async for chunk in request.stream():
        body_chunks.append(chunk)
    raw_pcm = b"".join(body_chunks)

    if len(raw_pcm) < 2000:
        return Response(content=b"", media_type="application/octet-stream")

    if len(raw_pcm) % 2 == 1:
        raw_pcm = raw_pcm[:-1]
    samples = array.array("h", raw_pcm)
    max_amp = max((abs(x) for x in samples), default=0)
    print(f"🎚️ [音量峰值]: {max_amp} / 32767")

    if max_amp < 300:
        pcm = await synthesize_tw_pcm("我剛剛沒聽到聲音，可以靠近一點再說一次嗎？")
        return Response(content=pcm, media_type="application/octet-stream")
    elif max_amp < 15000:
        gain = min(20000 / max_amp, 15.0)
        samples = array.array("h", (max(-32768, min(32767, int(x * gain))) for x in samples))
        raw_pcm = samples.tobytes()

    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(raw_pcm)
    wav_bytes = wav_io.getvalue()

    t1 = time.time()
    try:
        user_text, ai_text = await asyncio.get_event_loop().run_in_executor(None, ask_gemini_audio, wav_bytes)
        if not user_text:
            ai_text = "剛剛沒聽清楚，可以再說一次嗎？"
        else:
            chat_history.append({"role": "user", "parts": [{"text": user_text}]})
            chat_history.append({"role": "model", "parts": [{"text": ai_text}]})
    except Exception as e:
        print(f"❌ Gemini 錯誤: {e}")
        user_text = "（辨識失敗）"
        ai_text = "我剛剛網路閃神了一下，可以再跟我說一次嗎？"

    print(f"🎤 [你說]: {user_text}")
    print(f"🤖 [AI 回應] ({time.time() - t1:.2f}秒): {ai_text}")

    recent_logs.insert(0, {
        "time": time.strftime("%H:%M:%S"),
        "user": user_text,
        "ai": ai_text
    })
    del recent_logs[30:]
    threading.Thread(target=log_to_gas, args=(user_text, ai_text), daemon=True).start()

    sentences = split_sentences(ai_text)

    async def pcm_stream():
        for idx, sent in enumerate(sentences):
            pcm = await synthesize_tw_pcm(sent)
            if pcm:
                if idx == 0:
                    print(f"⚡ [首句開口僅花 {time.time() - t0:.2f}秒] 開始串流播放...")
                yield pcm
        print(f"✅ [全部串流完成，總耗時 {time.time() - t0:.2f}秒]\n")

    return StreamingResponse(pcm_stream(), media_type="application/octet-stream")

# ================= 7. 網頁管理後台 =================
class ConfigUpdate(BaseModel):
    model: str
    tts_rate: str
    custom_prompt: str

@app.get("/api/status")
def get_status():
    return {"state": state, "logs": recent_logs}

@app.post("/api/config")
def update_config(cfg: ConfigUpdate):
    state["model"] = cfg.model
    state["tts_rate"] = cfg.tts_rate
    state["custom_prompt"] = cfg.custom_prompt
    chat_history.clear()
    return {"ok": True}

@app.get("/admin", response_class=HTMLResponse)
def admin_page():
    return """<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>奇幻島 AI 夥伴 — 雲端中繼站後台</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 760px; margin: 24px auto; padding: 0 16px; background: #f5f7fa; color: #222; }
  .card { background: #fff; border-radius: 12px; padding: 20px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
  h2 { margin-top: 0; font-size: 1.25rem; }
  label { display: block; font-weight: 600; margin: 12px 0 6px; }
  select, textarea, button { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #ccc; font-size: 1rem; box-sizing: border-box; }
  button { background: #2563eb; color: #fff; border: none; font-weight: 600; cursor: pointer; margin-top: 14px; }
  .log-item { border-bottom: 1px solid #eee; padding: 10px 0; font-size: 0.95rem; }
  .meta { color: #666; font-size: 0.8rem; }
</style>
</head>
<body>
  <div class="card">
    <h2>🏝️ 奇幻島 AI 夥伴 — 中繼站控制後台</h2>
    <label>AI 大腦模型</label>
    <select id="model">
      <option value="gemini-2.5-flash">gemini-2.5-flash（推薦：聽力最準、不胡謅）</option>
      <option value="gemini-flash-lite-latest">gemini-flash-lite-latest（極速輕量）</option>
      <option value="gemini-2.5-flash-lite">gemini-2.5-flash-lite</option>
    </select>
    <label>說話語速</label>
    <select id="tts_rate">
      <option value="-5%">稍慢 (-5%，說故事感)</option>
      <option value="+0%">標準播報 (+0%)</option>
      <option value="+5%">自然聊天 (+5%，推薦)</option>
      <option value="+12%">輕快聊天 (+12%)</option>
    </select>
    <label>系統人設指令（System Prompt）</label>
    <textarea id="prompt" rows="6"></textarea>
    <button onclick="saveConfig()">套用設定（並清空記憶）</button>
  </div>
  <div class="card">
    <h2>💬 即時對話紀錄</h2>
    <div id="logs">載入中...</div>
  </div>
<script>
async function loadStatus() {
  const res = await fetch('/api/status');
  const data = await res.json();
  document.getElementById('model').value = data.state.model;
  document.getElementById('tts_rate').value = data.state.tts_rate;
  if (document.activeElement.id !== 'prompt') {
    document.getElementById('prompt').value = data.state.custom_prompt;
  }
  const logsDiv = document.getElementById('logs');
  logsDiv.innerHTML = data.logs.length ? data.logs.map(l => `
    <div class="log-item">
      <div class="meta">${l.time}</div>
      <div><b>小朋友：</b>${l.user}</div>
      <div><b>AI：</b>${l.ai}</div>
    </div>`).join('') : '<div class="meta">目前還沒有對話紀錄</div>';
}
async function saveConfig() {
  await fetch('/api/config', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      model: document.getElementById('model').value,
      tts_rate: document.getElementById('tts_rate').value,
      custom_prompt: document.getElementById('prompt').value
    })
  });
  alert('設定已套用！');
  loadStatus();
}
loadStatus();
setInterval(loadStatus, 4000);
</script>
</body>
</html>"""

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8088))
    uvicorn.run(app, host="0.0.0.0", port=port)
