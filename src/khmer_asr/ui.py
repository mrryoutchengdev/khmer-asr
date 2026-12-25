"""Local test page: upload a file or speak into the microphone.

    khmer-asr ui --model DIR         (ត្រូវការ: pip install 'khmer-asr[ui]')

The browser decodes/records audio and sends raw float32 PCM over a websocket;
the server feeds it to one recognition stream per connection and sends the
transcript back as it grows.
"""
import asyncio
import json
import time
from pathlib import Path

import numpy as np

_PAGE = Path(__file__).with_name("ui.html")


def create_app(asr, model_name: str = ""):
    try:
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from fastapi.responses import HTMLResponse, JSONResponse
    except ImportError as e:  # pragma: no cover
        raise ImportError("Web UI ត្រូវការកញ្ចប់បន្ថែម៖ pip install 'khmer-asr[ui]'") from e

    app = FastAPI(title="Khmer ASR")
    lock = asyncio.Lock()   # one decode at a time: the recognizer is shared

    @app.get("/")
    def index():
        return HTMLResponse(_PAGE.read_text(encoding="utf-8"))

    @app.get("/info")
    def info():
        return JSONResponse(dict(model=model_name, precision=getattr(asr, "precision", ""), sample_rate=asr.sample_rate,
                                 decoding_method=getattr(asr, "decoding_method", "greedy_search")))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        stream, rate, busy, last, sent_at = None, 16000, 0.0, None, 0.0

        async def send(kind, **extra):
            await sock.send_text(json.dumps(dict(
                type=kind, text=stream.text, duration=round(stream.duration, 2),
                segments=[dict(start=round(s.start, 2), end=round(s.end, 2), text=s.text) for s in stream.segments],
                **extra), ensure_ascii=False))

        try:
            while True:
                msg = await sock.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    try:
                        cmd = json.loads(msg["text"])
                    except (ValueError, TypeError):
                        await sock.send_text(json.dumps(dict(type="error", message="ពាក្យបញ្ជា JSON មិនត្រឹមត្រូវ"), ensure_ascii=False))
                        continue
                    if not isinstance(cmd, dict):
                        await sock.send_text(json.dumps(dict(type="error", message="រំពឹងទុកពាក្យបញ្ជាជា JSON object"), ensure_ascii=False))
                        continue
                    if cmd.get("type") == "start":
                        words = [str(w) for w in (cmd.get("hotwords") or []) if str(w).strip()][:500]
                        try:
                            score = float(cmd.get("hotwords_score") or 3.0)
                            req_rate = int(cmd.get("sample_rate") or 16000)
                            if req_rate <= 0:
                                raise ValueError("sample_rate ត្រូវតែជាចំនួនវិជ្ជមាន")
                            stream = asr.create_stream(hotwords=words if "hotwords" in cmd else None,
                                                       hotwords_score=score,
                                                       decoding_method=cmd.get("decoding_method") or None)
                        except (ValueError, TypeError) as e:
                            await sock.send_text(json.dumps(dict(type="error", message=str(e)), ensure_ascii=False))
                            stream = None
                            continue
                        busy, last, sent_at = 0.0, None, 0.0
                        rate = req_rate
                        if words:
                            await sock.send_text(json.dumps(dict(type="hotwords", used=len(words) - len(stream.skipped_hotwords),
                                                                 skipped=stream.skipped_hotwords), ensure_ascii=False))
                    elif cmd.get("type") == "stop" and stream is not None:
                        t0 = time.perf_counter()
                        async with lock:
                            await asyncio.to_thread(stream.finish)
                        busy += time.perf_counter() - t0
                        await send("final", rtf=round(busy / stream.duration, 4) if stream.duration else 0.0)
                        stream = None
                elif msg.get("bytes") and stream is not None:
                    raw = msg["bytes"]
                    if len(raw) < 4 or len(raw) % 4 != 0:
                        continue
                    chunk = np.frombuffer(raw, dtype="<f4")
                    t0 = time.perf_counter()
                    async with lock:
                        text = await asyncio.to_thread(stream.feed, chunk, rate)
                    busy += time.perf_counter() - t0
                    # also tick every half second of audio so the page shows audio is arriving
                    if text != last or stream.duration - sent_at >= 0.5:
                        last, sent_at = text, stream.duration
                        await send("partial")
        except WebSocketDisconnect:
            pass

    return app


def serve(asr, host: str = "127.0.0.1", port: int = 8790, model_name: str = "", open_browser: bool = True):
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise ImportError("Web UI ត្រូវការកញ្ចប់បន្ថែម៖ pip install 'khmer-asr[ui]'") from e
    app = create_app(asr, model_name)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    print(f"Khmer ASR Web UI: {url}   (ចុច Ctrl+C ដើម្បីបញ្ឈប់)")
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
