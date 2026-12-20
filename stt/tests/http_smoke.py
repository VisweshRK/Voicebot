"""Start the real HTTP service and send generated WAV and OGG clips."""
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8001"

def main():
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service:app",
                               "--host", "127.0.0.1", "--port", "8001"], cwd=ROOT)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError("Server exited before becoming ready")
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=1) as response:
                    print("health:", response.read().decode("utf-8"))
                break
            except (OSError, urllib.error.URLError):
                time.sleep(1)
        else:
            raise TimeoutError("Server startup exceeded 180 seconds")
        with tempfile.TemporaryDirectory(prefix="stt-http-") as tmp:
            wav = Path(tmp) / "test.wav"
            ogg = Path(tmp) / "test.ogg"
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                f.writeframes(b"\0\0" * 16000)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav),
                            "-c:a", "libopus", str(ogg)], check=True)
            for path in (wav, ogg):
                boundary = "stt-smoke-boundary"
                body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\nsmoke\r\n"
                        f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"{path.name}\"\r\n"
                        "Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes()
                body += f"\r\n--{boundary}--\r\n".encode()
                request = urllib.request.Request(BASE + "/transcribe", data=body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.loads(response.read().decode("utf-8"))
                print(path.name, json.dumps(data, ensure_ascii=True))
                if data["status"] == "error":
                    raise RuntimeError(data["error"])
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

if __name__ == "__main__":
    main()
