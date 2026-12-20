from pathlib import Path
import os
import threading
import webbrowser
import cv2
from flask import Flask, request, render_template
from werkzeug.serving import make_server
from engine import Studio, LABELS, MINIMUM, crop

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=16*1024*1024, TRUSTED_HOSTS=["127.0.0.1"])
studio = Studio(os.getenv("EXPRESSION_DATA") or Path(__file__).resolve().parent / "private")


@app.get("/")
def home():
    return render_template("index.html", labels=LABELS, minimum=MINIMUM)


@app.post("/api/<action>")
def api(action):
    if request.headers.get("X-Studio") != "local":
        return {"error": "Open the app in its own browser tab."}, 403
    try:
        if action == "add":
            studio.add(request.args.get("label"), crop(request.data))
        elif action == "train":
            studio.train()
        elif action == "predict":
            return {"label": studio.predict(crop(request.data))}
        elif action == "undo":
            files = studio.samples().get(request.args.get("label"), [])
            if not files:
                raise ValueError("No samples to remove.")
            max(files, key=lambda p: p.stat().st_mtime_ns).unlink()
        elif action != "status":
            return {"error": "Unknown action"}, 404
        return {"counts": {k: len(v) for k,v in studio.samples().items()},
                "trained": studio.model is not None}
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except (OSError, cv2.error):
        app.logger.exception("Processing failed")
        return {"error": "Check the photo and folder permissions. See the terminal for details."}, 400


if __name__ == "__main__":
    # Single-threaded loopback server keeps training and data changes sequential.
    server = make_server("127.0.0.1", 0, app)
    url = f"http://127.0.0.1:{server.server_port}/"
    print("Open", url, "  |  Press Ctrl+C here to quit.", flush=True)
    threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    server.serve_forever()
