"""Local browser demo. Place beside run_project.py and run with the project Python."""
import argparse
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Timer

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plant Leaf Classifier</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef2e9;color:#193426;font:16px system-ui}
main{max-width:780px;margin:7vh auto;padding:0 20px}h1{font:clamp(36px,8vw,64px) Georgia;margin:0 0 12px}
p{line-height:1.5}.panel{background:#fff;border:1px solid #cdd8ca;border-radius:20px;padding:24px;margin-top:24px}
label{display:block;font-weight:650;margin-bottom:10px}input{max-width:100%}
img{display:block;width:100%;max-height:340px;object-fit:contain;background:#eef2e9;border-radius:12px;margin-top:18px}
img[hidden]{display:none}button{margin-top:18px;padding:11px 18px;border:0;border-radius:8px;background:#21513a;color:white;font:inherit;font-weight:650;cursor:pointer}
button:disabled{opacity:.55;cursor:default}#result{white-space:pre-line;font-weight:600;margin-bottom:0}
</style>
<main><h1>Plant Leaf Classifier</h1><p>Upload a leaf photo to see what the fine-tuned ResNet18 predicts.</p>
<form class="panel"><label for="photo">Leaf photo</label>
<input required id="photo" type="file" accept="image/jpeg,image/png,image/webp">
<img id="preview" alt="Selected leaf photo" hidden>
<button>Predict class</button><p id="result" role="status"></p></form></main>
<script>
const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const result = document.querySelector('#result');
const button = document.querySelector('button');
let previewUrl;
photo.addEventListener('change', () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = photo.files[0];
  preview.hidden = !file;
  if (file) preview.src = previewUrl = URL.createObjectURL(file);
  result.textContent = '';
});
document.querySelector('form').addEventListener('submit', async event => {
  event.preventDefault();
  const file = photo.files[0];
  if (!file) return;
  button.disabled = photo.disabled = true;
  result.textContent = 'Analyzing image…';
  try {
    const response = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/octet-stream'}, body: file
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    result.textContent = data.label + '\\nModel probability: ' + data.probability;
  } catch (error) {
    result.textContent = error.message;
  } finally {
    button.disabled = photo.disabled = false;
  }
});
</script></html>"""


def make_handler(classify, classes):
    from PIL import Image

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, values):
            self.send_body(status, "application/json", json.dumps(values).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_body(200, "text/html; charset=utf-8", PAGE.encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                self.send_json(404, {"error": "Page unavailable."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= 12 * 1024 * 1024:
                self.send_json(400, {"error": "Choose an image under 12 MB."})
                return
            try:
                with Image.open(io.BytesIO(self.rfile.read(length))) as image:
                    rgb_image = image.convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                self.send_json(400, {"error": "Choose a readable JPEG, PNG, or WebP image."})
                return
            try:
                index, probabilities = classify(rgb_image)
            except Exception as error:
                self.log_error("Inference failed: %s", error)
                self.send_json(500, {"error": "Prediction failed. Check the VS Code terminal."})
                return
            self.send_json(200, {
                "label": " ".join(classes[index].replace("_", " ").split()),
                "probability": f"{probabilities[index]:.1%}",
            })

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    checkpoint = Path.home() / "plant-disease-runs" / "resnet18_finetuned.pt"
    if not checkpoint.is_file():
        parser.exit(1, f"Checkpoint unavailable: {checkpoint}\n")

    import torch
    from run_project import load_model

    classify, classes = load_model(checkpoint, torch.device("cpu"))
    with HTTPServer(("127.0.0.1", args.port), make_handler(classify, classes)) as server:
        url = f"http://127.0.0.1:{args.port}"
        print(f"Demo running at {url}. Press Ctrl+C to stop.", flush=True)
        Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
