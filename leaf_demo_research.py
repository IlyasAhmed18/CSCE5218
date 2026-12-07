"""Local browser demo. Place beside run_project.py and run with the project Python."""
import argparse
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Timer

PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plant Leaf Classifier</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
body{margin:0;background:#eef0e8;color:#153127;font:16px system-ui,sans-serif}
header{background:#102e26;color:#f4f8eb;padding:27px max(24px,calc((100% - 1080px)/2));border-bottom:4px solid #b3ce81}
h1{font:clamp(36px,6vw,62px)/1.05 Georgia,serif;margin:0 0 12px;letter-spacing:-.045em}
header p{margin:0;color:#d4e4d1}main{max-width:1128px;margin:24px auto;padding:0 24px;display:grid;grid-template-columns:1.12fr 1fr;gap:20px}
section{background:#fff;border:1px solid #d5ded2;border-radius:20px;padding:24px;box-shadow:0 10px 28px #1431270c;min-width:0}
h2{font-size:19px;margin:0 0 17px}p{line-height:1.5}.muted{color:#4c6357}
#drop{min-height:240px;display:grid;place-items:center;background:#f1f5ed;border:2px dashed #9cb79f;border-radius:12px;overflow:hidden;text-align:center;cursor:pointer;padding:14px}
#drop.over{background:#e0edcc;border-color:#32664b}#drop p{margin:6px}
img{display:block;width:100%;height:220px;object-fit:contain}#file-name{overflow-wrap:anywhere;font-size:13px}
button{padding:11px 17px;border-radius:8px;border:1px solid #24543d;background:#24543d;color:white;font:inherit;font-weight:700;cursor:pointer}
button.secondary{background:white;color:#24543d}button:disabled{opacity:.5;cursor:default}
.actions{display:flex;gap:10px;flex-wrap:wrap}button:focus-visible{outline:3px solid #6c9133;outline-offset:3px}
#status{margin:0;color:#496354}#status.error{color:#9c2d2a}
#label{font:clamp(29px,5vw,43px)/1.08 Georgia,serif;margin:10px 0;overflow-wrap:anywhere}
#score{font-size:16px;color:#305641;margin:0 0 25px}
#alternatives h3{font-size:15px;margin:0 0 12px}.row{margin-bottom:15px}
.row div{display:flex;justify-content:space-between;gap:12px;font-size:14px}
progress{appearance:none;width:100%;height:7px;border:0;margin-top:5px;border-radius:4px;background:#e7ede3;overflow:hidden}
progress::-webkit-progress-bar{background:#e7ede3}progress::-webkit-progress-value{background:#508366}progress::-moz-progress-bar{background:#508366}
.project{font-size:13px;font-weight:700;letter-spacing:.09em;margin:0 0 9px;text-transform:uppercase;color:#d4e4a9}
#evidence{grid-column:1/-1;padding:17px 24px 15px;background:#e4ebdb;box-shadow:none}
.evidence-head{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:11px}
.evidence-head h2{margin:0}.evidence-head span{font-size:13px;color:#41584c}
dl{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:0}
dl div+div{border-left:1px solid #b7c9b5;padding-left:15px}
dt{color:#41584c;font-size:13px}dd{margin:3px 0 0;font-size:clamp(21px,3vw,29px);font-weight:750}
#context{font-size:13px;margin:12px 0 0;color:#41584c}
#probability-note{font-size:13px;margin:-12px 0 19px}
@media(max-width:720px){main{grid-template-columns:1fr}header{padding-top:30px;padding-bottom:30px}}
</style>
<header><p class="project">Team 8 · Deep Learning Semester Project</p><h1>Plant Leaf Classifier</h1><p>Classifies healthy and diseased leaves using fine-tuned ResNet18</p></header>
<main>
<section aria-labelledby="upload-heading">
<h2 id="upload-heading">Leaf photo</h2>
<input id="photo" type="file" accept="image/jpeg,image/png,image/webp" hidden>
<div id="drop"><div id="hint"><strong>Drop a leaf image here</strong><p class="muted">JPEG, PNG or WebP · up to 12 MB</p></div><img id="preview" alt="Selected leaf photo" hidden></div>
<p id="file-name" class="muted">No image selected</p>
<div class="actions"><button class="secondary" id="choose">Choose image</button><button id="predict" disabled>Classify leaf</button></div>
</section>
<section aria-labelledby="result-heading">
<h2 id="result-heading">Model prediction</h2>
<p id="status" role="status">Choose a leaf photo to get a prediction.</p>
<div id="result" aria-live="polite" hidden>
<p id="label"></p><p id="score"></p><p id="probability-note" class="muted">Softmax score for this image. See below for test-set performance.</p>
<div id="alternatives"><h3>Other likely classes</h3><div id="rows"></div></div>
</div>
</section>

<section id="evidence" aria-labelledby="evidence-heading">
<div class="evidence-head"><h2 id="evidence-heading">Held-out test results</h2><span>Clean images on the shared test split</span></div>
<dl>
<div><dt>Fine-tuned ResNet18 accuracy</dt><dd>97.61%</dd></div>
<div><dt>Fine-tuned ResNet18 macro F1</dt><dd>0.9720</dd></div>
<div><dt>HOG + SVM baseline macro F1</dt><dd>0.5163</dd></div>
</dl>
<p id="context">15 classes across tomato, potato and bell pepper. Performance on field photos remains untested.</p>
</section>
</main>
<script>
const get = id => document.getElementById(id);
const photo = get('photo'), drop = get('drop'), preview = get('preview');
const status = get('status'), result = get('result'), predict = get('predict'), choose = get('choose');
let file, previewUrl, busy = false;
function message(text, error = false) {
  status.textContent = text;
  status.classList.toggle('error', error);
}
function select(candidate) {
  if (!candidate || busy) return;
  result.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  preview.hidden = true;
  get('hint').hidden = false;
  file = null;
  predict.disabled = true;
  get('file-name').textContent = candidate.name;
  if (!/\.(jpe?g|png|webp)$/i.test(candidate.name) || !candidate.size || candidate.size > 12 * 1024 * 1024) {
    message('Choose a JPEG, PNG or WebP image under 12 MB.', true);
    return;
  }
  file = candidate;
  preview.src = previewUrl = URL.createObjectURL(file);
  preview.hidden = false;
  get('hint').hidden = true;
  predict.disabled = false;
  message('Image ready. Select Classify leaf to run the model.');
}
choose.onclick = () => photo.click();
drop.onclick = () => { if (!busy) photo.click(); };
photo.onchange = () => { select(photo.files[0]); photo.value = ''; };
drop.ondragover = event => { event.preventDefault(); if (!busy) drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = event => { event.preventDefault(); drop.classList.remove('over'); select(event.dataTransfer.files[0]); };
predict.onclick = async () => {
  if (!file || busy) return;
  busy = predict.disabled = choose.disabled = true;
  result.hidden = true;
  message('Analyzing leaf image…');
  try {
    const response = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/octet-stream'}, body:file});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    get('label').textContent = data.label;
    get('score').textContent = data.probability + ' softmax score';
    const rows = get('rows');
    rows.replaceChildren();
    for (const item of data.alternatives) {
      const row = document.createElement('div'), title = document.createElement('div');
      const label = document.createElement('span'), score = document.createElement('strong'), bar = document.createElement('progress');
      label.textContent = item.label; score.textContent = item.probability;
      bar.max = 100; bar.value = item.percent; bar.setAttribute('aria-label', item.label);
      title.append(label, score); row.className = 'row'; row.append(title, bar); rows.append(row);
    }
    get('alternatives').hidden = !data.alternatives.length;
    message('');
    result.hidden = false;
  } catch (error) {
    message(error.message, true);
  } finally {
    busy = predict.disabled = choose.disabled = false;
  }
};
</script></html>
"""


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
            def describe(class_index):
                score = probabilities[class_index]
                if score >= 0.9999:
                    probability = "≥99.99%"
                elif 0 < score < 0.0001:
                    probability = "<0.01%"
                else:
                    probability = f"{score:.2%}"
                return {
                    "label": " ".join(classes[class_index].replace("_", " ").split()),
                    "probability": probability,
                    "percent": 100 * score,
                }

            ranked = sorted(range(len(classes)), key=probabilities.__getitem__, reverse=True)
            alternatives = [describe(i) for i in ranked if i != index][:2]
            self.send_json(200, {**describe(index), "alternatives": alternatives})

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
