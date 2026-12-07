"""Small local web interface for trying the saved cuisine models."""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import joblib
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model1_pipeline import OPTIONS, make_recipe


def load_models():
    return {view: joblib.load(HERE / "models" / f"model{view.lower()}.joblib")
            for view in ("1A", "1B")}


MODELS = load_models()


PAGE = r'''<!doctype html>
  <html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dataminions | Kitchen Lab</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #faf6ef; color: #29251f; font: 16px/1.5 system-ui, sans-serif; }
    main { width: min(100% - 32px, 600px); margin: 48px auto; }
    .brand { display: inline-flex; align-items: center; gap: 8px; padding: 6px 11px; border-radius: 999px; background: #f1e4d2; color: #70452b; font-size: 13px; font-weight: 650; letter-spacing: .03em; }
    h1 { margin: 14px 0 6px; font-size: 30px; letter-spacing: -.03em; }
    .sub, .muted { color: #786f64; }
    .card { margin-top: 22px; padding: 24px; background: #fffefa; border: 1px solid #e8dfd2; border-radius: 14px; box-shadow: 0 8px 26px #50391a0b; }
    label { display: block; margin-bottom: 8px; font-weight: 600; }
    .row { display: flex; gap: 8px; }
    input { min-width: 0; flex: 1; padding: 11px 12px; border: 1px solid #d8cdbd; border-radius: 7px; background: white; font: inherit; }
    input:focus { outline: 2px solid #d99a58; outline-offset: 1px; }
    button { padding: 10px 15px; border: 0; border-radius: 7px; background: #b95837; color: white; font: inherit; cursor: pointer; }
    button:hover:not(:disabled) { background: #98452c; }
    button.secondary { background: #efe8dd; color: #44392e; }
    button:disabled { opacity: .5; cursor: default; }
    ul { padding-left: 22px; }
    li { margin: 4px 0; }
    .actions { display: flex; justify-content: space-between; gap: 8px; margin-top: 20px; }
    .error { color: #a52c2c; margin-top: 10px; }
    .result { border-top: 1px solid #eee5d9; padding: 13px 0; }
    .result h3 { margin: 0 0 7px; font-size: 16px; }
    .result ol { margin: 0; padding-left: 22px; }
    .note { font-size: 13px; }
    .step-label { margin-bottom: 12px; color: #a45b39; font-size: 13px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
    .field { margin-top: 20px; }
    .field small { display: block; margin-top: 4px; color: #786f64; }
    .choices { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 9px; }
    .choice { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border: 1px solid #e4d8c8; border-radius: 999px; background: white; font-size: 14px; }
    .choice input { accent-color: #b95837; }
  </style>
</head>
<body>
<main>
  <div class="brand"><span aria-hidden="true">🍅</span> DATAMINIONS · KITCHEN LAB</div>
  <h1>What’s cooking?</h1>
  <div class="sub">Add your ingredients and let our cuisine models take a guess.</div>
  <section class="card" id="entry">
    <div class="step-label">Step 1 of 2 · The ingredients</div>
    <label for="ingredient">Your ingredients</label>
    <div class="row">
      <input id="ingredient" placeholder="e.g. tomatoes" autocomplete="off">
      <button id="add">＋ Add</button>
    </div>
    <ul id="list"></ul>
    <div class="muted" id="empty">Your ingredient list is empty for now.</div>
    <div class="error" id="error" role="alert"></div>
    <div class="actions">
      <button class="secondary" id="clear">Clear list</button>
      <button id="next" disabled>Next: recipe details →</button>
    </div>
  </section>
  <section class="card" id="details" hidden>
    <div class="step-label">Step 2 of 2 · The recipe</div>
    <h2 style="margin:0 0 5px;font-size:19px">A few more details</h2>
    <div class="muted">These help Model 1B make its prediction. Skip anything you’re unsure about.</div>
    <div class="field"><label for="minutes">Total time (minutes)</label><input id="minutes" type="number" min="1" placeholder="e.g. 45"></div>
    <div class="field"><label for="n_steps">Number of preparation steps</label><input id="n_steps" type="number" min="1" placeholder="e.g. 8"></div>
    <div id="category-fields"></div>
    <div class="field"><label for="difficulty">Difficulty</label><select id="difficulty"><option value="">Not sure / not specified</option><option value="easy">Easy</option></select></div>
    <div class="error" id="detail-error" role="alert"></div>
    <div class="actions"><button class="secondary" id="back">← Ingredients</button><button id="predict">Find the flavor →</button></div>
  </section>
  <section class="card" id="output" hidden>
    <h2 style="margin:0 0 14px;font-size:19px">Your cuisine forecast</h2>
    <div id="predictions"></div>
    <p class="muted note">These percentages are model estimates. A dish’s real cultural roots may be different.</p>
    <button class="secondary" id="again">← Try another recipe</button>
  </section>
</main>
<script>
const items = [];
const featureOptions = __OPTIONS__;
const input = document.querySelector('#ingredient');
const list = document.querySelector('#list');
const error = document.querySelector('#error');
function render() {
  list.replaceChildren(...items.map((item, index) => {
    const li = document.createElement('li'); li.textContent = item;
    const remove = document.createElement('button'); remove.textContent = 'Remove';
    remove.className = 'secondary'; remove.style.marginLeft = '8px';
    remove.onclick = () => { items.splice(index, 1); render(); };
    li.append(remove); return li;
  }));
  document.querySelector('#empty').hidden = items.length > 0;
  document.querySelector('#next').disabled = items.length === 0;
}
function addItem() {
  const value = input.value.trim();
  if (!value) return;
  items.push(value); input.value = ''; input.focus(); error.textContent = ''; render();
}
document.querySelector('#add').onclick = addItem;
input.addEventListener('keydown', e => { if (e.key === 'Enter') addItem(); });
document.querySelector('#clear').onclick = () => { items.length = 0; render(); error.textContent = ''; };
const labels = {cooking_methods:'Cooking methods', meal_types:'Meal type', dish_types:'Dish type', dietary_types:'Dietary preferences'};
const categoryFields = document.querySelector('#category-fields');
for (const [field, title] of Object.entries(labels)) {
  const section = document.createElement('div'); section.className = 'field';
  const label = document.createElement('label'); label.textContent = title;
  const help = document.createElement('small'); help.textContent = 'Choose any that apply';
  const choices = document.createElement('div'); choices.className = 'choices'; choices.dataset.field = field;
  for (const option of featureOptions[field]) {
    const chip = document.createElement('label'); chip.className = 'choice';
    const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.value = option;
    chip.append(checkbox, document.createTextNode(option)); choices.append(chip);
  }
  section.append(label, help, choices); categoryFields.append(section);
}
function detailValues() {
  const result = {};
  for (const field of Object.keys(labels)) result[field] = [...document.querySelectorAll(`[data-field="${field}"] input:checked`)].map(el => el.value);
  result.difficulty = document.querySelector('#difficulty').value;
  for (const field of ['minutes', 'n_steps']) {
    const raw = document.querySelector(`#${field}`).value;
    if (raw && (!Number.isInteger(Number(raw)) || Number(raw) < 1)) throw new Error(`${field === 'minutes' ? 'Total time' : 'Preparation steps'} must be a positive whole number.`);
    result[field] = raw ? Number(raw) : null;
  }
  return result;
}
document.querySelector('#next').onclick = () => { document.querySelector('#entry').hidden = true; document.querySelector('#details').hidden = false; };
document.querySelector('#back').onclick = () => { document.querySelector('#details').hidden = true; document.querySelector('#entry').hidden = false; };
document.querySelector('#predict').onclick = async () => {
  const button = document.querySelector('#predict'); button.disabled = true; button.textContent = 'Cooking up…';
  document.querySelector('#detail-error').textContent = '';
  try {
    const details = detailValues();
    const response = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ingredients:items, details})});
    const data = await response.json(); if (!response.ok) throw new Error(data.error || 'Could not get a prediction.');
    const box = document.querySelector('#predictions'); box.replaceChildren();
    for (const [view, rows] of Object.entries(data)) {
      const section = document.createElement('div'); section.className = 'result';
      const title = document.createElement('h3'); title.textContent = `Model ${view} · ${view === '1A' ? 'Ingredients only' : 'Ingredients + recipe details'}`;
      const ol = document.createElement('ol');
      for (const row of rows) { const li = document.createElement('li'); li.textContent = `${row.cuisine}: ${row.probability}`; ol.append(li); }
      section.append(title, ol); box.append(section);
    }
    document.querySelector('#entry').hidden = true; document.querySelector('#output').hidden = false;
  } catch (e) { document.querySelector('#detail-error').textContent = e.message; }
  finally { button.disabled = false; button.textContent = 'Find the flavor →'; }
};
document.querySelector('#again').onclick = () => { document.querySelector('#output').hidden = true; document.querySelector('#entry').hidden = false; };
</script>
</body>
</html>'''


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        page = PAGE.replace("__OPTIONS__", json.dumps(OPTIONS, ensure_ascii=False))
        payload = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length))
            ingredients = data.get("ingredients", [])
            if not isinstance(ingredients, list) or not any(str(item).strip() for item in ingredients):
                self.send_json(400, {"error": "Please add at least one ingredient."})
                return
            details = data.get("details") or {}
            optional = {field: details.get(field) for field in ("minutes", "n_steps")}
            optional.update({field: details.get(field, []) for field in ("cooking_methods", "meal_types", "dish_types", "dietary_types")})
            optional["difficulty"] = details.get("difficulty", "")
            recipe = make_recipe([str(item).strip() for item in ingredients if str(item).strip()], **optional)
            if not recipe.ingredients.iloc[0]:
                self.send_json(400, {"error": "Please enter a valid ingredient name."})
                return
            result = {}
            for view, model in MODELS.items():
                with threadpool_limits(limits=3):
                    probabilities = model.predict_proba(recipe)[0]
                order = np.argsort(-probabilities, kind="stable")[:3]
                result[view] = [
                    {"cuisine": str(model.classes_[index]), "probability": f"{probabilities[index]:.1%}"}
                    for index in order
                ]
            self.send_json(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": f"Could not process the request: {exc}"})


if __name__ == "__main__":
    address = ("127.0.0.1", 8000)
    print(f"Arayüz hazır: http://{address[0]}:{address[1]}")
    ThreadingHTTPServer(address, Handler).serve_forever()
