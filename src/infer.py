import argparse, os, json, datetime, yaml
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from validator import validate

def clean_text(s: str, forbidden:list) -> str:
    s = s.strip()
    for f in forbidden:
        s = s.replace(f, "")
    return " ".join(s.split())

def generate(model, tok, prompt: str, dcfg: dict) -> str:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=768)
    out = model.generate(
        **enc,
        num_beams=dcfg.get("num_beams", 4),
        temperature=dcfg.get("temperature", 1.0),
        max_new_tokens=dcfg.get("max_new_tokens", 256),
        no_repeat_ngram_size=dcfg.get("no_repeat_ngram_size", 3),
        length_penalty=dcfg.get("length_penalty", 1.0)
    )
    txt = tok.decode(out[0], skip_special_tokens=True)
    return txt

def export_viewer(df: pd.DataFrame, path_html: str):
    data_json = df.to_json(orient="records")
    html = f"""<!doctype html>
<html lang='de'><head><meta charset='utf-8'><title>Review</title>
<style>
body {{{{ font-family: Arial, sans-serif; margin: 24px; }}}}
.controls {{{{ display: flex; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}}}
table {{{{ border-collapse: collapse; width: 100%; }}}}
th, td {{{{ border: 1px solid #ddd; padding: 8px; vertical-align: top; }}}}
th {{{{ background: #f5f5f5; cursor: pointer; }}}}
.badge {{{{ padding: 2px 8px; border-radius: 12px; color: #fff; font-weight: bold; }}}}
.green {{{{ background:#1a7f37; }}}}
.yellow {{{{ background:#b58900; }}}}
.red {{{{ background:#c62828; }}}}
pre {{{{ white-space: pre-wrap; margin: 0; }}}}
</style></head><body>
<h2>Baugrund-Empfehlungen – Review</h2>
<div class='controls'>
  <label>Status:
    <select id='statusFilter'>
      <option value=''>alle</option>
      <option value='green'>green</option>
      <option value='yellow'>yellow</option>
      <option value='red'>red</option>
    </select>
  </label>
  <label>Suche:
    <input id='searchInput' type='text' placeholder='Volltextsuche…'/>
  </label>
</div>
<table id='tbl'>
  <thead>
    <tr>
      <th data-key='status'>Status</th>
      <th data-key='flags'>Flags</th>
      <th data-key='input'>Eingabe</th>
      <th data-key='prediction'>Vorhersage</th>
      <th data-key='target'>Referenz</th>
    </tr>
  </thead>
  <tbody></tbody>
</table>
<script>
const data = {data_json};
let sortKey = "status"; let sortAsc = true;
const tbody = document.querySelector("#tbl tbody");
const statusFilter = document.getElementById("statusFilter");
const searchInput = document.getElementById("searchInput");
function render() {{{{
  const q = searchInput.value.toLowerCase();
  const st = statusFilter.value;
  let rows = data.filter(r => (!st || r.status === st) && (
    (r.input||"").toLowerCase().includes(q) ||
    (r.prediction||"").toLowerCase().includes(q) ||
    (r.target||"").toLowerCase().includes(q) ||
    (r.flags||"").toLowerCase().includes(q)
  ));
  rows.sort((a,b) => {{{{
    const A = (a[sortKey]||"").toString().toLowerCase();
    const B = (b[sortKey]||"").toString().toLowerCase();
    if (A < B) return sortAsc ? -1 : 1;
    if (A > B) return sortAsc ? 1 : -1;
    return 0;
  }}}});
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><span class='badge ${{{{r.status}}}}'>${{{{r.status}}}}</span></td>
      <td>${{{{r.flags||"-"}}}}</td>
      <td><pre>${{{{r.input||""}}}}</pre></td>
      <td><pre>${{{{r.prediction||""}}}}</pre></td>
      <td><pre>${{{{r.target||""}}}}</pre></td>
    </tr>`).join("");
}}}}
document.querySelectorAll("th").forEach(th => {{{{
  th.addEventListener("click", () => {{{{
    const key = th.dataset.key;
    if (sortKey === key) sortAsc = !sortAsc;
    else {{{{ sortKey = key; sortAsc = true; }}}}
    render();
  }}}});
}}}});
statusFilter.addEventListener("change", render);
searchInput.addEventListener("input", render);
render();
</script>
</body></html>"""
    with open(path_html, "w", encoding="utf-8") as f:
        f.write(html)
    return path_html

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fallback_text", default="Die Gründungssituation ist zu prüfen. Bitte einen Geotechnik-Ingenieur einschalten.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg.get("decode", {})
    # einfache String-Blacklists zusätzlich (nicht Regex)
    simple_forbidden = ["Als KI-Modell", "Als KI Modell"]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            raw = generate(model, tok, ex["input"], dcfg)
            cleaned = clean_text(raw, simple_forbidden)
            val = validate({"input": ex["input"], "prediction": cleaned, "target": ex.get("target")}, cfg)
            final = cleaned if val["status"] != "red" else args.fallback_text
            rows.append({
                "input": ex["input"],
                "prediction": final,
                "raw_prediction": raw,
                "target": ex.get("target",""),
                "status": val["status"],
                "flags": "; ".join(val["flags"]),
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "predictions.csv")
    xlsx_path = os.path.join(args.out_dir, "predictions.xlsx")
    viewer = os.path.join(args.out_dir, "viewer.html")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="predictions")
    export_viewer(df, viewer)

    with open(os.path.join(args.out_dir, "confusion_log.jsonl"), "w", encoding="utf-8") as g:
        for r in rows:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"CSV: {csv_path}")
    print(f"XLSX: {xlsx_path}")
    print(f"Viewer: {viewer}")
    print(f"LOG: {os.path.join(args.out_dir, 'confusion_log.jsonl')}")

if __name__ == "__main__":
    main()
