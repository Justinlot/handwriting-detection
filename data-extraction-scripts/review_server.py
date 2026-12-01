"""Local web tool to review/correct the auto-labelled characters in extracted-data/.

Usage:  python3 scripts/review_server.py [--data extracted-data] [--port 8765]
then open http://127.0.0.1:8765

- Pick a class on the left. Click tiles (or drag across them) to select.
- Press a key A-Z / 0-9 to move the selection into that class.
- Press Delete/Backspace (or "x") to move it to extracted-data/_rejected/.
- "u" undoes the last action. "Seite geprüft" marks all unselected tiles on the page as reviewed.
- "nur verdächtige" shows only images flagged by apply_audit.py (orange border, orange count).
Every change updates manifest.csv (columns label/file, plus a reviewed flag).
Only the Python standard library is needed.
"""
import argparse
import csv
import json
import shutil
import string
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

CLASSES = list(string.ascii_uppercase + string.digits)
REJECT = "_rejected"
PAGE_SIZE = 400


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.path = root / "manifest.csv"
        with open(self.path, newline="") as fh:
            rd = csv.DictReader(fh)
            self.fields = list(rd.fieldnames)
            self.rows = list(rd)
        for col in ("reviewed", "suspect"):
            if col not in self.fields:
                self.fields.append(col)
                for r in self.rows:
                    r[col] = "0"
        self.by_file = {r["file"]: r for r in self.rows}
        self.undo = []
        (root / REJECT).mkdir(exist_ok=True)

    def save(self):
        tmp = self.path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, self.fields)
            wr.writeheader()
            wr.writerows(self.rows)
        tmp.replace(self.path)

    def counts(self):
        c = {k: [0, 0, 0] for k in CLASSES + [REJECT]}
        for r in self.rows:
            c.setdefault(r["label"], [0, 0, 0])
            c[r["label"]][0] += 1
            c[r["label"]][1] += r["reviewed"] == "1"
            c[r["label"]][2] += r["suspect"] == "1" and r["reviewed"] != "1"
        return c

    def items(self, label, page, only_unreviewed, only_suspect=False):
        rows = [r for r in self.rows if r["label"] == label
                and not (only_unreviewed and r["reviewed"] == "1")
                and not (only_suspect and r["suspect"] != "1")]
        rows.sort(key=lambda r: r["file"])
        sl = rows[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]
        return len(rows), [{k: r[k] for k in ("file", "ocr_char", "ocr_word", "source", "page", "reviewed", "suspect")}
                           for r in sl]

    def _move(self, row, label):
        old = row["file"]
        new = f"{label}/{Path(old).name}"
        shutil.move(self.root / old, self.root / new)
        del self.by_file[old]
        row["file"], row["label"] = new, label
        self.by_file[new] = row
        return old, new

    def move(self, files, label):
        with self.lock:
            done = []
            for f in files:
                row = self.by_file.get(f)
                if row and row["label"] != label:
                    old_label = row["label"]
                    _, new = self._move(row, label)
                    row["reviewed"] = "1"
                    done.append((new, old_label))
            if done:
                self.undo.append(("move", done))
                self.save()
            return len(done)

    def mark_reviewed(self, files):
        with self.lock:
            prev = [(f, self.by_file[f]["reviewed"]) for f in files if f in self.by_file]
            for f, _ in prev:
                self.by_file[f]["reviewed"] = "1"
            self.undo.append(("review", prev))
            self.save()
            return len(prev)

    def undo_last(self):
        with self.lock:
            if not self.undo:
                return 0
            kind, data = self.undo.pop()
            if kind == "move":
                for new, old_label in data:
                    row = self.by_file[new]
                    self._move(row, old_label)
                    row["reviewed"] = "0"
            else:
                for f, val in data:
                    self.by_file[f]["reviewed"] = val
            self.save()
            return len(data)


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/counts":
                return self.send(200, store.counts())
            if u.path == "/api/items":
                total, items = store.items(q["label"], int(q.get("page", 0)), q.get("unrev") == "1",
                                           q.get("susp") == "1")
                return self.send(200, {"total": total, "page_size": PAGE_SIZE, "items": items})
            if u.path.startswith("/img/"):
                rel = unquote(u.path[5:])
                p = (store.root / rel).resolve()
                if store.root.resolve() in p.parents and p.suffix == ".png" and p.exists():
                    return self.send(200, p.read_bytes(), "image/png")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == "/api/move":
                label = body["label"]
                if label not in CLASSES + [REJECT]:
                    return self.send(400, {"error": "bad label"})
                return self.send(200, {"moved": store.move(body["files"], label)})
            if self.path == "/api/reviewed":
                return self.send(200, {"marked": store.mark_reviewed(body["files"])})
            if self.path == "/api/undo":
                return self.send(200, {"undone": store.undo_last()})
            self.send(404, {"error": "not found"})

    return H


PAGE = r"""<!doctype html><html lang="de"><head><meta charset="utf-8">
<title>Zeichen-Review</title><style>
body{margin:0;font:14px system-ui,sans-serif;display:flex;height:100vh;background:#f4f4f2;color:#222}
#side{width:150px;overflow:auto;border-right:1px solid #ccc;background:#fff}
#side div{padding:3px 10px;cursor:pointer;display:flex;justify-content:space-between}
#side div.on{background:#2a5bd7;color:#fff}#side small{opacity:.7}
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#bar{padding:8px 12px;border-bottom:1px solid #ccc;background:#fff;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#grid{flex:1;overflow:auto;padding:10px;display:flex;flex-wrap:wrap;gap:4px;align-content:flex-start;user-select:none}
.t{width:64px;height:64px;background:#fff;border:2px solid #ddd;display:flex;align-items:center;justify-content:center;position:relative}
.t img{max-width:58px;max-height:58px;pointer-events:none}
.t.rev{border-color:#9c9}.t.sus{border-color:#e9a33a}.t.sel{border-color:#d33;background:#fee}
.t span{position:absolute;right:2px;bottom:0;font-size:10px;color:#888}
kbd{border:1px solid #bbb;border-radius:3px;padding:0 4px;background:#fafafa}
#msg{color:#2a5bd7}
</style></head><body>
<div id="side"></div>
<div id="main"><div id="bar">
<b id="title"></b><span id="info"></span>
<button id="prev">&larr;</button><button id="next">&rarr;</button>
<label><input type="checkbox" id="unrev"> nur ungeprüfte</label>
<label><input type="checkbox" id="susp"> nur verdächtige</label>
<button id="all">alle auswählen</button>
<button id="okpage">Seite geprüft &#10003;</button>
<span><kbd>A-Z/0-9</kbd> verschieben <kbd>Entf</kbd>/<kbd>x</kbd> verwerfen <kbd>u</kbd> rückgängig <kbd>Esc</kbd> Auswahl leeren</span>
<span id="msg"></span></div><div id="grid"></div></div>
<script>
const CL="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".split("").concat(["_rejected"]);
let label="A",page=0,total=0,ps=400,items=[],sel=new Set(),drag=null;
const $=id=>document.getElementById(id);
async function api(p,b){const r=await fetch(p,b?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)}:{});return r.json()}
async function side(){const c=await api("/api/counts");$("side").innerHTML=CL.map(k=>`<div data-l="${k}" class="${k==label?"on":""}"><span>${k=="_rejected"?"verworfen":k}</span><small>${c[k][2]?`<b style="color:#e9a33a">${c[k][2]}</b> `:""}${c[k][1]}/${c[k][0]}</small></div>`).join("");
 document.querySelectorAll("#side div").forEach(d=>d.onclick=()=>{label=d.dataset.l;page=0;load()})}
async function load(){sel.clear();const d=await api(`/api/items?label=${label}&page=${page}&unrev=${$("unrev").checked?1:0}&susp=${$("susp").checked?1:0}`);
 items=d.items;total=d.total;ps=d.page_size;const pages=Math.max(1,Math.ceil(total/ps));if(page>=pages&&page>0){page=pages-1;return load()}
 $("title").textContent=label=="_rejected"?"verworfen":label;$("info").textContent=`${total} Bilder · Seite ${page+1}/${pages}`;
 $("grid").innerHTML=items.map((it,i)=>`<div class="t ${it.reviewed=="1"?"rev":it.suspect=="1"?"sus":""}" data-i="${i}" title="OCR-Wort: ${it.ocr_word.replace(/"/g,"&quot;")}\nZeichen: ${it.ocr_char}\n${it.source} S.${it.page}"><img loading="lazy" src="/img/${encodeURIComponent(it.file).replace("%2F","/")}"><span>${it.ocr_char}</span></div>`).join("");
 side()}
function paint(){document.querySelectorAll(".t").forEach(t=>t.classList.toggle("sel",sel.has(+t.dataset.i)))}
$("grid").onmousedown=e=>{const t=e.target.closest(".t");if(!t)return;const i=+t.dataset.i;drag=!sel.has(i);drag?sel.add(i):sel.delete(i);paint()};
$("grid").onmouseover=e=>{if(drag===null||!e.buttons)return;const t=e.target.closest(".t");if(!t)return;const i=+t.dataset.i;drag?sel.add(i):sel.delete(i);paint()};
document.onmouseup=()=>drag=null;
function flash(s){$("msg").textContent=s;setTimeout(()=>$("msg").textContent="",2500)}
async function move(to){if(!sel.size)return;const files=[...sel].map(i=>items[i].file);const r=await api("/api/move",{files,label:to});flash(`${r.moved} → ${to=="_rejected"?"verworfen":to}`);load()}
document.onkeydown=async e=>{if(e.target.tagName=="INPUT"||e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key.toUpperCase();
 if(e.key=="Escape"){sel.clear();paint()}
 else if(e.key=="Delete"||e.key=="Backspace"||k=="X"&&sel.size){e.preventDefault();move("_rejected")}
 else if(k=="U"&&!sel.size){const r=await api("/api/undo",{});flash(`${r.undone} rückgängig`);load()}
 else if(k.length==1&&CL.includes(k)&&sel.size)move(k)};
$("prev").onclick=()=>{if(page>0){page--;load()}};$("next").onclick=()=>{if((page+1)*ps<total){page++;load()}};
$("unrev").onchange=$("susp").onchange=()=>{page=0;load()};$("all").onclick=()=>{items.forEach((_,i)=>sel.add(i));paint()};
$("okpage").onclick=async()=>{const files=items.filter((_,i)=>!sel.has(i)).map(it=>it.file);await api("/api/reviewed",{files});flash(`${files.length} als geprüft markiert`);
 if($("unrev").checked||$("susp").checked)load();else{if((page+1)*ps<total)page++;load()}};
load();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="extracted-data")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    store = Store(Path(a.data))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"Review-Tool: http://127.0.0.1:{a.port}  ({len(store.rows)} Bilder)  Strg+C zum Beenden")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
