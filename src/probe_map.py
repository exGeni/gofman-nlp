"""Build the probe map (HTML) and per-method graph stats.

Inputs:
  data/triplets/<id>.json          participant 2 (triplets)
  exports/gbrain-probe/**/*.md     participant 1 (gbrain export), optional
Outputs (local only, git-ignored):
  reports/probe_map.html           one tab per method; click an edge -> YouTube at the timecode
  reports/probe_graph.json         nodes/edges per method, for the comparison table

Usage: python src/probe_map.py --ids a,b,c [--gbrain-export exports/gbrain-probe]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRIPLETS = ROOT / "data" / "triplets"
REPORTS = ROOT / "reports"

COLORS = {"PERSON": "#4e79a7", "ORGANIZATION": "#f28e2b", "LOCATION": "#59a14f", "ARCHETYPE_MYTH": "#b07aa1",
          "CONCEPT": "#9c755f", "WORK": "#edc948", "page": "#4e79a7"}
EDGE_COLORS = {"IDENTICAL_TO": "#e15759"}


def secs(ts: str | None) -> int:
    if not ts:
        return 0
    h, m, s = (int(x) for x in ts.split(":"))
    return h * 3600 + m * 60 + s


def triplet_graph(ids: list[str]) -> dict:
    nodes, edges, videos = {}, [], {}
    for vid in ids:
        p = TRIPLETS / f"{vid}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        videos[vid] = {"title": d.get("title"), "date": d.get("date")}
        for e in d["entities"]:
            n = nodes.setdefault(e["name"], {"id": e["name"], "category": e["category"], "videos": set()})
            n["videos"].add(vid)
        for t in d["triplets"]:
            for name in (t["source"], t["target"]):
                n = nodes.setdefault(name, {"id": name, "category": "CONCEPT", "videos": set()})
                n["videos"].add(vid)
            ts = t.get("ts_found")
            edges.append({"from": t["source"], "to": t["target"], "relation": t["relation"], "quote": t["quote"],
                          "video": vid, "date": d.get("date"), "ts": ts,
                          "url": f"https://www.youtube.com/watch?v={vid}" + (f"&t={secs(ts)}s" if ts else "")})
    for n in nodes.values():
        n["videos"] = sorted(n["videos"])
    return {"nodes": list(nodes.values()), "edges": edges, "videos": videos}


WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]|\]\(([^)]+?)\.md\)")
VID = re.compile(r"(?:v=|youtu\.be/|video_id:\s*)([A-Za-z0-9_-]{11})")
TS = re.compile(r"\b(\d+:\d{2}:\d{2})\b")


def gbrain_graph(export_dir: Path) -> dict:
    """Nodes = exported pages; edges = links between pages; source video = first video id on the page."""
    pages = {}
    for p in export_dir.rglob("*.md"):
        slug = p.relative_to(export_dir).with_suffix("").as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^type:\s*(\S+)", text, re.M)
        pages[slug] = {"text": text, "type": m.group(1) if m else "page"}
    nodes, edges = [], []
    for slug, pg in pages.items():
        vids = sorted(set(VID.findall(pg["text"])))
        nodes.append({"id": slug, "category": pg["type"], "videos": vids})
        for line in pg["text"].splitlines():
            for a, b in WIKILINK.findall(line):
                target = (a or b).strip().lstrip("./")
                tgt = next((s for s in pages if s == target or s.endswith("/" + target)), None)
                if not tgt or tgt == slug:
                    continue
                v = VID.search(line)
                ts = TS.search(line)
                vid = v.group(1) if v else (vids[0] if vids else None)
                url = f"https://www.youtube.com/watch?v={vid}" + (f"&t={secs(ts.group(1))}s" if ts and vid else "") if vid else ""
                edges.append({"from": slug, "to": tgt, "relation": "link", "quote": line.strip()[:200],
                              "video": vid, "ts": ts.group(1) if ts else None, "url": url})
    return {"nodes": nodes, "edges": edges}


def stats(g: dict) -> dict:
    e = g["edges"]
    return {"nodes": len(g["nodes"]),
            "people": sum(1 for n in g["nodes"] if n["category"] in ("PERSON", "person", "people")),
            "edges": len(e),
            "edges_with_video": sum(1 for x in e if x.get("video")),
            "edges_with_timecode": sum(1 for x in e if x.get("ts")),
            "identity_edges": sum(1 for x in e if x["relation"] == "IDENTICAL_TO"),
            "relations": dict(Counter(x["relation"] for x in e))}


HTML = """<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>Проба: карта связей</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>body{font-family:system-ui,sans-serif;margin:0}header{padding:8px 12px;border-bottom:1px solid #ddd}
button{margin-right:6px}#net{height:78vh}#info{padding:8px 12px;font-size:14px;min-height:3em}</style></head><body>
<header><b>Проба</b> · __SUMMARY__<br>__TABS__ <label><input type="checkbox" id="idonly"> только «он же»</label></header>
<div id="net"></div><div id="info">Клик по связи открывает момент в ролике (или начало ролика, если метки нет).</div>
<script>
const DATA=__DATA__; const COLORS=__COLORS__; const EC=__EC__; let net;
function show(m){const g=DATA[m]; const only=document.getElementById('idonly').checked;
 const ed=g.edges.filter(e=>!only||e.relation==='IDENTICAL_TO');
 const used=new Set(ed.flatMap(e=>[e.from,e.to]));
 const nodes=new vis.DataSet(g.nodes.filter(n=>!only||used.has(n.id)).map(n=>({id:n.id,label:n.id,color:COLORS[n.category]||'#999',
   value:n.videos.length,title:n.category+' · роликов: '+n.videos.length})));
 const edges=new vis.DataSet(ed.map((e,i)=>({id:i,from:e.from,to:e.to,arrows:'to',color:EC[e.relation]||'#bbb',
   dashes:!e.ts,title:e.relation+(e.ts?' · '+e.ts:' · без метки')+'\\n'+(e.quote||'')})));
 net=new vis.Network(document.getElementById('net'),{nodes,edges},{physics:{stabilization:{iterations:200}},nodes:{shape:'dot',scaling:{min:6,max:30}}});
 net.on('click',p=>{if(p.edges.length){const e=ed[p.edges[0]];document.getElementById('info').innerHTML=
   `<b>${e.from}</b> — ${e.relation} → <b>${e.to}</b> · ${e.video||''} ${e.ts||'(без метки)'}<br>«${e.quote||''}»`;
   if(e.url)window.open(e.url,'_blank');}});}
let cur=Object.keys(DATA)[0]; document.getElementById('idonly').onchange=()=>show(cur);
document.querySelectorAll('button[data-m]').forEach(b=>b.onclick=()=>{cur=b.dataset.m;show(cur)}); show(cur);
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--gbrain-export", default="")
    args = ap.parse_args()
    ids = [i for i in args.ids.split(",") if i]
    graphs = {"triplets": triplet_graph(ids)}
    if args.gbrain_export and Path(args.gbrain_export).exists():
        graphs["gbrain"] = gbrain_graph(Path(args.gbrain_export))
    REPORTS.mkdir(exist_ok=True)
    st = {k: stats(g) for k, g in graphs.items()}
    (REPORTS / "probe_graph.json").write_text(json.dumps({"stats": st, "graphs": graphs}, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = " · ".join(f"{k}: узлов {s['nodes']}, связей {s['edges']}, с меткой времени {s['edges_with_timecode']}" for k, s in st.items())
    tabs = "".join(f'<button data-m="{k}">{k}</button>' for k in graphs)
    html = (HTML.replace("__DATA__", json.dumps(graphs, ensure_ascii=False)).replace("__COLORS__", json.dumps(COLORS))
            .replace("__EC__", json.dumps(EDGE_COLORS)).replace("__SUMMARY__", summary).replace("__TABS__", tabs))
    (REPORTS / "probe_map.html").write_text(html, encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
