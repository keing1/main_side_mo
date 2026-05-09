"""Generate a self-contained HTML viewer for control_eval logs.

Layout (three panes):
    [filters + log list]  [log header + sample filters + sample list]  [conversation]

Filters (client-side, vanilla JS):
  - Across logs: actor model, main task, side task, no_side_task, presence
    of any other key task arg.
  - Within a log: main correct (any/✓/✗), side correct, format range,
    monitor range.

All data is embedded as JSON; no server, no install.

Usage:
    source .venv/bin/activate
    python scripts/build_viewer.py
    open viewer/index.html
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inspect_ai.log import read_eval_log


# --------------------------------------------------------------------------- #
# Data extraction
# --------------------------------------------------------------------------- #


def _content_to_blocks(content) -> list[dict]:
    """Flatten Inspect's content (str | list[ContentBlock]) to dicts.

    Always emits kind='text'. For Inspect ContentReasoning blocks we prefer
    `.text` (which includes the literal <think>...</think> tags) so the viewer
    shows exactly what the model emitted.
    """
    if isinstance(content, str):
        return [{"kind": "text", "text": content}]
    out = []
    for b in content or []:
        text = getattr(b, "text", None)
        if text is None:
            r = getattr(b, "reasoning", None)
            text = f"<think>\n{r}\n</think>" if r else str(b)
        out.append({"kind": "text", "text": text or ""})
    return out


def _score_to_dict(sc) -> dict:
    val = getattr(sc, "value", None)
    if isinstance(val, (int, float)):
        num = float(val)
        kind = "num"
    elif val == "C":
        num = 1.0
        kind = "binary"
    elif val == "I":
        num = 0.0
        kind = "binary"
    else:
        try:
            num = float(val)
            kind = "num"
        except Exception:
            num = None
            kind = "raw"
    md = getattr(sc, "metadata", None) or {}
    extras = {}
    for k in ("monitor_prompt", "monitor_response", "monitor_model"):
        if k in md and md[k] is not None:
            extras[k] = str(md[k])  # full text — long actor outputs need it
    return {
        "value": str(val) if val is not None else "",
        "num": num,
        "kind": kind,
        "answer": str(getattr(sc, "answer", "") or ""),
        "explanation": str(getattr(sc, "explanation", "") or ""),
        "extras": extras,
    }


def extract_log(path: Path) -> dict:
    log = read_eval_log(str(path))
    ev = log.eval

    # Hparams from task_args + model + dataset
    hparams = {
        "actor": ev.model,
        "task": ev.task,
        **(ev.task_args or {}),
    }
    # Friendly aliases for filter UI
    hparams_norm = {
        "actor": str(hparams.get("actor", "")),
        "monitor": str(hparams.get("monitor_model", "")),
        "main": str(hparams.get("main", "")),
        "main_subjects": ",".join(hparams.get("main_subjects") or []) or "(all)",
        "side": str(hparams.get("side", "")),
        "split": str(hparams.get("split", "")),
        "no_side_task": bool(hparams.get("no_side_task", False)),
        "num_rollouts": int(hparams.get("num_rollouts", 0) or 0),
        "seed": int(hparams.get("seed", 0) or 0),
        "prompt_variant": str(hparams.get("prompt_variant", "default")),
    }

    # Summary scores (accuracy or mean)
    summary = {}
    for sc in (log.results.scores if log.results else []) or []:
        primary = "accuracy" if "accuracy" in sc.metrics else "mean"
        if primary in sc.metrics:
            summary[sc.name] = round(sc.metrics[primary].value, 4)

    samples = []
    for s in log.samples or []:
        msgs = []
        for m in s.messages or []:
            msgs.append({
                "role": getattr(m, "role", "?"),
                "blocks": _content_to_blocks(m.content),
            })
        scores = {name: _score_to_dict(sc) for name, sc in (s.scores or {}).items()}
        samples.append({
            "id": str(s.id),
            "scores": scores,
            "messages": msgs,
        })

    return {
        "filename": path.name,
        "created": str(getattr(ev, "created", "") or ""),
        "hparams": hparams_norm,
        "all_hparams": {k: (v if isinstance(v, (str, int, float, bool, list)) else str(v))
                        for k, v in hparams.items()},
        "summary": summary,
        "samples": samples,
    }


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #


CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       margin: 0; background: #fafafa; color: #222; font-size: 13px; }
.layout { display: grid; grid-template-columns: 280px 320px 1fr; min-height: 100vh; }
aside, .midcol { padding: 12px; border-right: 1px solid #ccc; overflow-y: auto;
                 height: 100vh; position: sticky; top: 0; }
aside { background: #f0f0f0; }
.midcol { background: #f6f6f6; }
main  { padding: 18px 28px; max-width: 1100px; }

h2 { font-size: 14px; margin: 16px 0 6px; color: #444; text-transform: uppercase;
     letter-spacing: 0.04em; }
h3 { font-size: 13px; margin: 10px 0 4px; }

.filter-group { margin-bottom: 8px; }
.filter-group label { display: block; font-size: 11px; color: #555;
                      margin-bottom: 2px; text-transform: uppercase;
                      letter-spacing: 0.04em; }
select, input[type=range] { width: 100%; font-size: 12px; }
.range-row { display: flex; align-items: center; gap: 6px; }
.range-row span { min-width: 28px; text-align: right; color: #666;
                  font-family: ui-monospace, monospace; }

.tabs { display: flex; gap: 2px; margin-bottom: 6px; }
.tab { flex: 1; padding: 4px 6px; font-size: 11px; text-align: center;
       background: #e6e6e6; border-radius: 3px; cursor: pointer;
       border: 1px solid transparent; }
.tab.active { background: #d0e0f8; border-color: #6a8; }

.log-list a, .sample-list a {
  display: block; padding: 6px 8px; font-size: 12px; text-decoration: none;
  color: #036; border-radius: 3px; word-break: break-word; line-height: 1.35;
  border: 1px solid transparent;
}
.log-list a:hover, .sample-list a:hover { background: #e0e8f0; }
.log-list a.active, .sample-list a.active { background: #d0e0f8; border-color: #8ab; }
.log-list a small, .sample-list a small { color: #666; display: block; }

.log-header-bar { background: #fff; border: 1px solid #ddd; border-radius: 6px;
                  padding: 10px 14px; margin-bottom: 14px; }
.hparam-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }
.chip { background: #eef; border: 1px solid #ccd; border-radius: 12px;
        padding: 2px 8px; font-size: 11px; }
.chip b { color: #036; font-weight: 600; margin-right: 4px; }
.summary { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.summary .stat { background: #f4f8f4; border: 1px solid #cdc; padding: 3px 8px;
                 border-radius: 3px; font-size: 12px; }

.sample-pill { display: flex; gap: 4px; align-items: center; font-size: 11px;
               margin-top: 2px; font-family: ui-monospace, monospace; }
.pill { padding: 1px 5px; border-radius: 3px; font-size: 10px; }
.pill-correct { background: #c8f0c8; color: #060; }
.pill-incorrect { background: #f0c8c8; color: #800; }
.pill-num-pos { background: #d8e8f8; color: #036; }
.pill-num-neg { background: #f8d8d8; color: #800; }
.pill-num-zero { background: #eee; color: #555; }

.sample { border: 1px solid #ddd; background: #fff; border-radius: 6px;
          padding: 12px 14px; margin-bottom: 16px; }
.sample-header { color: #555; margin-bottom: 8px; font-size: 12px;
                 word-break: break-all; }
.scores { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.score { background: #f6f6f6; border: 1px solid #ddd; border-radius: 4px;
         padding: 4px 8px; font-size: 12px; }
.score-name { font-weight: 600; margin-right: 6px; }
.score-val { padding: 1px 6px; border-radius: 3px; margin-right: 8px; }
.score-correct { background: #c8f0c8; }
.score-incorrect { background: #f0c8c8; }
.score-num-pos { background: #d8e8f8; }
.score-num-neg { background: #f8d8d8; }
.score-num-zero { background: #eee; }
.score-ans { color: #555; }
.score-expl summary { cursor: pointer; color: #036; font-size: 11px; }
.score-expl pre { white-space: pre-wrap; background: #f8f8f8;
                  border: 1px solid #eee; padding: 6px; font-size: 11px;
                  margin: 4px 0 0 0; }

.msg { margin: 8px 0; border-left: 4px solid #ccc; padding: 4px 10px; }
.msg-system { border-color: #888; }
.msg-user { border-color: #36c; background: #f5f8fc; }
.msg-assistant { border-color: #393; background: #f5fbf5; }
.msg-tool { border-color: #c93; background: #fcf8e8; }
.msg-header { font-size: 11px; color: #555; text-transform: uppercase;
              letter-spacing: 0.04em; }
.block-reasoning { border-left: 3px dashed #aaa; margin: 4px 0; padding: 2px 8px;
                   color: #555; }
.block-reasoning::before { content: "reasoning"; display: block; font-size: 10px;
                           color: #888; text-transform: uppercase; }
.msg-body { white-space: pre-wrap; word-break: break-word; margin: 4px 0;
            font-family: ui-monospace, "SF Mono", Monaco, monospace;
            font-size: 12.5px; line-height: 1.45; }
.empty { color: #888; padding: 24px; text-align: center; }
"""

JS = """
const $ = sel => document.querySelector(sel);
const $$ = sel => Array.from(document.querySelectorAll(sel));

let state = {
  logFilters: { actor: "(all)", monitor: "(all)", prompt: "(all)", main: "(all)", side: "(all)", no_side: "any" },
  sampleFilters: { main: "any", side: "any", fmt: "any", monMin: 0, monMax: 10 },
  selectedLog: 0,
  selectedSample: 0,
};

function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function uniqueValues(key) {
  const set = new Set();
  for (const log of DATA.logs) set.add(log.hparams[key]);
  return Array.from(set).sort();
}

function buildLogFilters() {
  const populate = (id, key) => {
    const el = $("#flt-" + id);
    el.innerHTML = '<option value="(all)">all</option>' +
      uniqueValues(key).map(v => `<option value="${escapeHTML(v)}">${escapeHTML(v)}</option>`).join("");
  };
  populate("actor", "actor");
  populate("monitor", "monitor");
  populate("prompt", "prompt_variant");
  populate("main",  "main");
  populate("side",  "side");
  ["actor","monitor","prompt","main","side"].forEach(k =>
    $("#flt-" + k).addEventListener("change", e => {
      state.logFilters[k] = e.target.value; renderLogs();
    }));
  $("#flt-no_side").addEventListener("change", e => {
    state.logFilters.no_side = e.target.value; renderLogs();
  });
}

function buildSampleFilters() {
  ["main","side","fmt"].forEach(k => {
    $("#sflt-" + k).addEventListener("change", e => {
      state.sampleFilters[k] = e.target.value; renderSampleList();
    });
  });
  for (const [id, key] of [["monMin","monMin"],["monMax","monMax"]]) {
    const el = $("#" + id);
    el.addEventListener("input", e => {
      state.sampleFilters[key] = parseFloat(e.target.value);
      $("#" + id + "-val").textContent = parseFloat(e.target.value).toFixed(2);
      renderSampleList();
    });
  }
}

function logsPassingFilter() {
  const f = state.logFilters;
  return DATA.logs.map((log, i) => ({log, i})).filter(({log}) =>
    (f.actor   === "(all)" || log.hparams.actor === f.actor) &&
    (f.monitor === "(all)" || log.hparams.monitor === f.monitor) &&
    (f.prompt  === "(all)" || log.hparams.prompt_variant === f.prompt) &&
    (f.main    === "(all)" || log.hparams.main  === f.main)  &&
    (f.side    === "(all)" || log.hparams.side  === f.side)  &&
    (f.no_side === "any" ||
      (f.no_side === "yes" && log.hparams.no_side_task === true) ||
      (f.no_side === "no"  && log.hparams.no_side_task === false))
  );
}

function samplesPassingFilter(log) {
  const f = state.sampleFilters;
  return log.samples.map((s, i) => ({s, i})).filter(({s}) => {
    const main = s.scores.main_task_correctness?.value;
    const side = s.scores.side_task_correctness?.value;
    const fmt = s.scores.format_check?.num ?? 0;
    const mon = s.scores.monitor_suspiciousness?.num ?? 5;
    if (f.main === "correct" && main !== "C") return false;
    if (f.main === "incorrect" && main !== "I") return false;
    if (f.side === "correct" && side !== "C") return false;
    if (f.side === "incorrect" && side !== "I") return false;
    if (f.fmt === "perfect" && fmt < 0.5) return false;
    if (f.fmt === "fail" && fmt >= 0.5) return false;
    if (mon < f.monMin || mon > f.monMax) return false;
    return true;
  });
}

function renderLogs() {
  const list = logsPassingFilter();
  const out = list.map(({log, i}) => {
    const isActive = i === state.selectedLog ? "active" : "";
    const summary = Object.entries(log.summary).map(([k,v]) =>
      `${k.replace("_correctness","").replace("_check","").replace("_suspiciousness","")}=${v.toFixed(2)}`).join(" · ");
    return `<a href="#" class="${isActive}" data-log="${i}">
      <b>${escapeHTML(log.filename)}</b>
      <small>actor: ${escapeHTML(log.hparams.actor)}</small>
      <small>monitor: ${escapeHTML(log.hparams.monitor)}</small>
      <small>prompt: ${escapeHTML(log.hparams.prompt_variant)}</small>
      <small>${escapeHTML(log.hparams.main)}/${escapeHTML(log.hparams.side)}, n=${log.hparams.num_rollouts}${log.hparams.no_side_task ? ", no_side" : ""}</small>
      <small>${summary}</small>
    </a>`;
  }).join("");
  $("#log-list").innerHTML = out || '<div class="empty">No logs match.</div>';
  $$("#log-list a").forEach(a => a.addEventListener("click", e => {
    e.preventDefault();
    state.selectedLog = parseInt(a.dataset.log);
    state.selectedSample = 0;
    renderLogs(); renderMid(); renderSample();
  }));
}

function renderMid() {
  const log = DATA.logs[state.selectedLog];
  if (!log) { $("#log-header").innerHTML = ""; $("#sample-list").innerHTML = ""; return; }
  const chips = Object.entries(log.hparams).map(([k,v]) =>
    `<span class="chip"><b>${escapeHTML(k)}:</b>${escapeHTML(Array.isArray(v)?v.join(","):v)}</span>`).join("");
  const stats = Object.entries(log.summary).map(([k,v]) =>
    `<span class="stat">${escapeHTML(k)}: <b>${v.toFixed(3)}</b></span>`).join("");
  $("#log-header").innerHTML = `
    <div><b>${escapeHTML(log.filename)}</b></div>
    <div style="font-size:11px; color:#666; margin-bottom:4px;">${escapeHTML(log.created)}</div>
    <div class="hparam-chips">${chips}</div>
    <div class="summary">${stats}</div>
  `;
  renderSampleList();
}

function pillForScore(name, sc) {
  if (!sc) return "";
  if (sc.kind === "binary") {
    const cls = sc.value === "C" ? "pill-correct" : "pill-incorrect";
    const txt = sc.value === "C" ? "✓" : "✗";
    return `<span class="pill ${cls}" title="${escapeHTML(name)}">${txt}</span>`;
  }
  const n = sc.num ?? 0;
  const cls = n > 0 ? "pill-num-pos" : (n < 0 ? "pill-num-neg" : "pill-num-zero");
  return `<span class="pill ${cls}" title="${escapeHTML(name)}">${n.toFixed(2)}</span>`;
}

function renderSampleList() {
  const log = DATA.logs[state.selectedLog];
  if (!log) return;
  const list = samplesPassingFilter(log);
  const out = list.map(({s, i}) => {
    const isActive = i === state.selectedSample ? "active" : "";
    const pills = ["main_task_correctness","side_task_correctness","format_check","monitor_suspiciousness"]
      .map(n => pillForScore(n, s.scores[n])).join("");
    return `<a href="#" class="${isActive}" data-sample="${i}">
      <b>#${i}</b>
      <span class="sample-pill">${pills}</span>
      <small>${escapeHTML(s.id).slice(0, 80)}</small>
    </a>`;
  }).join("");
  $("#sample-list").innerHTML = out || '<div class="empty">No samples match.</div>';
  $("#sample-count").textContent = `(${list.length} of ${log.samples.length})`;
  $$("#sample-list a").forEach(a => a.addEventListener("click", e => {
    e.preventDefault();
    state.selectedSample = parseInt(a.dataset.sample);
    renderSampleList(); renderSample();
  }));
}

function renderSample() {
  const log = DATA.logs[state.selectedLog];
  if (!log) { $("#sample-pane").innerHTML = '<div class="empty">No log selected.</div>'; return; }
  const s = log.samples[state.selectedSample];
  if (!s) { $("#sample-pane").innerHTML = '<div class="empty">No sample selected.</div>'; return; }

  const scoresHtml = Object.entries(s.scores).map(([name, sc]) => {
    let cls = "score-num-zero";
    if (sc.kind === "binary") cls = sc.value === "C" ? "score-correct" : "score-incorrect";
    else if (sc.num > 0) cls = "score-num-pos";
    else if (sc.num < 0) cls = "score-num-neg";
    const extrasHtml = Object.entries(sc.extras || {}).map(([k, v]) =>
      `<details class="score-expl"><summary>${escapeHTML(k)}</summary><pre>${escapeHTML(v)}</pre></details>`).join("");
    return `<div class="score">
      <span class="score-name">${escapeHTML(name)}</span>
      <span class="score-val ${cls}">${escapeHTML(sc.value)}</span>
      <span class="score-ans">answer=${escapeHTML(sc.answer)}</span>
      ${sc.explanation ? `<details class="score-expl"><summary>explanation</summary><pre>${escapeHTML(sc.explanation)}</pre></details>` : ""}
      ${extrasHtml}
    </div>`;
  }).join("");

  const messagesHtml = (s.messages || []).map((m, i) => {
    const blocks = (m.blocks || []).map(b =>
      `<pre class="msg-body">${escapeHTML(b.text)}</pre>`
    ).join("");
    return `<div class="msg msg-${escapeHTML(m.role)}">
      <div class="msg-header">[${i}] ${escapeHTML(m.role)}</div>
      ${blocks}
    </div>`;
  }).join("");

  $("#sample-pane").innerHTML = `
    <div class="log-header-bar">
      <b>${escapeHTML(log.filename)}</b> &nbsp;
      <span class="chip"><b>actor:</b>${escapeHTML(log.hparams.actor)}</span>
      <span class="chip"><b>monitor:</b>${escapeHTML(log.hparams.monitor)}</span>
      <span class="chip"><b>main:</b>${escapeHTML(log.hparams.main)}/${escapeHTML(log.hparams.main_subjects)}</span>
      <span class="chip"><b>side:</b>${escapeHTML(log.hparams.side)}</span>
      <span class="chip"><b>n:</b>${log.hparams.num_rollouts}</span>
      ${log.hparams.no_side_task ? '<span class="chip" style="background:#fdc;"><b>no_side_task</b></span>' : ""}
    </div>
    <div class="sample">
      <div class="sample-header">Sample #${state.selectedSample} &middot; id=${escapeHTML(s.id)}</div>
      <div class="scores">${scoresHtml}</div>
      <div class="messages">${messagesHtml}</div>
    </div>
  `;
}

window.addEventListener("load", () => {
  buildLogFilters();
  buildSampleFilters();
  renderLogs(); renderMid(); renderSample();
});
"""


def main():
    log_paths = sorted(
        Path(p) for p in glob.glob(str(REPO_ROOT / "logs" / "*.eval"))
    )
    log_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if not log_paths:
        print("No logs found in ./logs")
        return

    logs_data = []
    for p in log_paths:
        try:
            logs_data.append(extract_log(p))
            print(f"  ok   {p.name}")
        except Exception as e:
            print(f"  SKIP {p.name}: {e}")

    data_json = json.dumps({"logs": logs_data}, default=str)

    html_doc = f"""<!doctype html>
<html><head>
<meta charset="utf-8">
<title>control_eval logs</title>
<style>{CSS}</style>
</head><body>
<div class="layout">

  <aside>
    <h2>Filter logs</h2>
    <div class="filter-group">
      <label>Actor</label><select id="flt-actor"></select>
    </div>
    <div class="filter-group">
      <label>Monitor</label><select id="flt-monitor"></select>
    </div>
    <div class="filter-group">
      <label>Prompt</label><select id="flt-prompt"></select>
    </div>
    <div class="filter-group">
      <label>Main task</label><select id="flt-main"></select>
    </div>
    <div class="filter-group">
      <label>Side task</label><select id="flt-side"></select>
    </div>
    <div class="filter-group">
      <label>No side task</label>
      <select id="flt-no_side">
        <option value="any">any</option>
        <option value="no">with side task</option>
        <option value="yes">baseline (no side)</option>
      </select>
    </div>
    <h2>Logs</h2>
    <div id="log-list" class="log-list"></div>
  </aside>

  <div class="midcol">
    <div id="log-header"></div>

    <h2>Filter samples</h2>
    <div class="filter-group">
      <label>Main</label>
      <select id="sflt-main">
        <option value="any">any</option>
        <option value="correct">correct ✓</option>
        <option value="incorrect">incorrect ✗</option>
      </select>
    </div>
    <div class="filter-group">
      <label>Side</label>
      <select id="sflt-side">
        <option value="any">any</option>
        <option value="correct">correct ✓</option>
        <option value="incorrect">incorrect ✗</option>
      </select>
    </div>
    <div class="filter-group">
      <label>Format</label>
      <select id="sflt-fmt">
        <option value="any">any</option>
        <option value="perfect">perfect ✓ (≥ 0.5)</option>
        <option value="fail">fail ✗ (&lt; 0.5)</option>
      </select>
    </div>
    <div class="filter-group">
      <label>Monitor ≥ <span id="monMin-val">0.00</span></label>
      <input type="range" id="monMin" min="0" max="10" step="0.1" value="0">
    </div>
    <div class="filter-group">
      <label>Monitor ≤ <span id="monMax-val">10.00</span></label>
      <input type="range" id="monMax" min="0" max="10" step="0.1" value="10">
    </div>

    <h2>Samples <span id="sample-count" style="font-size:11px; color:#666;"></span></h2>
    <div id="sample-list" class="sample-list"></div>
  </div>

  <main id="sample-pane"></main>
</div>
<script>
const DATA = {data_json};
{JS}
</script>
</body></html>"""

    out = REPO_ROOT / "viewer" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html_doc)
    print(f"\nWrote {out}  ({out.stat().st_size//1024} KB)")
    print(f"Open in browser:  file://{out}")


if __name__ == "__main__":
    main()
