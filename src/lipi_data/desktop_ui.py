"""Inline HTML/CSS/JS for the Lipi Data desktop app (loaded by pywebview).

Kept dependency-free and fully offline: no external fonts, scripts or images.
"""

from __future__ import annotations

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lipi Data</title>
<style>
:root{
  --bg:#f4f0e6; --panel:#fffdf8; --ink:#1d2433; --muted:#6b7280; --line:#e6dfd2;
  --accent:#c2410c; --accent-2:#0f766e; --shadow:0 10px 30px rgba(31,36,48,.08);
  --radius:16px;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{
  font-family:"Segoe UI","Nirmala UI","Noto Sans","Noto Sans Devanagari","Noto Sans Tamil",
    "Noto Sans Bengali","Noto Sans Kannada","Noto Sans Telugu","Noto Sans Gujarati",
    "Noto Sans Gurmukhi","Noto Sans Malayalam","Noto Sans Oriya",sans-serif;
  background:var(--bg); color:var(--ink); overflow:hidden;
}
.tricolor{height:4px;background:linear-gradient(90deg,#f97316 0 33%,#ffffff 33% 66%,#16a34a 66% 100%)}
#app{height:calc(100vh - 4px);display:flex;flex-direction:column}
.topbar{
  display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding:14px 28px;background:rgba(255,253,248,.92);border-bottom:1px solid var(--line);
  flex:none;
}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.logo{
  width:42px;height:42px;border-radius:12px;flex:none;
  background:linear-gradient(135deg,#c2410c,#f59e0b);color:#fff;
  display:flex;align-items:center;justify-content:center;
  font-weight:700;font-size:22px;box-shadow:0 6px 16px rgba(194,65,12,.28);
  font-family:"Nirmala UI","Segoe UI",sans-serif;
}
.logo.big{width:64px;height:64px;font-size:34px;border-radius:18px;margin:0 auto 14px}
.brand-name{font-size:19px;font-weight:700;letter-spacing:-.2px}
.brand-sub{font-size:12.5px;color:var(--muted);margin-top:1px}
.pill{
  display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:600;
  color:#14532d;background:#ecfdf3;border:1px solid #bbf7d0;padding:7px 12px;
  border-radius:999px;white-space:nowrap;flex:none;
}
.pill .dot{width:8px;height:8px;border-radius:50%;background:#22c55e;box-shadow:0 0 0 3px rgba(34,197,94,.18)}
.pill.busy{color:#7c2d12;background:#fff7ed;border-color:#fed7aa}
.pill.busy .dot{background:#f97316;animation:pulse 1s infinite}
.pill.error{color:#991b1b;background:#fef2f2;border-color:#fecaca}
.pill.error .dot{background:#ef4444}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}

.layout{
  flex:1;overflow:auto;width:100%;max-width:1280px;margin:0 auto;
  padding:24px 28px 14px;display:grid;grid-template-columns:minmax(0,1fr) 320px;
  gap:22px;align-items:start;
}
.content{min-width:0}
.search-card{
  background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
  box-shadow:var(--shadow);padding:18px;
}
.search-row{display:flex;gap:10px}
#query{
  flex:1;min-width:0;border:1.5px solid #d8cfc0;background:#fff;border-radius:12px;
  padding:13px 15px;font-size:16px;color:var(--ink);outline:none;font-family:inherit;
  transition:border-color .15s, box-shadow .15s;
}
#query:focus{border-color:#c2410c;box-shadow:0 0 0 4px rgba(194,65,12,.12)}
#query::placeholder{color:#9aa0aa}
.topk{
  border:1.5px solid #d8cfc0;border-radius:12px;background:#fff;padding:0 8px;
  font-family:inherit;font-size:13.5px;color:#374151;outline:none;cursor:pointer;
}
.topk:focus{border-color:#c2410c}
.primary{
  background:linear-gradient(135deg,#c2410c,#ea580c);color:#fff;border:none;border-radius:12px;
  padding:0 22px;font-size:15px;font-weight:700;cursor:pointer;font-family:inherit;
  box-shadow:0 6px 14px rgba(194,65,12,.24);transition:transform .08s, filter .15s;white-space:nowrap;
}
.primary:hover{filter:brightness(1.06)}
.primary:active{transform:translateY(1px)}
.primary:disabled{opacity:.55;cursor:default;filter:none}
.examples{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:14px}
.examples .try{font-size:12px;color:var(--muted);margin-right:2px}
.chip{
  border:1px solid var(--line);background:#fff;border-radius:999px;padding:6px 11px;
  font-size:12.5px;cursor:pointer;color:#374151;font-family:inherit;transition:all .12s;
  max-width:100%;
}
.chip:hover{border-color:#fdba74;background:#fff7ed;color:#9a3412}
.chip .lang{font-weight:700;color:#9a3412;margin-right:5px}
.chip .q{display:inline-block;max-width:215px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;vertical-align:bottom}

.notice{
  display:flex;align-items:flex-start;gap:10px;padding:11px 14px;border-radius:12px;
  margin-top:14px;font-size:13.5px;line-height:1.45;border:1px solid;
}
.notice.error{background:#fef2f2;border-color:#fecaca;color:#991b1b}
.notice.success{background:#ecfdf5;border-color:#a7f3d0;color:#065f46}
.notice.info{background:#eff6ff;border-color:#bfdbfe;color:#1e40af}
.notice.hidden{display:none}

#results-head{margin-top:18px}
.analysis-card{
  background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
  padding:14px 16px;box-shadow:0 4px 14px rgba(31,36,48,.04);
}
.chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.badge{font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;background:#f1ede3;color:#4b5563}
.badge.lang{background:#ffedd5;color:#9a3412}
.badge.code{background:#ccfbf1;color:#115e59}
.badge.style{background:#e0e7ff;color:#3730a3}
.badge.time{margin-left:auto;background:#f3f4f6;color:#6b7280;font-weight:500}
.qline{margin-top:10px;font-size:14px;color:#374151;word-break:break-word}
.qline b{color:var(--ink)}
.translit{
  margin-top:8px;display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline;
  font-size:14px;background:#f0fdfa;border:1px solid #ccfbf1;border-radius:10px;
  padding:8px 11px;color:#115e59;
}
.translit .tl-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;opacity:.75}
.translit .tl-text{font-weight:600;font-size:15px}
.translit.none{background:#faf8f2;border-color:var(--line);color:var(--muted);font-size:12.5px;padding:7px 11px}

#results{display:flex;flex-direction:column;gap:12px;margin-top:12px}
.result-card{
  background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
  padding:16px 18px;box-shadow:0 6px 18px rgba(31,36,48,.05);animation:rise .2s ease both;
}
@keyframes rise{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.result-head{display:flex;align-items:center;gap:12px}
.rank{
  width:34px;height:34px;border-radius:10px;background:#ffedd5;color:#9a3412;
  font-weight:800;display:flex;align-items:center;justify-content:center;font-size:14px;flex:none;
}
.result-title-wrap{flex:1;min-width:0}
.result-title{font-weight:700;font-size:15.5px;line-height:1.3}
.result-sub{font-size:11.5px;color:var(--muted);margin-top:2px;word-break:break-word}
.mono{font-family:"Cascadia Mono","Consolas",monospace}
.score-badge{
  font-weight:800;font-size:15px;color:#0f766e;background:#f0fdfa;border:1px solid #99f6e4;
  padding:5px 10px;border-radius:10px;white-space:nowrap;
}
.score-bars{display:flex;flex-wrap:wrap;gap:8px 20px;margin:11px 0 10px;padding-left:46px}
.score-part{display:flex;align-items:center;gap:7px;font-size:11.5px;color:var(--muted)}
.score-part span{width:38px;text-transform:uppercase;letter-spacing:.04em;font-weight:600;font-size:10.5px}
.score-part b{width:38px;color:#374151;font-weight:600;text-align:right;font-variant-numeric:tabular-nums}
.bar{width:92px;height:6px;border-radius:99px;background:#efe9dd;overflow:hidden}
.bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#0f766e,#14b8a6)}
.score-part.lex .bar i{background:linear-gradient(90deg,#c2410c,#f59e0b)}
.result-text{
  margin:0;padding-left:46px;font-size:14.5px;line-height:1.68;color:#2b3242;
  white-space:pre-wrap;word-break:break-word;
}

.answer-card{
  background:linear-gradient(180deg,#fffdf8 0%,#fffaf0 100%);
  border:1px solid #f1d9b5;border-left:5px solid var(--accent);
  border-radius:var(--radius);padding:18px 20px 16px;margin-top:14px;
  box-shadow:0 8px 24px rgba(194,65,12,.08);animation:rise .2s ease both;
}
.answer-head{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.answer-kicker{font-size:11.5px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#9a3412}
.answer-mode{font-size:11.5px;font-weight:700;padding:3px 9px;border-radius:999px;background:#ffedd5;color:#9a3412}
.badge.corr{background:#fee2e2;color:#991b1b;border:1px solid #fecaca}
.answer-source{
  display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px;
  background:#fff7ed;border:1px solid #fed7aa;border-radius:11px;padding:8px 11px;
  font-size:13px;line-height:1.45;
}
.answer-source .src-label{font-size:10.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#9a3412}
.answer-source .src-title{font-weight:700;color:var(--ink)}
.answer-source .src-cite{color:#6b5b45;font-size:12.5px}
.source-link{
  border:1px solid #fdba74;background:#fff;color:#9a3412;border-radius:8px;
  padding:4px 9px;font-size:12px;font-weight:700;cursor:pointer;font-family:inherit;
  white-space:nowrap;transition:all .12s;
}
.source-link:hover{background:#ffedd5;border-color:#fb923c}
.answer-summary{font-size:16px;line-height:1.72;margin:12px 0 4px;color:#1f2937;word-break:break-word}
.answer-direct{
  display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-top:12px;
  background:#ecfdf5;border:1px solid #a7f3d0;border-radius:12px;padding:10px 13px;
}
.answer-direct .direct-label{
  font-size:10.5px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:#047857;
}
.answer-direct .direct-value{font-size:19px;font-weight:800;color:#064e3b;word-break:break-word}
.sections-list{display:flex;flex-wrap:wrap;gap:6px}
.section-chip{
  font-size:12px;font-weight:600;color:#4b5563;background:#f1ede3;border:1px solid #e6dfd2;
  border-radius:999px;padding:4px 10px;
}
mark.answer-mark{
  background:linear-gradient(180deg,transparent 42%,#fde68a 42%);color:inherit;
  padding:0 2px;border-radius:3px;font-weight:650;
}
.cite-ref{
  display:inline-block;font-size:11px;font-weight:800;color:#9a3412;background:#ffedd5;
  border-radius:6px;padding:0 5px;margin-left:3px;vertical-align:super;line-height:1.5;
  cursor:pointer;border:none;font-family:inherit;
}
.cite-ref:hover{background:#fed7aa}
.answer-section-title{
  font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;
  color:#8a8172;margin:14px 0 6px;
}
.answer-list{margin:0;padding-left:20px;font-size:14px;line-height:1.62;color:#2b3242;display:flex;flex-direction:column;gap:6px}
.answer-list li::marker{color:#c2410c;font-weight:700}
.answer-list .item-cite{font-size:11.5px;color:#9a3412;font-weight:700;margin-left:4px;white-space:nowrap}
.answer-table-wrap{overflow-x:auto;margin-top:6px;border:1px solid var(--line);border-radius:11px;background:#fff}
table.answer-table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.45}
table.answer-table th{
  text-align:left;background:#faf5ea;color:#5b5346;font-size:11px;letter-spacing:.04em;
  text-transform:uppercase;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;
}
table.answer-table td{padding:8px 10px;border-bottom:1px solid #f1ece2;vertical-align:top}
table.answer-table tr:last-child td{border-bottom:none}
table.answer-table tr.hl td{background:#fef3c7;font-weight:650;color:#1f2937}
table.answer-table tr.hl td:first-child{box-shadow:inset 3px 0 0 #c2410c}
.answer-table-note{font-size:11.5px;color:var(--muted);margin-top:6px}
.answer-sources{margin:6px 0 0;padding-left:18px;font-size:12.5px;line-height:1.55;color:#4b5563;display:flex;flex-direction:column;gap:4px}
.answer-sources li::marker{color:#9a3412;font-weight:700}
.answer-sources .src-link-btn{margin-left:6px}
.result-citation{font-size:12px;color:#6b5b45;margin-top:3px;word-break:break-word}
.result-badges{display:flex;flex-wrap:wrap;gap:6px;margin:9px 0 0;padding-left:46px}
.result-text mark{background:#fde68a;color:inherit;border-radius:3px;padding:0 2px;font-weight:600}
.result-text .table-line{font-family:"Cascadia Mono","Consolas",monospace;font-size:12.5px;color:#374151}
.result-actions{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 0;padding-left:46px}

.dropzone{
  position:fixed;inset:0;z-index:80;display:flex;align-items:center;justify-content:center;
  background:rgba(244,240,230,.9);backdrop-filter:blur(2px);pointer-events:none;
}
.dropzone-card{
  background:var(--panel);border:2.5px dashed #c2410c;border-radius:22px;
  padding:34px 46px;text-align:center;box-shadow:var(--shadow);max-width:520px;
}
.dropzone-icon{font-size:38px;margin-bottom:8px}
.dropzone-title{font-size:19px;font-weight:800;color:#9a3412}
.dropzone-sub{font-size:13px;color:var(--muted);margin-top:7px;line-height:1.5}

.empty{text-align:center;padding:40px 20px 26px;color:var(--muted)}
.empty-icon{font-size:34px;margin-bottom:8px}
.empty h2{margin:0 0 8px;font-size:18px;color:var(--ink)}
.empty p{margin:0 auto;max-width:520px;font-size:13.5px;line-height:1.6}
.empty code{background:#ece6da;border-radius:5px;padding:1px 5px;font-size:12.5px}
.loading{
  display:flex;align-items:center;justify-content:center;gap:12px;padding:30px 12px;
  color:#7c2d12;font-size:14px;font-weight:600;
}
.spinner{
  width:22px;height:22px;border:3px solid rgba(194,65,12,.18);border-top-color:#c2410c;
  border-radius:50%;animation:spin .8s linear infinite;flex:none;
}
@keyframes spin{to{transform:rotate(360deg)}}
.hidden{display:none !important}

.sidebar{display:flex;flex-direction:column;gap:16px}
.panel{
  background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
  padding:16px;box-shadow:0 4px 14px rgba(31,36,48,.04);
}
.panel-title{font-size:11.5px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#8a8172;margin-bottom:12px}
.stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.stat{background:#faf7f0;border:1px solid #eee7da;border-radius:12px;padding:10px 6px;text-align:center}
.stat-num{font-size:19px;font-weight:800;color:var(--ink);font-variant-numeric:tabular-nums}
.stat-label{font-size:10.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin-top:2px}
.meta-line{font-size:12px;color:var(--muted);margin-top:11px;word-break:break-word;line-height:1.45}
.meta-line.mono{font-size:11px}
.btn-col{display:flex;flex-direction:column;gap:8px;margin-top:14px}
.secondary{
  background:#fff;border:1px solid #d8cfc0;border-radius:11px;padding:10px 12px;
  font-size:13.5px;font-weight:600;color:#374151;cursor:pointer;font-family:inherit;
  text-align:left;transition:all .12s;
}
.secondary:hover:not(:disabled){border-color:#fdba74;background:#fff7ed;color:#9a3412}
.secondary:disabled{opacity:.5;cursor:default}
.ghost{
  background:transparent;border:none;border-radius:10px;padding:7px 10px;font-size:12.5px;
  font-weight:600;color:#0f766e;cursor:pointer;font-family:inherit;text-align:left;
}
.ghost:hover{background:#f0fdfa}
.hint{font-size:11.5px;color:var(--muted);line-height:1.5;margin:10px 0 0}
.steps{margin:0;padding-left:18px;font-size:13px;line-height:1.55;color:#374151;display:flex;flex-direction:column;gap:7px}
.steps li::marker{color:#c2410c;font-weight:700}

.footer{text-align:center;font-size:11.5px;color:#9ca3af;padding:6px 16px 12px;flex:none}

.overlay{
  position:fixed;inset:0;background:rgba(244,240,230,.96);display:flex;align-items:center;
  justify-content:center;z-index:50;transition:opacity .2s;
}
.overlay.hide{opacity:0;pointer-events:none}
.startup-card{
  background:var(--panel);border:1px solid var(--line);border-radius:22px;padding:34px 40px;
  text-align:center;max-width:440px;box-shadow:var(--shadow);
}
.startup-title{font-size:19px;font-weight:800}
.startup-sub{font-size:13px;color:var(--muted);margin:7px 0 18px;line-height:1.5}
.startup-card .spinner{margin:0 auto}

@media (max-width:980px){
  .layout{grid-template-columns:1fr;padding:18px 16px 12px}
  .brand-sub{display:none}
}

:root{--bg:#f1f4f5;--panel:#fff;--ink:#172f35;--line:#d9e3e4;--muted:#4c6269;--accent:#9b4200;--radius:12px;--shadow:0 2px 5px #18343408}
.topbar{background:var(--panel)}.primary,.logo{background:#00665f;box-shadow:none}
.tricolor{background:linear-gradient(to right,#00665f 78%,#eda75e 78%)}
.options{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-top:12px;font-size:13px}
.options select,#scope{border:1px solid var(--line);border-radius:7px;color:var(--ink);background:var(--panel);padding:7px;max-width:100%}
#scope{width:100%;margin:10px 0}.options button,.small{cursor:pointer;border:none;background:transparent;color:#07675e;font-weight:600;padding:6px}
#history{display:grid;gap:4px;max-height:235px;overflow:auto}
#history button{text-align:left;overflow-wrap:anywhere;color:var(--ink);background:var(--bg);padding:8px;border:none;cursor:pointer;border-radius:5px}
details{margin:10px 0}summary{cursor:pointer;color:var(--muted);font-size:13px;font-weight:600}
pre{font:12px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:250px;overflow:auto}
tr.hl td.focus{background:#ffdc8a!important;color:#432b09!important;font-weight:700}
.check{padding:7px 0;font-size:13px;color:#07675e}.caution{color:#973b0d}
body.dark{--bg:#101b21;--panel:#192830;--ink:#e5f1f3;--muted:#bad0d4;--line:#344751;color-scheme:dark}
.dark :is(div,button,section,article,ol,li,span,b,td,th,p,select,input,code,mark,footer,summary):not(.logo,.primary,.dot,.spinner,.bar){color:var(--ink)!important;border-color:var(--line)!important;background-color:transparent!important}
.dark :is(.search-card,.panel,.result-card,.answer-card,.analysis-card,.startup-card,.overlay,#query,option,select,button){background:var(--panel)!important}
.dark .primary,.dark mark,.dark .answer-table tr.hl{background:#06685e!important}.dark .caution{color:#ffb88c!important}
.dark .answer-card,.dark .panel,.dark .result-card,.dark .search-card,.dark .analysis-card{background:#192830!important}
.dark .overlay{background:#101b21!important}
</style>
</head>
<body>
<div class="tricolor"></div>
<div id="app">
  <header class="topbar">
    <div class="brand">
      <div class="logo">भ</div>
      <div>
        <div class="brand-name">Lipi Data</div>
        <div class="brand-sub">Document library &nbsp; / &nbsp; Offline · 0.5.0</div>
      </div>
    </div>
    <button class="small" id="theme">Dark theme</button><div class="pill" id="engine-pill"><span class="dot"></span><span id="engine-text">Starting…</span></div>
  </header>

  <main class="layout">
    <section class="content">
      <div class="search-card">
        <div class="search-row">
          <input id="query" type="text" autocomplete="off" spellcheck="false"
                 placeholder="Ask anything — English, हिंदी, Hinglish, தமிழ், বাংলা…" aria-label="Search query">
          <select id="topk" class="topk" title="Number of chunks to return" aria-label="Number of chunks">
            <option value="3">Top 3</option>
            <option value="5" selected>Top 5</option>
            <option value="8">Top 8</option>
          </select>
          <button id="search-btn" class="primary" type="button">Search</button>
        </div>
        <div class="options"><label>Answer <select id="language" title="Localize the answer label when a verified value is available">
<option value="source">Source language</option><option value="en">English</option><option value="hi">हिन्दी</option><option value="bn">বাংলা</option><option value="ta">தமிழ்</option><option value="te">తెలుగు</option><option value="mr">मराठी</option><option value="gu">ગુજરાતી</option><option value="kn">ಕನ್ನಡ</option><option value="ml">മലയാളം</option></select></label>
<label><input type="checkbox" id="context"> Follow-ups</label><button id="overview">Summarize</button><span>Ctrl + K to ask</span></div>
<div class="examples" id="examples"><span class="try">Try:</span></div>
      </div>

      <div id="notice" class="notice hidden" role="alert"></div>
      <div id="loading" class="loading hidden"><div class="spinner"></div><div id="loading-text">Searching…</div></div>
      <div id="results-head"></div>
      <details id="passages" class="hidden"><summary>Supporting passages</summary><div id="results"></div></details>
      <div id="empty" class="empty hidden"></div>
    </section>

    <aside class="sidebar">
      <div class="panel">
        <div class="panel-title">Local library</div>
        <div class="stat-grid">
          <div class="stat"><div class="stat-num" id="stat-docs">–</div><div class="stat-label">documents</div></div>
          <div class="stat"><div class="stat-num" id="stat-chunks">–</div><div class="stat-label">chunks</div></div>
          <div class="stat"><div class="stat-num" id="stat-dim">–</div><div class="stat-label">dims</div></div>
        </div>
        <div class="meta-line" id="source-label">Loading…</div>
        <div class="meta-line mono" id="index-path"></div>
        <div class="btn-col">
          <button id="btn-folder" class="secondary" type="button">Index a folder…</button>
          <button id="btn-samples" class="secondary" type="button" disabled>↻&nbsp; Reload sample documents</button>
          <button id="btn-open" class="ghost" type="button">Open index folder</button>
        </div>
        <p class="hint">Drop files together or index a folder to replace this library. PDF, text, Markdown, CSV, TSV, JSON, XLSX, DOCX and HTML stay local.</p>
        <select id="scope" aria-label="Search within a document"><option value="">All documents</option></select>
        <p class="hint" id="extract"></p>
        <button class="small" id="remove" disabled>Remove selected document</button>
      </div>
      <div class="panel"><div class="panel-title">Recent questions</div><div id="history"></div>
      <button id="clear" class="small">Clear history and context</button></div>
    </aside>
  </main>

  <footer class="footer">Lipi Data · offline document intelligence · lipi-lid + intfloat/multilingual-e5-small</footer>
</div>

<div id="dropzone" class="dropzone hidden" aria-hidden="true">
  <div class="dropzone-card">
    <div class="dropzone-icon">📥</div>
    <div class="dropzone-title">Drop files or a folder to index</div>
    <div class="dropzone-sub">Documents and spreadsheets — indexed locally, replacing the current index</div>
  </div>
</div>

<div id="startup" class="overlay">
  <div class="startup-card">
    <div class="logo big">भ</div>
    <div class="startup-title">Starting Lipi Data…</div>
    <div class="startup-sub" id="startup-sub">Loading your local index. First launch builds a small sample index and can take ~20–40 seconds.</div>
    <div class="spinner"></div>
  </div>
</div>

<script>
const EXAMPLES = [
  {lang:"English", q:"How can I withdraw my PF money after leaving my job?"},
  {lang:"Hinglish", q:"PF ka paisa kab milega?"},
  {lang:"Correction", q:"1 saal ki time deposit par kitna interest rate milta hai?"},
  {lang:"PDF table", q:"Sukanya Samriddhi Yojana interest rate kya hai?"},
  {lang:"PDF table", q:"Kisan Vikas Patra kitne saal mein double hota hai?"},
  {lang:"हिंदी", q:"आधार कार्ड में मोबाइल नंबर कैसे बदलें?"},
  {lang:"मराठी", q:"माझं पीएफ पैसे कधी मिळतील?"},
  {lang:"தமிழ்", q:"ஆதார் அட்டையில் மொபைல் எண்ணை எப்படி மாற்றுவது?"},
  {lang:"తెలుగు", q:"నా పీఎఫ్ డబ్బు ఎప్పుడు వస్తుంది?"},
  {lang:"বাংলা", q:"পাসপোর্টের জন্য কী কী নথি লাগে?"},
  {lang:"ಕನ್ನಡ", q:"ಸುಕನ್ಯಾ ಸಮೃದ್ಧಿ ಯೋಜನೆಯ ಬಡ್ಡಿ ದರ ಎಷ್ಟು?"},
  {lang:"ગુજરાતી", q:"સુકન્યા સમૃદ્ધિ યોજનાનો વ્યાજ દર કેટલો છે?"}
];
const SMOKE = __SMOKE__;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, c => (
  {"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]
));
const clamp01 = (x) => Math.max(0, Math.min(1, Number(x) || 0));
let started = false, busy = false, backendState = null, lastResponse = null;

function renderExamples() {
  const wrap = $("examples");
  EXAMPLES.forEach(ex => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip example-chip";
    b.title = ex.q;
    b.innerHTML = '<span class="lang">' + esc(ex.lang) + '</span><span class="q">' + esc(ex.q) + '</span>';
    b.addEventListener("click", () => runSearch(ex.q));
    wrap.appendChild(b);
  });
}

function showNotice(msg, kind) {
  const n = $("notice");
  n.className = "notice " + (kind || "info");
  n.textContent = msg;
}
function clearNotice() {
  const n = $("notice");
  n.className = "notice hidden";
  n.textContent = "";
}

function styleLabel(ws) {
  const m = {english:"English", romanized:"Romanized (Latin script)", native:"Native script"};
  return m[ws] || ws || "unknown";
}
function displayText(t) {
  return String(t || "").replace(/^#{1,6}\s+/, "").replace(/\*\*(.+?)\*\*/g, "$1");
}

function applyState(st) {
  if (!st) return;
  backendState = st;
  const selection=$("scope").value;
  $("scope").replaceChildren(new Option("All documents",""));
  (st.library||[]).forEach(d=>$("scope").add(new Option(d.name+" · "+d.id,d.id)));
  $("scope").value=selection;
  if($("scope").selectedIndex<0)$("scope").selectedIndex=0;
  refreshScope();
  $("stat-docs").textContent = st.documents === undefined ? "–" : st.documents;
  $("stat-chunks").textContent = st.chunks === undefined ? "–" : st.chunks;
  $("stat-dim").textContent = st.dimension === undefined || st.dimension === null ? "–" : st.dimension;
  let src = "No documents indexed yet";
  if (st.source === "sample") src = "Bundled sample documents (English)";
  else if (st.source === "folder") src = String(st.source_label || "").startsWith("Dropped") ? st.source_label : "Folder: " + (st.source_label || "");
  $("source-label").textContent = src;
  $("index-path").textContent = st.index_dir || "";
  $("btn-samples").disabled = busy || !st.sample_available;
  const pill = $("engine-pill");
  pill.classList.remove("busy", "error");
  if (st.error) { pill.classList.add("error"); $("engine-text").textContent = "Needs attention"; }
  else if (st.busy || busy) { pill.classList.add("busy"); $("engine-text").textContent = st.activity || "Working…"; }
  else { $("engine-text").textContent = "Offline · ready"; }
}

function setBusy(b, text) {
  busy = b;
  $("search-btn").disabled = b;
  $("btn-folder").disabled = b;
  $("btn-samples").disabled = b || !(backendState && backendState.sample_available);
  const pill = $("engine-pill");
  if (b) {
    pill.classList.remove("error");
    pill.classList.add("busy");
    $("engine-text").textContent = text || "Working…";
    $("loading-text").textContent = text || "Working…";
    $("loading").classList.remove("hidden");
  } else {
    $("loading").classList.add("hidden");
    if (backendState) applyState(backendState);
    else { pill.classList.remove("busy"); $("engine-text").textContent = "Offline · ready"; }
  }
}

function showEmptyIndex() {
  const el = $("empty");
  el.classList.remove("hidden");
  el.innerHTML = '<div class="empty-icon">📂</div><h2>No documents indexed yet</h2>' +
    '<p>Click <b>Index a folder</b> in the right panel and choose a folder with <code>.txt</code>, <code>.md</code> or <code>.pdf</code> files (written in English). ' +
    'Or reload the bundled sample documents.</p>';
}
function showIntro() {
  const el = $("empty");
  el.classList.remove("hidden");
  el.innerHTML = '<div class="empty-icon">🔎</div><h2>Ask about your documents</h2>' +
    '<p>Type a question in English, Hindi, Hinglish, code-mixed, Tamil, Telugu, Kannada, Bengali, Marathi, Gujarati, Punjabi, Malayalam or Odia. ' +
    'Select a document to narrow the search. Review cited passages or inspect a calculation. Answer language changes supported labels only. ' +
    'No translation API, no LLM.</p>';
}
function clearResults() {
  $("history").replaceChildren();
  $("passages").classList.add("hidden");
  $("results").innerHTML = "";
  $("results-head").innerHTML = "";
  lastResponse = null;
}

function modeLabel(mode) {
  const m = {table:"Table lookup", steps:"Step-by-step", general:"Direct answer", none:"No answer",
             summary:"Document summary", aggregate:"Calculated total", count:"Row count"};
  return m[mode] || mode || "Answer";
}
function sourceButton(docId, page, label) {
  const p = (page === null || page === undefined) ? "" : String(page);
  return '<button type="button" class="source-link" data-doc-id="' + esc(docId || "") +
    '" data-page="' + esc(p) + '" title="Open the local source file">' + esc(label || "Open source ↗") + '</button>';
}
function renderSummary(answer) {
  const segs = answer.summary_segments || [];
  if (!segs.length) return esc(answer.summary || "");
  return segs.map(seg => {
    const t = esc(seg.text || "");
    if (seg.highlight) return '<mark class="answer-mark">' + t + '</mark>';
    return t.replace(/\[(\d+)\]/g, (m, n) => '<button type="button" class="cite-ref" data-cite="' + n + '">[' + n + ']</button>');
  }).join("");
}
function renderAnswer(answer) {
  if (!answer || answer.mode === "none" || !answer.summary) return "";
  const primary = answer.primary_source || null;
  const sources = answer.sources || [];
  const parts = [];
  parts.push('<section class="answer-card" id="answer-card" data-mode="' + esc(answer.mode) + '">');
  parts.push('<div class="answer-head"><span class="answer-kicker">Answer</span>' +
    '<span class="answer-mode">' + esc(modeLabel(answer.mode)) + '</span>' +
    (primary && primary.is_correction ? '<span class="badge corr">Correction applied</span>' : '') +
    '<span class="badge">offline</span></div>');
  parts.push('<div class="check '+(answer.status==="answered"?"":"caution")+'">'+esc((answer.status||"").replaceAll("_"," "))+' · '+(answer.verified?"Verified · table evidence":answer.direct_answer?"Extractive · check source":"Abstained")+(answer.localization==="source"?"":" · "+esc(answer.localization))+'</div>');
  if (primary) {
    const cite = primary.citation || primary.title || primary.doc_id;
    parts.push('<div class="answer-source" data-source-index="' + primary.index + '">' +
      '<span class="src-label">Source</span>' +
      '<span class="src-title">[' + primary.index + '] ' + esc(primary.title || primary.doc_id) + '</span>' +
      '<span class="src-cite">' + esc(cite) + '</span>' +
      (primary.is_correction ? '<span class="badge corr">' + esc(primary.kind === "table" ? "corrigendum table" : "corrigendum") + '</span>' : '') +
      sourceButton(primary.doc_id, primary.page_start, "Open source ↗") +
      '</div>');
  }
  parts.push('<div class="answer-summary" id="answer-summary">' + renderSummary(answer) + '</div>');
  if (answer.direct_answer) {
    parts.push('<div class="answer-direct" id="answer-direct"><span class="direct-label">Direct answer</span>' +
      '<span class="direct-value">' + esc(answer.direct_answer) + '</span></div>');
  }
  if (answer.sections && answer.sections.length) {
    parts.push('<div class="answer-section-title">Sections</div><div class="sections-list">' +
      answer.sections.map(s => '<span class="section-chip">' + esc(s) + '</span>').join("") + '</div>');
  }
  if (answer.steps && answer.steps.length) {
    parts.push('<div class="answer-section-title">Steps</div><ol class="answer-list answer-steps">' +
      answer.steps.map(s => '<li>' + esc(s.text) + '<span class="item-cite">[' + s.source_index + ']</span></li>').join("") + '</ol>');
  }
  if (answer.key_points && answer.key_points.length) {
    parts.push('<div class="answer-section-title">Key details</div><ul class="answer-list answer-points">' +
      answer.key_points.map(p => '<li>' + esc(p.text) + '<span class="item-cite">[' + p.source_index + ']</span></li>').join("") + '</ul>');
  }
  if (answer.table) {
    const t = answer.table;
    const hl = new Set((t.highlighted_rows || []).map(Number));
    parts.push('<div class="answer-section-title">Table' + (t.caption ? ' · ' + esc(t.caption) : '') +
      (t.is_correction ? ' <span class="badge corr">corrigendum</span>' : '') + '</div>');
    parts.push('<div class="answer-table-wrap"><table class="answer-table"><thead><tr>' +
      (t.headers || []).map(h => '<th>' + esc(h) + '</th>').join("") + '</tr></thead><tbody>' +
      (t.rows || []).map((row, i) => '<tr class="' + (hl.has(i) ? 'hl' : '') + '" data-row="' + i + '">' +
        row.map((c,j) => '<td class="'+(j===t.highlighted_column?'focus':'')+'">'  + esc(c) + '</td>').join("") + '</tr>').join("") +
      '</tbody></table></div>');
    parts.push('<div class="answer-table-note">Highlighted row(s) answer the question · source [' + t.source_index + '] ' +
      esc(t.citation || t.title || "") + (t.page_start ? ' · p. ' + t.page_start : '') + ' ' +
      sourceButton(t.doc_id, t.page_start, "Open table source ↗") + '</div>');
  }
  if (sources.length > 1) {
    parts.push('<div class="answer-section-title">Sources</div><ol class="answer-sources">' +
      sources.map(s => '<li value="' + s.index + '"><b>' + esc(s.title || s.doc_id) + '</b> — ' +
        esc(s.citation || "") + (s.is_correction ? ' <span class="badge corr">correction</span>' : '') + ' ' +
        sourceButton(s.doc_id, s.page_start, "Open ↗") + '</li>').join("") + '</ol>');
  }
  if(answer.calculation && answer.calculation.inputs)parts.push('<details><summary>Calculation · '+esc(answer.calculation.operation)+'</summary><pre>'+esc(JSON.stringify(answer.calculation,null,2))+'</pre></details>');
  parts.push('<details><summary>Evidence and checks</summary><pre>'+esc(JSON.stringify({plan:answer.plan,checks:answer.verification},null,2))+'</pre></details>');
  parts.push('</section>');
  return parts.join("");
}
function renderResultText(r) {
  const raw = String(r.text || "");
  const spans = (r.highlights || []).slice().sort((a, b) => Number(a.start) - Number(b.start));
  if (!spans.length) return esc(displayText(raw));
  let out = "", cursor = 0;
  spans.forEach(sp => {
    const s = Number(sp.start), e = Number(sp.end);
    if (!(s >= cursor && e > s && e <= raw.length)) return;
    out += esc(raw.slice(cursor, s)) + '<mark>' + esc(raw.slice(s, e)) + '</mark>';
    cursor = e;
  });
  out += esc(raw.slice(cursor));
  return out;
}
function renderResponse(resp) {
  lastResponse = resp;
  $("passages").classList.remove("hidden");
  $("passages").open=false;
  const a = resp.analysis || {};
  const results = resp.results || [];
  const chips = [
    '<span class="badge lang">' + esc(a.language_name || a.language || "Unknown") + ' · ' + esc(a.language || "?") + '</span>',
    '<span class="badge style">' + esc(styleLabel(a.writing_style)) + '</span>',
    a.code_mixed ? '<span class="badge code">code-mixed</span>' : "",
    '<span class="badge">confidence ' + (Number(a.confidence || 0) * 100).toFixed(0) + '%</span>',
    '<span class="badge time">' + Number(resp.latency_ms || 0).toFixed(0) + ' ms · ' + results.length +
      ' chunk' + (results.length === 1 ? "" : "s") + '</span>'
  ].join("");
  const translit = a.transliterated
    ? '<div class="translit"><span class="tl-label">Transliterated view</span><span class="tl-text">' + esc(a.transliterated) + '</span></div>'
    : '<div class="translit none">No transliteration needed — searched as written.</div>';
  $("results-head").innerHTML =
    '<details><summary>Query analysis · '+Number(resp.latency_ms||0).toFixed(0)+' ms</summary><div class="analysis-card"><div class="chips">' + chips + '</div>' +
    '<div class="qline">Query: <b>' + esc(resp.query) + '</b></div>' + translit + '</div></details>' +
    renderAnswer(resp.answer);

  const cards = results.map(r => {
    const via = r.best_view === "transliterated" ? "matched via transliterated view" : "matched via raw query";
    const title = r.title || r.doc_id;
    const corr = r.is_correction
      ? '<span class="badge corr">' + esc(r.correction_label || "Correction") +
        (Number(r.correction_boost) > 0 ? ' +' + Number(r.correction_boost).toFixed(3) : '') + '</span>'
      : "";
    const kindBadge = r.kind === "table" ? '<span class="badge">table</span>' : "";
    const pageBadge = r.page_start
      ? '<span class="badge">p. ' + r.page_start + (r.page_end && r.page_end !== r.page_start ? '–' + r.page_end : '') + '</span>'
      : "";
    return '<article class="result-card" data-doc-id="' + esc(r.doc_id) + '" data-rank="' + r.rank + '">' +
      '<div class="result-head">' +
        '<div class="rank">#' + r.rank + '</div>' +
        '<div class="result-title-wrap">' +
          '<div class="result-title">' + esc(title) + '</div>' +
          '<div class="result-sub mono">' + esc(r.doc_id) + ' · chunk ' + r.chunk_index + ' · ' + via + '</div>' +
          '<div class="result-citation">' + esc(r.citation || title) + '</div>' +
        '</div>' +
        '<div class="score-badge" title="Combined hybrid score">' + Number(r.score).toFixed(3) + '</div>' +
      '</div>' +
      '<div class="score-bars">' +
        '<div class="score-part"><span>dense</span><div class="bar"><i style="width:' + Math.round(clamp01(r.dense_score) * 100) + '%"></i></div><b>' + Number(r.dense_score).toFixed(3) + '</b></div>' +
        '<div class="score-part lex"><span>BM25</span><div class="bar"><i style="width:' + Math.round(clamp01(r.lexical_score) * 100) + '%"></i></div><b>' + Number(r.lexical_score).toFixed(3) + '</b></div>' +
      '</div>' +
      (kindBadge || pageBadge || corr ? '<div class="result-badges">' + kindBadge + pageBadge + corr + '</div>' : "") +
      '<p class="result-text">' + renderResultText(r) + '</p>' +
      '<div class="result-actions">' + sourceButton(r.doc_id, r.page_start, "Open source ↗") + '</div>' +
    '</article>';
  }).join("");
  $("empty").classList.add("hidden");
  $("results").innerHTML = cards || '<div class="notice info">No chunks matched.</div>';
}

async function openSource(docId, page) {
  try {
    const r = await window.pywebview.api.open_source(docId, (page === "" || page === undefined) ? null : page);
    if (!r || !r.ok) showNotice((r && r.error) || "Could not open the source file", "error");
    else clearNotice();
    return r || {ok:false};
  } catch (e) {
    showNotice("Could not open the source: " + e, "error");
    return {ok:false, error:String(e)};
  }
}

// ---- Drag & drop: drop files/folders anywhere on the window to index them ----
// pywebview resolves the real paths and calls DesktopBackend.on_files_dropped;
// the backend then calls window.lipiOnDrop(result) to refresh the UI.
function dragHasFiles(ev) {
  const dt = ev && ev.dataTransfer;
  if (!dt) return false;
  if (dt.types) {
    for (let i = 0; i < dt.types.length; i++) {
      if (String(dt.types[i]).toLowerCase() === "files") return true;
    }
  }
  return !!(dt.files && dt.files.length);
}
let dragDepth = 0;
function hideDropzone() {
  dragDepth = 0;
  const z = $("dropzone");
  if (z) z.classList.add("hidden");
}
window.addEventListener("dragenter", (ev) => {
  if (!dragHasFiles(ev)) return;
  ev.preventDefault();
  dragDepth += 1;
  const z = $("dropzone");
  if (z) z.classList.remove("hidden");
});
window.addEventListener("dragover", (ev) => {
  if (!dragHasFiles(ev)) return;
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
  const z = $("dropzone");
  if (z) z.classList.remove("hidden");
});
window.addEventListener("dragleave", (ev) => {
  if (!dragHasFiles(ev)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) hideDropzone();
});
window.addEventListener("drop", (ev) => {
  if (!dragHasFiles(ev)) return;
  ev.preventDefault();
  hideDropzone();
  if (busy) {
    showNotice("Still working on the previous request — drop again in a moment.", "info");
    return;
  }
  setBusy(true, "Indexing dropped files locally…");
  showNotice("Indexing the dropped files or folder locally…", "info");
});
window.lipiOnDrop = function(result) {
  if (!result) return;
  if (busy) setBusy(false);
  if (result.state) applyState(result.state);
  if (result.ok) {
    clearResults();
    showIntro();
    let msg = "Index ready: " + result.state.documents + " document(s), " + result.state.chunks +
      " chunks from the dropped item(s). Ask a question above in any language.";
    if (result.skipped && result.skipped.length) {
      msg += " Skipped: " + result.skipped.slice(0, 4).join(", ") +
        (result.skipped.length > 4 ? " …" : "");
    }
    showNotice(msg, "success");
    $("query").focus();
  } else {
    showNotice(result.error || "Could not index the dropped item(s).", "error");
  }
};

async function runSearch(query) {
  query = (query === undefined || query === null ? $("query").value : query).trim();
  if (!query) { $("query").focus(); return {ok:false, error:"empty query"}; }
  if (busy) return {ok:false, error:"busy"};
  $("query").value = query;
  setBusy(true, "Searching local index…");
  clearNotice();
  let res;
  try {
    const topk = Number($("topk").value || 5);
    res = await window.pywebview.api.search(query, topk,$("language").value,$("scope").value,$("context").checked);
    if (res && res.state) applyState(res.state);
    if (!res || !res.ok) {
      showNotice((res && res.error) || "Search failed", "error");
      return res || {ok:false, error:"Search failed"};
    }
    renderResponse(res.response);
    const item=document.createElement("button");
    item.textContent=query; item.onclick=()=>{if(!busy){renderResponse(res.response);$("query").value=query;}};
    $("history").prepend(item);if($("history").children.length>20)$("history").lastChild.remove();
    setBusy(false);
    const head = $("results-head");
    if (head && head.scrollIntoView) head.scrollIntoView({behavior:"smooth", block:"nearest"});
    return res;
  } catch (e) {
    showNotice("Search failed: " + e, "error");
    return {ok:false, error:String(e)};
  } finally {
    if (busy) setBusy(false);
  }
}

async function doIndex(action, busyText) {
  if (busy) return {ok:false, error:"busy"};
  setBusy(true, busyText);
  clearNotice();
  try {
    const res = await action();
    if (res && res.state) applyState(res.state);
    if (!res || !res.ok) {
      showNotice((res && res.error) || "Indexing failed", "error");
      return res || {ok:false, error:"Indexing failed"};
    }
    clearResults();
    showIntro();
    showNotice("Index ready: " + res.state.documents + " document(s), " + res.state.chunks +
      " chunks. Ask a question above in any language.", "success");
    $("query").focus();
    return res;
  } catch (e) {
    showNotice("Indexing failed: " + e, "error");
    return {ok:false, error:String(e)};
  } finally {
    setBusy(false);
    if (backendState) applyState(backendState);
  }
}

async function pickAndIndexFolder() {
  if (busy) return;
  try {
    const pick = await window.pywebview.api.choose_folder();
    if (!pick || !pick.ok) {
      if (pick && !pick.cancelled) showNotice(pick.error || "Could not open folder picker", "error");
      return;
    }
    await doIndex(() => window.pywebview.api.index_folder(pick.path),
                   "Indexing folder — embedding chunks locally (first run may load the model)…");
  } catch (e) {
    showNotice("Could not open folder picker: " + e, "error");
  }
}

function reloadSamples() {
  return doIndex(() => window.pywebview.api.load_samples(), "Indexing bundled sample documents…");
}

async function openIndexFolder() {
  try {
    const r = await window.pywebview.api.open_index_folder();
    if (!r || !r.ok) showNotice((r && r.error) || "Could not open index folder", "error");
  } catch (e) {
    showNotice(String(e), "error");
  }
}

async function bootstrap() {
  const st = await window.pywebview.api.wait_ready();
  applyState(st);
  $("startup").classList.add("hide");
  setTimeout(() => $("startup").classList.add("hidden"), 260);
  if (st.error) showNotice("Startup problem: " + st.error, "error");
  else if (!st.chunks) showEmptyIndex();
  else showIntro();
  $("query").focus();
}

function smokeSnapshot(res) {
  const cards = document.querySelectorAll(".result-card");
  const first = cards.length ? cards[0] : null;
  const answer = (res && res.ok && res.response) ? res.response.answer : null;
  const answerCard = document.querySelector(".answer-card");
  const summaryEl = document.querySelector("#answer-summary");
  const primary = answer && answer.primary_source ? answer.primary_source : null;
  return {
    ok: !!(res && res.ok && cards.length > 0 && document.querySelector(".analysis-card") &&
           answerCard && summaryEl && summaryEl.textContent.trim().length > 0),
    error: (res && res.error) || "",
    language: (res && res.ok) ? res.response.analysis.language : "",
    transliterated: (res && res.ok) ? res.response.analysis.transliterated : null,
    result_count: cards.length,
    top_doc: first ? first.dataset.docId : "",
    top_title: first ? first.querySelector(".result-title").textContent : "",
    top_citation: first && first.querySelector(".result-citation") ? first.querySelector(".result-citation").textContent : "",
    top_has_source_link: !!(first && first.querySelector(".source-link")),
    top_highlight_count: first ? first.querySelectorAll(".result-text mark").length : 0,
    latency_ms: res.response.latency_ms,
    answer_present: !!answerCard,
    answer_mode: answer ? answer.mode : "",
    answer_summary: summaryEl ? summaryEl.textContent : "",
    answer_direct: answer ? (answer.direct_answer || "") : "",
    answer_sections: (answer && answer.sections) ? answer.sections.length : 0,
    answer_primary_citation: primary ? primary.citation : "",
    answer_primary_doc: primary ? primary.doc_id : "",
    answer_primary_page: primary ? primary.page_start : null,
    answer_primary_is_correction: !!(primary && primary.is_correction),
    answer_highlight_marks: summaryEl ? summaryEl.querySelectorAll("mark.answer-mark").length : 0,
    answer_source_link: !!(answerCard && answerCard.querySelector(".source-link")),
    answer_table_rows: answerCard ? answerCard.querySelectorAll("table.answer-table tbody tr").length : 0,
    answer_table_highlighted: answerCard ? answerCard.querySelectorAll("table.answer-table tr.hl").length : 0,
    answer_steps: answerCard ? answerCard.querySelectorAll(".answer-steps li").length : 0,
    answer_points: answerCard ? answerCard.querySelectorAll(".answer-points li").length : 0,
    correction_badge: !!(answerCard && answerCard.querySelector(".badge.corr")),
    drop_ready: (typeof window.lipiOnDrop === "function") && !!document.getElementById("dropzone"),
    analysis_text: document.querySelector(".analysis-card") ? document.querySelector(".analysis-card").innerText : "",
    examples: document.querySelectorAll(".example-chip").length,
    state: backendState
  };
}

async function finishSmoke(firstSnap, secondSnap, thirdSnap) {
  try {
    const payload = Object.assign({}, firstSnap || {ok:false, error:"no smoke snapshot"});
    payload.ok = !!(payload.ok && payload.drop_ready);
    if (secondSnap) {
      payload.secondary = secondSnap;
      payload.ok = !!(payload.ok && secondSnap.ok && secondSnap.answer_table_rows > 0 &&
        secondSnap.answer_table_highlighted > 0 && secondSnap.answer_primary_is_correction &&
        secondSnap.answer_source_link && secondSnap.answer_direct);
    }
    if (thirdSnap) {
      payload.tertiary = thirdSnap;
      payload.ok = !!(payload.ok && thirdSnap.ok && thirdSnap.answer_table_rows > 0 &&
        thirdSnap.answer_table_highlighted > 0 && thirdSnap.answer_primary_page === 1 &&
        thirdSnap.answer_source_link && thirdSnap.top_has_source_link && thirdSnap.answer_direct);
    }
    await window.pywebview.api.smoke_done(payload);
  } catch (e) {
    try { await window.pywebview.api.smoke_done({ok:false, error:"smoke: " + e}); } catch (_) {}
  }
}

async function start() {
  if (started) return;
  started = true;
  renderExamples();
  let bootError = "";
  try { await bootstrap(); }
  catch (e) {
    bootError = String(e);
    $("startup").classList.add("hidden");
    showNotice("Startup failed: " + bootError, "error");
  }
  if (SMOKE) {
    let firstSnap = {ok:false, error: bootError || "startup failed"};
    let secondSnap = null;
    let thirdSnap = null;
    if (!bootError) {
      try {
        const res = await runSearch("EPFO se PF withdrawal kaise kare, document kya chahiye?");
        firstSnap = smokeSnapshot(res);
      } catch (e) { firstSnap = {ok:false, error:String(e)}; }
      try {
        const extra = await runSearch("1 saal ki time deposit par kitna interest rate milta hai?");
        secondSnap = smokeSnapshot(extra);
      } catch (e) { secondSnap = {ok:false, error:String(e)}; }
      try {
        const pdf = await runSearch("Sukanya Samriddhi Yojana interest rate kya hai?");
        thirdSnap = smokeSnapshot(pdf);
      } catch (e) { thirdSnap = {ok:false, error:String(e)}; }
    }
    await finishSmoke(firstSnap, secondSnap, thirdSnap);
  }
}

function refreshScope(){
 $("remove").disabled=!$("scope").value || busy;
 const d=(backendState.library||[]).find(x=>x.id===$("scope").value);
 $("extract").textContent=d?(d.notes||[]).join(" "):"";
}
$("scope").onchange=()=>{refreshScope();window.pywebview.api.clear_context();};
$("context").onchange=()=>window.pywebview.api.clear_context();
$("theme").onclick=()=>{$("theme").textContent=document.body.classList.toggle("dark")?"Light theme":"Dark theme";};
$("clear").onclick=async()=>{if(busy)return;await window.pywebview.api.clear_context();clearResults();$("query").value="";showIntro();};
$("overview").onclick=()=>runSearch("summary");
$("remove").onclick=()=>{const id=$("scope").value;if(!busy && id && confirm("Remove "+id+" from this index? The source file stays on disk."))doIndex(()=>window.pywebview.api.remove(id),"Updating library…");};
document.addEventListener("keydown",e=>{if(e.ctrlKey&&e.key.toLowerCase()==="k"){e.preventDefault();$("query").focus();$("query").select();}});
setInterval(async()=>{if(busy&&window.pywebview){const info=await window.pywebview.api.progress();if(info&&busy)$("loading-text").textContent=info;}},600);
$("search-btn").addEventListener("click", () => runSearch());
$("query").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); runSearch(); }
});
$("btn-folder").addEventListener("click", pickAndIndexFolder);
$("btn-samples").addEventListener("click", reloadSamples);
$("btn-open").addEventListener("click", openIndexFolder);
document.addEventListener("click", (ev) => {
  const target = ev.target;
  if (!target || !target.closest) return;
  const srcBtn = target.closest(".source-link");
  if (srcBtn) {
    ev.preventDefault();
    openSource(srcBtn.dataset.docId, srcBtn.dataset.page);
    return;
  }
  const cite = target.closest(".cite-ref");
  if (cite) {
    ev.preventDefault();
    const card = $("answer-card");
    if (card && card.scrollIntoView) card.scrollIntoView({behavior:"smooth", block:"nearest"});
  }
});

if (window.pywebview && window.pywebview.api) start();
else window.addEventListener("pywebviewready", start);
</script>
</body>
</html>
"""
