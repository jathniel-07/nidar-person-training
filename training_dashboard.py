#!/usr/bin/env python3
"""Lightweight local web dashboard to observe training + dataset download progress."""
import argparse
import csv
import getpass
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "output" / "runs"
# Training actually writes runs_person/<run>/ (and plain runs/); watch them all so the
# dashboard sees the active run even before its first results.csv row exists.
RUN_SEARCH_DIRS = [RUNS_DIR, ROOT / "runs_person", ROOT / "runs", ROOT / "output"]
DATASETS_DIR = ROOT / "datasets"
DEFAULT_LOG = ROOT / "output" / "training.log"

HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <meta name="theme-color" content="#05080f"/>
  <title>Training Dashboard</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230b1220'/%3E%3Cpath d='M6 16h5l3-7 4 14 3-7h5' fill='none' stroke='%2338bdf8' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"/>
  <style>
    :root {
      --bg:#05080f; --panel:rgba(13,21,38,.66); --panel-2:rgba(8,13,26,.72);
      --line:rgba(148,163,184,.13); --line-2:rgba(148,163,184,.22);
      --text:#e9effb; --muted:#8fa0bd; --muted-2:#5f6f8d;
      --cyan:#38bdf8; --violet:#a78bfa; --pink:#f472b6; --green:#34d399; --amber:#fbbf24; --red:#fb7185;
      --r:18px; --shadow:0 30px 70px -30px rgba(0,0,0,.8);
      --font:"Inter",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
      --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    }
    * { box-sizing:border-box; }
    html { color-scheme:dark; }
    body {
      margin:0; min-height:100vh; font-family:var(--font); color:var(--text);
      background:
        radial-gradient(1100px 620px at 8% -12%, rgba(56,189,248,.07), transparent 62%),
        radial-gradient(1000px 560px at 94% -4%, rgba(167,139,250,.06), transparent 58%),
        var(--bg);
      -webkit-font-smoothing:antialiased; text-rendering:optimizeLegibility;
    }
    body::before {
      content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
      background-image:linear-gradient(rgba(148,163,184,.045) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,.045) 1px, transparent 1px);
      background-size:64px 64px;
      -webkit-mask-image:radial-gradient(ellipse 80% 60% at 50% 0%, #000 30%, transparent 80%);
      mask-image:radial-gradient(ellipse 80% 60% at 50% 0%, #000 30%, transparent 80%);
    }
    ::selection { background:rgba(56,189,248,.28); }
    * { scrollbar-width:thin; scrollbar-color:rgba(148,163,184,.28) transparent; }
    ::-webkit-scrollbar { width:10px; height:10px; }
    ::-webkit-scrollbar-track { background:transparent; }
    ::-webkit-scrollbar-thumb { background:rgba(148,163,184,.26); border-radius:999px; border:3px solid transparent; background-clip:content-box; }
    ::-webkit-scrollbar-thumb:hover { background:rgba(148,163,184,.4); background-clip:content-box; }

    header {
      position:sticky; top:0; z-index:30; display:flex; justify-content:space-between; align-items:center; gap:18px; flex-wrap:wrap;
      padding:16px 28px; border-bottom:1px solid var(--line);
      background:linear-gradient(180deg, rgba(5,8,15,.94), rgba(5,8,15,.74));
      -webkit-backdrop-filter:blur(18px); backdrop-filter:blur(18px);
    }
    header::after { content:""; position:absolute; left:0; right:0; bottom:-1px; height:1px; background:linear-gradient(90deg,transparent,rgba(56,189,248,.5),rgba(167,139,250,.5),transparent); }
    .brand { display:flex; align-items:center; gap:14px; min-width:0; }
    .brand-mark {
      position:relative; width:44px; height:44px; flex:none; border-radius:14px; display:grid; place-items:center;
      color:#e0f2fe; background:linear-gradient(140deg, rgba(56,189,248,.28), rgba(167,139,250,.22));
      border:1px solid rgba(125,211,252,.3);
      box-shadow:0 0 30px -6px rgba(56,189,248,.5), inset 0 1px 0 rgba(255,255,255,.12);
    }
    .brand-mark svg { width:22px; height:22px; }
    .brand-mark::after {
      content:""; position:absolute; inset:-1px; border-radius:inherit; padding:1px;
      background:conic-gradient(from 180deg, rgba(56,189,248,.8), transparent 30%, rgba(167,139,250,.7) 55%, transparent 80%, rgba(52,211,153,.7));
      -webkit-mask:linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
      -webkit-mask-composite:xor; mask-composite:exclude; animation:spin 8s linear infinite; opacity:.7;
    }
    @keyframes spin { to { transform:rotate(1turn); } }
    h1 { margin:0; font-size:18px; font-weight:700; letter-spacing:-.02em; }
    .sub { color:var(--muted); font-size:12.5px; margin-top:3px; }
    .topbar-actions { display:flex; align-items:center; gap:10px; flex-wrap:wrap; min-width:0; }
    .live-pill {
      display:inline-flex; align-items:center; gap:7px; padding:7px 11px; border-radius:999px;
      border:1px solid rgba(52,211,153,.25); background:rgba(52,211,153,.08); color:#a7f3d0;
      font-size:11.5px; font-weight:600; letter-spacing:.02em;
    }
    .live-dot { width:7px; height:7px; border-radius:50%; background:var(--green); animation:pulse 2s ease-out infinite; }
    @keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(52,211,153,.55); } 70% { box-shadow:0 0 0 7px rgba(52,211,153,0); } 100% { box-shadow:0 0 0 0 rgba(52,211,153,0); } }
    .pill {
      max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
      padding:7px 12px; border-radius:999px; border:1px solid rgba(56,189,248,.2);
      background:rgba(56,189,248,.08); color:#bae6fd; font-size:12px; font-weight:500;
    }
    .select-wrap { position:relative; display:inline-flex; align-items:center; }
    .select-wrap::after {
      content:""; position:absolute; right:12px; width:7px; height:7px;
      border-right:1.6px solid #94a3b8; border-bottom:1.6px solid #94a3b8;
      transform:rotate(45deg) translateY(-2px); pointer-events:none;
    }
    select, button { font-family:inherit; }
    select {
      appearance:none; -webkit-appearance:none; min-width:200px; max-width:320px;
      background:rgba(8,13,26,.85); color:var(--text); border:1px solid var(--line-2); border-radius:11px;
      padding:9px 34px 9px 12px; font-size:12.5px; cursor:pointer; outline:none;
      transition:border-color .2s, box-shadow .2s;
    }
    select:hover { border-color:rgba(148,163,184,.4); }
    select:focus { border-color:rgba(56,189,248,.6); box-shadow:0 0 0 3px rgba(56,189,248,.14); }
    .btn-refresh {
      display:inline-flex; align-items:center; gap:7px; cursor:pointer;
      background:linear-gradient(135deg, rgba(56,189,248,.2), rgba(167,139,250,.18));
      color:#e0f2fe; border:1px solid rgba(125,211,252,.3); border-radius:11px;
      padding:9px 13px; font-size:12.5px; font-weight:600;
      transition:transform .15s, box-shadow .2s, border-color .2s;
    }
    .btn-refresh:hover { transform:translateY(-1px); box-shadow:0 8px 24px -10px rgba(56,189,248,.6); border-color:rgba(125,211,252,.55); }
    .btn-refresh:active { transform:translateY(0); }
    .btn-refresh svg { width:15px; height:15px; }

    main { position:relative; z-index:1; padding:26px 28px 40px; max-width:1680px; margin:0 auto; }
    @keyframes rise { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:none; } }
    main > * { animation:rise .55s cubic-bezier(.22,1,.36,1) both; }
    main > *:nth-child(2) { animation-delay:.05s; }
    main > *:nth-child(3) { animation-delay:.1s; }
    main > *:nth-child(4) { animation-delay:.15s; }
    main > *:nth-child(5) { animation-delay:.2s; }
    main > *:nth-child(6) { animation-delay:.25s; }
    main > *:nth-child(7) { animation-delay:.3s; }

    .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(225px, 1fr)); gap:14px; margin-bottom:18px; }
    .card {
      position:relative; background:linear-gradient(180deg, rgba(17,27,48,.72), rgba(8,13,26,.76));
      border:1px solid var(--line); border-radius:var(--r); padding:18px;
      box-shadow:var(--shadow), inset 0 1px 0 rgba(255,255,255,.035);
      -webkit-backdrop-filter:blur(14px); backdrop-filter:blur(14px);
    }
    .card::after {
      content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none;
      background:radial-gradient(600px 120px at 20% 0%, rgba(56,189,248,.07), transparent 70%);
    }
    .card-head { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px; }
    .card-title { display:flex; align-items:center; gap:9px; font-size:13.5px; font-weight:650; letter-spacing:-.01em; }
    .card-title .dot { width:7px; height:7px; border-radius:50%; background:linear-gradient(135deg,var(--cyan),var(--violet)); box-shadow:0 0 12px rgba(56,189,248,.8); }
    .muted { color:var(--muted); }
    .small { font-size:12px; color:var(--muted); margin-top:6px; white-space:pre-wrap; line-height:1.5; }
    .badge {
      font-size:10.5px; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
      padding:5px 9px; border-radius:999px; border:1px solid var(--line-2);
      background:rgba(148,163,184,.08); color:#cbd5e1; white-space:nowrap;
    }
    .badge[data-phase="training"] { color:#a5f3fc; border-color:rgba(56,189,248,.35); background:rgba(56,189,248,.1); }
    .badge[data-phase="complete"] { color:#a7f3d0; border-color:rgba(52,211,153,.35); background:rgba(52,211,153,.1); }
    .badge[data-phase="downloading"], .badge[data-phase="preparing"] { color:#fde68a; border-color:rgba(251,191,36,.3); background:rgba(251,191,36,.08); }
    .badge[data-phase="between_epochs"], .badge[data-phase="starting"] { color:#ddd6fe; border-color:rgba(167,139,250,.35); background:rgba(167,139,250,.1); }

    .progress-card { margin-bottom:18px; overflow:hidden; }
    .progress-card::before {
      content:""; position:absolute; inset:-40% 30% auto -10%; height:220px;
      background:radial-gradient(closest-side, rgba(56,189,248,.16), transparent); pointer-events:none;
    }
    .progress-head { display:flex; justify-content:space-between; align-items:flex-end; gap:18px; flex-wrap:wrap; margin-bottom:14px; }
    .progress-title { font-size:21px; font-weight:700; letter-spacing:-.03em; }
    .progress-pct {
      font-size:42px; font-weight:800; line-height:.95; letter-spacing:-.04em; font-variant-numeric:tabular-nums;
      background:linear-gradient(120deg,#7dd3fc,#a78bfa 55%,#f472b6);
      -webkit-background-clip:text; background-clip:text; color:transparent;
      filter:drop-shadow(0 4px 18px rgba(56,189,248,.25));
    }
    .progress-track {
      height:22px; background:#030712; border:1px solid rgba(148,163,184,.14); border-radius:999px;
      overflow:hidden; position:relative; box-shadow:inset 0 3px 10px rgba(0,0,0,.75);
    }
    .progress-fill {
      position:relative; height:100%; width:0; border-radius:999px;
      transition:width .7s cubic-bezier(.22,1,.36,1);
      background:linear-gradient(90deg,#0284c7,#38bdf8 45%,#34d399);
      box-shadow:0 0 24px -2px rgba(56,189,248,.65);
    }
    .progress-fill::after {
      content:""; position:absolute; inset:0; border-radius:inherit;
      background:linear-gradient(110deg,transparent 28%,rgba(255,255,255,.35) 48%,transparent 68%);
      background-size:220% 100%; animation:shine 2.2s linear infinite;
    }
    @keyframes shine { from { background-position:180% 0; } to { background-position:-40% 0; } }
    .progress-fill.indeterminate { width:32% !important; animation:progress-slide 1.6s cubic-bezier(.65,0,.35,1) infinite; }
    @keyframes progress-slide { 0% { transform:translateX(-115%); } 100% { transform:translateX(335%); } }
    .progress-labels {
      display:flex; justify-content:space-between; margin:14px 2px 6px;
      font-size:10.5px; text-transform:uppercase; letter-spacing:.1em; color:var(--muted-2); font-weight:600;
    }
    .epoch-track { height:9px; }
    .epoch-track .progress-fill { background:linear-gradient(90deg,#7c3aed,#a78bfa 55%,#f472b6); box-shadow:0 0 20px -2px rgba(167,139,250,.6); }
    .val-panel {
      margin-top:14px; padding:12px 14px; border:1px solid rgba(244,114,182,.18); border-radius:14px;
      background:linear-gradient(180deg, rgba(244,114,182,.06), rgba(167,139,250,.03));
    }
    .val-panel[hidden] { display:none; }
    .val-head {
      display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;
      font-size:10.5px; text-transform:uppercase; letter-spacing:.1em; color:var(--muted-2); font-weight:700;
    }
    .val-head #valPct { color:#f9a8d4; font-size:12px; letter-spacing:.02em; }
    .val-track { height:9px; }
    .val-track .progress-fill { background:linear-gradient(90deg,#7c3aed,#f472b6); box-shadow:0 0 20px -2px rgba(244,114,182,.6); }
    .val-meta { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }
    .val-meta .meta-chip { font-size:11px; padding:5px 9px; }
    .val-meta .meta-chip.metric { border-color:rgba(244,114,182,.2); color:#fbcfe8; }
    .val-meta .meta-chip.metric b { color:#fce7f3; }
    .card { background:rgba(11,18,32,.88); border-radius:16px; }
    .card-head { margin-bottom:12px; }
    .card-title { font-size:12.5px; letter-spacing:.06em; text-transform:uppercase; }
    .two > .card { margin-top:0; }
    th, td { padding:8px 12px; }
    .kpi { padding:13px 15px; }
    .kpi-icon { width:34px; height:34px; }
    .kpi .value { font-size:22px; }
    .progress-title { font-size:19px; }
    .pipe-steps { display:flex; flex-wrap:wrap; gap:7px; align-items:center; }
    .pipe-step {
      display:inline-flex; align-items:center; gap:7px; padding:7px 12px; border-radius:999px;
      border:1px solid var(--line); background:rgba(2,6,23,.45);
      font-size:12px; color:var(--muted-2); font-weight:600;
    }
    .pipe-step .pipe-ic { font-size:11px; }
    .pipe-step.done { color:#6ee7b7; border-color:rgba(52,211,153,.35); background:rgba(52,211,153,.08); }
    .pipe-step.active { color:#7dd3fc; border-color:rgba(56,189,248,.45); background:rgba(56,189,248,.1); box-shadow:0 0 0 1px rgba(56,189,248,.15); }
    .pipe-arrow { color:var(--muted-2); font-size:11px; }
    .pipe-detail { margin-top:12px; display:flex; flex-direction:column; gap:8px; }
    .pipe-detail .progress-track { margin:0; }
    .pipe-line { font-size:12.5px; color:var(--muted); }
    .pipe-line b { color:var(--text); }
    .bar { display:inline-block; vertical-align:middle; width:64px; height:8px; border-radius:99px; background:rgba(148,163,184,.16); overflow:hidden; margin-right:7px; }
    .bar i { display:block; height:100%; border-radius:99px; background:linear-gradient(90deg,#38bdf8,#34d399); transition:width .4s ease; }
    .bar.hot i { background:linear-gradient(90deg,#f59e0b,#ef4444); }
    .bar.ram i { background:linear-gradient(90deg,#a78bfa,#38bdf8); }
    .act-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; vertical-align:1px; }
    @keyframes pipePulse { 0%,100% { box-shadow:0 0 0 1px rgba(56,189,248,.15); } 50% { box-shadow:0 0 0 5px rgba(56,189,248,.28); } }
    .pipe-step.active { animation:pipePulse 1.8s ease-in-out infinite; }
    .progress-meta { display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }
    .meta-chip {
      display:inline-flex; align-items:center; gap:7px; padding:6px 11px; border-radius:999px;
      border:1px solid var(--line); background:rgba(2,6,23,.45);
      font-size:11.5px; color:var(--muted); font-variant-numeric:tabular-nums;
    }
    .meta-chip b { color:var(--text); font-weight:600; }

    .kpi { display:flex; gap:14px; align-items:flex-start; padding:16px 17px; transition:transform .18s ease, border-color .18s ease, box-shadow .18s ease; }
    .kpi:hover { transform:translateY(-2px); border-color:rgba(148,163,184,.28); box-shadow:0 34px 70px -30px rgba(0,0,0,.9), inset 0 1px 0 rgba(255,255,255,.05); }
    .kpi-icon { width:40px; height:40px; border-radius:12px; display:grid; place-items:center; flex:none; border:1px solid transparent; }
    .kpi-icon svg { width:19px; height:19px; }
    .kpi-icon.cyan { background:rgba(56,189,248,.11); color:#7dd3fc; border-color:rgba(56,189,248,.22); }
    .kpi-icon.violet { background:rgba(167,139,250,.12); color:#c4b5fd; border-color:rgba(167,139,250,.22); }
    .kpi-icon.pink { background:rgba(244,114,182,.11); color:#f9a8d4; border-color:rgba(244,114,182,.22); }
    .kpi-icon.amber { background:rgba(251,191,36,.1); color:#fcd34d; border-color:rgba(251,191,36,.22); }
    .kpi-icon.green { background:rgba(52,211,153,.1); color:#6ee7b7; border-color:rgba(52,211,153,.22); }
    .kpi-icon.blue { background:rgba(96,165,250,.11); color:#93c5fd; border-color:rgba(96,165,250,.22); }
    .kpi-body { min-width:0; }
    .label { color:var(--muted-2); font-size:10.5px; text-transform:uppercase; letter-spacing:.1em; font-weight:700; }
    .value { font-size:25px; font-weight:750; margin-top:5px; letter-spacing:-.03em; line-height:1.1; font-variant-numeric:tabular-nums; }
    .kpi .small { margin-top:5px; }

    .two { display:grid; grid-template-columns:1.15fr .85fr; gap:16px; margin-top:16px; }
    .table-wrap {
      max-height:300px; overflow:auto; border:1px solid var(--line); border-radius:14px;
      background:rgba(2,6,23,.35);
    }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th, td { padding:10px 12px; border-bottom:1px solid rgba(148,163,184,.08); text-align:right; white-space:nowrap; vertical-align:middle; }
    th:first-child, td:first-child { text-align:left; }
    th {
      color:#93a7c4; position:sticky; top:0; background:#0c1424; z-index:1;
      font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.06em;
    }
    tbody tr { transition:background .15s; }
    tbody tr:hover { background:rgba(56,189,248,.05); }
    tbody tr:last-child td { border-bottom:0; }
    .mono { font-family:var(--mono); }
    .status-pill {
      display:inline-flex; align-items:center; gap:5px; font-size:10.5px; font-weight:700;
      letter-spacing:.04em; text-transform:uppercase; padding:3px 8px; border-radius:999px; border:1px solid transparent;
    }
    .status-pill::before { content:""; width:5px; height:5px; border-radius:50%; background:currentColor; }
    .status-pill.ok { color:#6ee7b7; background:rgba(52,211,153,.1); border-color:rgba(52,211,153,.25); }
    .status-pill.local { color:#7dd3fc; background:rgba(56,189,248,.1); border-color:rgba(56,189,248,.25); }
    .status-pill.warn { color:#fcd34d; background:rgba(251,191,36,.1); border-color:rgba(251,191,36,.25); }
    .status-pill.bad { color:#fda4af; background:rgba(251,113,133,.1); border-color:rgba(251,113,133,.25); }
    .ds-summary {
      font-size:11.5px; color:var(--muted); margin-bottom:12px; padding:9px 12px;
      border:1px dashed var(--line-2); border-radius:11px; background:rgba(2,6,23,.35);
    }
    .note { margin-top:10px; }

    .kvs { display:grid; grid-template-columns:170px 1fr; gap:9px 14px; font-size:12px; }
    .kvs .k { color:var(--muted-2); text-transform:uppercase; letter-spacing:.07em; font-size:10.5px; font-weight:600; padding-top:2px; }
    .kvs > div:nth-child(even) { color:#c7d3e8; word-break:break-word; font-family:var(--mono); font-size:11.5px; }

    .charts { display:grid; grid-template-columns:repeat(auto-fit, minmax(440px, 1fr)); gap:16px; margin-top:16px; }
    .chart-card { padding:16px; }
    .chart-head { display:flex; align-items:baseline; justify-content:space-between; gap:10px; margin-bottom:8px; }
    .chart-title { font-size:14px; font-weight:650; letter-spacing:.01em; }
    .chart-sub { font-size:11px; color:var(--muted-2); }
    canvas { width:100%; height:280px; display:block; }
    #masterChart { height:240px; }
    #gpuChart { height:200px; }
    #clusterTable { min-width:660px; }
    #clusterTable td, #clusterTable th { white-space:nowrap; }

    .log-card { min-width:0; }
    .log-window { border:1px solid var(--line); border-radius:14px; overflow:hidden; background:#050912; }
    .log-dots { display:flex; gap:6px; padding:10px 12px; border-bottom:1px solid var(--line); background:rgba(148,163,184,.04); }
    .log-dots span { width:9px; height:9px; border-radius:50%; background:#334155; }
    .log-dots span:nth-child(1) { background:#fb7185; }
    .log-dots span:nth-child(2) { background:#fbbf24; }
    .log-dots span:nth-child(3) { background:#34d399; }
    .log {
      height:350px; overflow:auto; padding:14px; font-family:var(--mono); font-size:12px; line-height:1.55;
      white-space:pre-wrap; word-break:break-word; color:#b7c6e2;
    }
    .log-tools { display:flex; align-items:center; gap:10px; min-width:0; }
    .log-download {
      flex:none; text-decoration:none; font-size:11px; font-weight:600; color:#bae6fd;
      border:1px solid rgba(56,189,248,.25); background:rgba(56,189,248,.08);
      border-radius:999px; padding:4px 9px; transition:border-color .2s, background .2s;
    }
    .log-download:hover { border-color:rgba(56,189,248,.5); background:rgba(56,189,248,.16); }

    .footer {
      margin-top:26px; padding-top:16px; border-top:1px solid var(--line);
      display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
      color:var(--muted-2); font-size:11.5px;
    }

    @media (max-width: 1100px) { .two { grid-template-columns:1fr; } .charts { grid-template-columns:1fr; } }
    @media (max-width: 720px) {
      header { padding:14px 16px; }
      main { padding:18px 16px 30px; }
      .grid { grid-template-columns:1fr; }
      .progress-pct { font-size:34px; }
      .progress-title { font-size:18px; }
      .pill { max-width:100%; }
      .select-wrap, select { width:100%; }
      .topbar-actions { width:100%; }
      .kvs { grid-template-columns:1fr; gap:2px; }
      .kvs .k { padding-top:8px; }
      .charts { grid-template-columns:1fr; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { animation-duration:.001ms !important; animation-iteration-count:1 !important; transition-duration:.001ms !important; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg>
      </div>
      <div>
        <h1>Training Dashboard</h1>
        <div class="sub">GPU cluster · live metrics · dataset intake</div>
      </div>
    </div>
    <div class="topbar-actions">
      <span class="live-pill"><span class="live-dot"></span> Live</span>
      <span class="pill" id="runName">No run detected</span>
      <div class="select-wrap">
        <select id="runSelect" aria-label="Select training run"></select>
      </div>
      <button id="refreshBtn" class="btn-refresh" title="Refresh now">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 3v6h-6"/></svg>
        <span>Refresh</span>
      </button>
    </div>
  </header>

  <main>
    <section class="card progress-card" aria-label="Training progress">
      <div class="card-head">
        <div class="card-title"><span class="dot"></span> Training Progress</div>
        <span class="badge" id="progressPhase">idle</span>
      </div>
      <div class="progress-head">
        <div>
          <div class="progress-title" id="progressTitle">Waiting for training to start</div>
          <div class="small" id="progressSub">No epoch/batch progress found in the log yet</div>
        </div>
        <div class="progress-pct" id="progressPct">—</div>
      </div>
      <div class="progress-track" id="progressTrack" role="progressbar" aria-label="Overall training progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <div class="progress-fill indeterminate" id="progressFill"></div>
      </div>
      <div class="progress-labels"><span>Overall</span><span>Current epoch</span></div>
      <div class="progress-track epoch-track" id="epochProgressTrack" role="progressbar" aria-label="Current epoch progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <div class="progress-fill" id="epochProgressFill"></div>
      </div>
      <div class="val-panel" id="valPanel" hidden>
        <div class="val-head"><span>Validation</span><span id="valPct">-</span></div>
        <div class="progress-track val-track" id="valProgressTrack" role="progressbar" aria-label="Validation progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <div class="progress-fill" id="valProgressFill"></div>
        </div>
        <div class="val-meta" id="valMeta"></div>
      </div>
      <div class="progress-meta">
        <span class="meta-chip">Batch <b id="pBatch">-</b></span>
        <span class="meta-chip">Elapsed <b id="pElapsed">-</b></span>
        <span class="meta-chip">Remaining <b id="pEta">-</b></span>
        <span class="meta-chip">Speed <b id="pSpeed">-</b></span>
        <span class="meta-chip" id="pLossWrap">Loss <b id="pLoss">-</b></span>
      </div>
    </section>

    <div class="two" style="margin-top:16px;">
      <section class="card" aria-label="Pipeline stages">
      <div class="card-head"><div class="card-title"><span class="dot"></span> Pipeline</div><span class="muted" id="pipeUpdated">-</span></div>
      <div class="pipe-steps" id="pipeSteps"></div>
      <div class="pipe-detail" id="pipeDetail">Waiting for pipeline data…</div>
    </section>

      <section class="card" aria-label="Live activity">
      <div class="card-head"><div class="card-title"><span class="dot"></span> Live Activity</div><span class="muted" id="activityUpdated">-</span></div>
      <div class="progress-head" style="margin-bottom:8px;">
        <div>
          <div class="progress-title" id="activityTitle" style="font-size:18px;">Waiting…</div>
          <div class="small" id="activityDetail">No activity parsed yet</div>
        </div>
        <div class="progress-pct" id="activityPct" style="font-size:22px;">—</div>
      </div>
      <div class="progress-track val-track" id="activityTrack" role="progressbar" aria-label="Current activity progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <div class="progress-fill indeterminate" id="activityFill"></div>
      </div>
      <div class="pipe-detail" id="activityFeed" style="margin-top:12px;"></div>
      </section>
    </div>

    <section class="card" style="margin-top:16px;" aria-label="Master validation and overfit guard">
      <div class="card-head"><div class="card-title"><span class="dot"></span> Master Validation &amp; Overfit Guard</div><span class="badge" id="guardVerdict">tracking</span></div>
      <div class="pipe-line" id="guardBest">Best epoch: -</div>
      <div class="chart-head" style="margin-top:10px;"><div class="chart-title">Master-evaluated mAP per epoch</div><div class="chart-sub">student snapshots evaluated on the master GPU (val split)</div></div>
      <canvas id="masterChart" width="900" height="240"></canvas>
      <div class="table-wrap" style="max-height:220px;margin-top:10px;">
        <table id="guardTable"><thead><tr><th>Epoch</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50-95</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="pipe-detail" id="guardAlerts"></div>
    </section>

    <section class="grid" aria-label="Key metrics">
      <article class="card kpi">
        <div class="kpi-icon cyan" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 3v6h-6"/></svg></div>
        <div class="kpi-body">
          <div class="label">Epoch</div>
          <div class="value" id="epoch">-</div>
          <div class="small" id="epochSub">-</div>
        </div>
      </article>
      <article class="card kpi">
        <div class="kpi-icon violet" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg></div>
        <div class="kpi-body">
          <div class="label">mAP50(B)</div>
          <div class="value" id="map50">-</div>
          <div class="small">Best: <span id="bestMap50">-</span></div>
        </div>
      </article>
      <article class="card kpi">
        <div class="kpi-icon pink" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/></svg></div>
        <div class="kpi-body">
          <div class="label">mAP50-95(B)</div>
          <div class="value" id="map5095">-</div>
          <div class="small">Best: <span id="bestMap5095">-</span></div>
        </div>
      </article>
      <article class="card kpi">
        <div class="kpi-icon amber" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg></div>
        <div class="kpi-body">
          <div class="label">Train / Val Box Loss</div>
          <div class="value" id="boxLoss">-</div>
          <div class="small">Val: <span id="valBoxLoss">-</span></div>
        </div>
      </article>
      <article class="card kpi">
        <div class="kpi-icon green" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a9 9 0 1 0 9 9"/><path d="M12 12l6-6"/><circle cx="12" cy="12" r="1.5"/></svg></div>
        <div class="kpi-body">
          <div class="label">Precision / Recall</div>
          <div class="value" id="pr">-</div>
          <div class="small">Last logged epoch</div>
        </div>
      </article>
      <article class="card kpi">
        <div class="kpi-icon blue" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/></svg></div>
        <div class="kpi-body">
          <div class="label">GPU</div>
          <div class="value" id="gpuUtil">-</div>
          <div class="small" id="gpuMem">-</div>
        </div>
      </article>
    </section>

    <div class="two">
      <section class="card">
        <div class="card-head"><div class="card-title"><span class="dot"></span> Dataset / Download Status</div><span class="muted" id="dsUpdated">-</span></div>
        <div class="ds-summary" id="dsSummary"></div>
        <div class="table-wrap" style="max-height:270px;">
          <table id="dsTable"><thead><tr><th>Path</th><th>Files</th><th>Size</th><th>Last modified</th></tr></thead><tbody></tbody></table>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><div class="card-title"><span class="dot"></span> Cluster GPUs</div><span class="muted" id="clusterUpdated">-</span></div>
        <div class="table-wrap" style="max-height:270px;">
          <table id="clusterTable"><thead><tr><th>Node</th><th>Role</th><th>GPU</th><th>Util</th><th>Memory</th><th>RAM avail</th><th>Temp</th><th>Power</th><th>Status</th></tr></thead><tbody></tbody></table>
        </div>
        <div class="small muted note">Remote nodes queried via HTTP GPU agent :8767, fallback SSH key auth (per-host users in CLUSTER_NODES: ip[:role][:user]).</div>
      </section>
    </div>

    <section class="card" style="margin-top:16px;" aria-label="GPU utilization history">
      <div class="card-head"><div class="card-title"><span class="dot"></span> GPU Utilization — Live</div><span class="muted">rolling history from dashboard polls (master · worker1 · worker2)</span></div>
      <canvas id="gpuChart" width="900" height="200"></canvas>
    </section>

    <section class="card" style="margin-top:16px;">
      <div class="card-head"><div class="card-title"><span class="dot"></span> System / Run Info</div><span class="muted" id="sysUpdated">-</span></div>
      <div class="kvs" id="sysInfo"></div>
    </section>

    <section class="charts" aria-label="Training charts">
      <article class="card chart-card">
        <div class="chart-head"><div class="chart-title">mAP</div><div class="chart-sub">mAP50 vs mAP50-95</div></div>
        <canvas id="mapChart" width="900" height="280"></canvas>
      </article>
      <article class="card chart-card">
        <div class="chart-head"><div class="chart-title">Training Losses</div><div class="chart-sub">box · cls · dfl</div></div>
        <canvas id="lossChart" width="900" height="280"></canvas>
      </article>
      <article class="card chart-card">
        <div class="chart-head"><div class="chart-title">Validation Losses</div><div class="chart-sub">box · cls · dfl</div></div>
        <canvas id="valLossChart" width="900" height="280"></canvas>
      </article>
      <article class="card chart-card">
        <div class="chart-head"><div class="chart-title">Precision / Recall</div><div class="chart-sub">per epoch</div></div>
        <canvas id="prChart" width="900" height="280"></canvas>
      </article>
    </section>

    <div class="two">
      <section class="card log-card">
        <div class="card-head">
          <div class="card-title"><span class="dot"></span> Terminal Output</div>
          <div class="log-tools"><span class="muted mono" id="logPath"></span><a class="log-download" href="/log" download>download</a></div>
        </div>
        <div class="log-window">
          <div class="log-dots" aria-hidden="true"><span></span><span></span><span></span></div>
          <div class="log" id="logBox">Waiting for log output...</div>
        </div>
      </section>
      <section class="card">
        <div class="card-head"><div class="card-title"><span class="dot"></span> Recent Epochs</div><span class="muted">results.csv</span></div>
        <div class="table-wrap"><table id="tbl"><thead></thead><tbody></tbody></table></div>
      </section>
    </div>

    <footer class="footer">
      <span>Auto-refreshes every 3 seconds</span>
      <span>Nidar training observability</span>
    </footer>
  </main>

<script>
let selectedRun = '';
const COLORS = ['#38bdf8','#a78bfa','#34d399','#fbbf24','#f472b6','#fb7185','#22d3ee','#facc15'];
const SANS = 'Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif';
function fmt(v, d=4){ if(v===null||v===undefined||v===''||Number.isNaN(Number(v))) return '-'; return Number(v).toFixed(d); }
function pick(row, keys){ for(const k of keys){ if(row[k]!==undefined && row[k] !== '') return Number(row[k]); } return null; }
function bytes(n){ if(n==null) return '-'; const u=['B','KB','MB','GB','TB']; let i=0,x=Number(n); while(x>=1024&&i<u.length-1){x/=1024;i++;} return `${x.toFixed(i?1:0)} ${u[i]}`; }

function clampPct(v){ if(v==null || Number.isNaN(Number(v))) return 0; return Math.max(0, Math.min(100, Number(v))); }

function renderProgress(p, run, rows){
  const fill=document.getElementById('progressFill');
  const epochFill=document.getElementById('epochProgressFill');
  const pctEl=document.getElementById('progressPct');
  const titleEl=document.getElementById('progressTitle');
  const subEl=document.getElementById('progressSub');
  const phaseEl=document.getElementById('progressPhase');
  const track=document.getElementById('progressTrack');
  const epochTrack=document.getElementById('epochProgressTrack');
  if(!fill) return;
  // Fallback for an older backend: derive overall progress from results.csv + args epochs.
  if(!p && run && run.total_epochs){
    const done=(rows||[]).length;
    p={percent: done/run.total_epochs*100, epoch_percent: done?100:0, epoch: done, total_epochs: run.total_epochs,
       phase: done?'between_epochs':'starting', label: done?`Epoch ${done} / ${run.total_epochs} complete`:`Starting training — ${run.total_epochs} epochs planned`,
       detail:'Waiting for next epoch / validation'};
  }
  p = p || {};
  const phase = p.phase || 'idle';
  phaseEl.textContent = phase.replace(/_/g, ' ');
  phaseEl.dataset.phase = phase;
  titleEl.textContent = p.label || 'Waiting for training to start';
  const lossParts=[];
  if(p.box_loss!=null) lossParts.push(`box ${p.box_loss}`);
  if(p.cls_loss!=null) lossParts.push(`cls ${p.cls_loss}`);
  if(p.dfl_loss!=null) lossParts.push(`dfl ${p.dfl_loss}`);
  if(p.gpu_mem!=null) lossParts.push(`GPU ${p.gpu_mem}`);
  subEl.textContent = [p.detail, lossParts.join(' · ')].filter(Boolean).join(' · ') || 'No epoch/batch progress found in the log yet';

  document.getElementById('pBatch').textContent =
    (p.batch!=null && p.total_batches!=null) ? `${p.batch} / ${p.total_batches}` : '-';
  document.getElementById('pElapsed').textContent = p.elapsed_overall || p.elapsed || '-';
  document.getElementById('pEta').textContent = p.eta_overall || p.eta || '-';
  document.getElementById('pSpeed').textContent = p.speed || '-';
  document.getElementById('pLoss').textContent = lossParts.length ? lossParts.join(' · ') : '-';

  const valPanel=document.getElementById('valPanel');
  const valFill=document.getElementById('valProgressFill');
  const valTrack=document.getElementById('valProgressTrack');
  const valPct=document.getElementById('valPct');
  const valMeta=document.getElementById('valMeta');
  const hasVal = p.val_percent!=null || p.val_batch!=null || p.val_metrics;
  valPanel.hidden = !hasVal;
  if(hasVal){
    if(p.val_percent!=null){
      const vp=clampPct(p.val_percent);
      valFill.style.width=vp.toFixed(2)+'%';
      valTrack.setAttribute('aria-valuenow', String(Math.round(vp)));
      valPct.textContent = vp.toFixed(1)+'%';
    } else {
      valFill.style.width='0%';
      valTrack.setAttribute('aria-valuenow','0');
      valPct.textContent='-';
    }
    const bits=[];
    const add=(html, metric)=>bits.push({html, metric});
    if(p.val_batch!=null && p.val_total!=null) add(`Batch <b>${p.val_batch} / ${p.val_total}</b>`);
    if(p.val_speed) add(`Speed <b>${p.val_speed}</b>`);
    if(p.val_elapsed) add(`Elapsed <b>${p.val_elapsed}</b>`);
    if(p.val_eta) add(`ETA <b>${p.val_eta}</b>`);
    const vm=p.val_metrics;
    if(vm){
      if(vm.precision!=null) add(`P <b>${Number(vm.precision).toFixed(3)}</b>`, true);
      if(vm.recall!=null) add(`R <b>${Number(vm.recall).toFixed(3)}</b>`, true);
      if(vm.map50!=null) add(`mAP50 <b>${Number(vm.map50).toFixed(3)}</b>`, true);
      if(vm.map5095!=null) add(`mAP50-95 <b>${Number(vm.map5095).toFixed(3)}</b>`, true);
    }
    valMeta.innerHTML = bits.map(b=>`<span class="meta-chip${b.metric?' metric':''}">${b.html}</span>`).join('');
  }

  if(p.percent==null){
    // No numeric progress yet (preparing/downloading): animated indeterminate loading bar.
    fill.classList.add('indeterminate');
    fill.style.width='';
    epochFill.style.width='0%';
    pctEl.textContent='—';
    track.setAttribute('aria-valuenow','0');
    track.setAttribute('aria-valuetext','In progress, percentage not available yet');
    epochTrack.setAttribute('aria-valuenow','0');
    return;
  }
  const overall=clampPct(p.percent);
  const epochPct=clampPct(p.epoch_percent!=null ? p.epoch_percent : p.batch_percent);
  fill.classList.remove('indeterminate');
  fill.style.width=overall.toFixed(2)+'%';
  epochFill.style.width=epochPct.toFixed(2)+'%';
  pctEl.textContent = overall.toFixed(1)+'%';
  track.setAttribute('aria-valuenow', String(Math.round(overall)));
  track.setAttribute('aria-valuetext', `${overall.toFixed(1)}% complete${p.total_epochs?`, epoch ${p.epoch} of ${p.total_epochs}`:''}`);
  epochTrack.setAttribute('aria-valuenow', String(Math.round(epochPct)));
}

function hexToRgba(hex, a){
  const h=hex.replace('#','');
  const full=h.length===3 ? h.split('').map(c=>c+c).join('') : h;
  const n=parseInt(full,16);
  return `rgba(${(n>>16)&255}, ${(n>>8)&255}, ${n&255}, ${a})`;
}

function roundRect(ctx,x,y,w,h,r){
  ctx.beginPath();
  ctx.moveTo(x+r,y);
  ctx.arcTo(x+w,y,x+w,y+h,r);
  ctx.arcTo(x+w,y+h,x,y+h,r);
  ctx.arcTo(x,y+h,x,y,r);
  ctx.arcTo(x,y,x+w,y,r);
  ctx.closePath();
}

function sizeCanvas(c){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = c.getBoundingClientRect();
  const W = Math.max(260, Math.round(rect.width || 900));
  const H = Math.max(180, Math.round(rect.height || 280));
  const pw = Math.round(W*dpr), ph = Math.round(H*dpr);
  if(c.width!==pw || c.height!==ph){ c.width=pw; c.height=ph; }
  const ctx=c.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  return {ctx,W,H};
}

function niceTicks(min,max,count){
  const span=(max-min)||1;
  const step0=span/count;
  const mag=Math.pow(10,Math.floor(Math.log10(step0)));
  const norm=step0/mag;
  const step=(norm<=1?1:norm<=2?2:norm<=5?5:10)*mag;
  const lo=Math.floor(min/step)*step, hi=Math.ceil(max/step)*step;
  const ticks=[];
  for(let v=lo;v<=hi+step*0.5;v+=step) ticks.push(v);
  return ticks;
}

function smoothTo(ctx, pts){
  for(let i=0;i<pts.length-1;i++){
    const p0=pts[i-1]||pts[i], p1=pts[i], p2=pts[i+1], p3=pts[i+2]||p2;
    ctx.bezierCurveTo(p1.x+(p2.x-p0.x)/6, p1.y+(p2.y-p0.y)/6, p2.x-(p3.x-p1.x)/6, p2.y-(p3.y-p1.y)/6, p2.x, p2.y);
  }
}

function drawChart(canvasId, series, labels) {
  const c = document.getElementById(canvasId);
  if(!c) return;
  const {ctx,W,H}=sizeCanvas(c);
  const pad={l:58,r:18,t:40,b:32};
  ctx.clearRect(0,0,W,H);

  const plotBg=ctx.createLinearGradient(0,pad.t,0,H-pad.b);
  plotBg.addColorStop(0,'rgba(56,189,248,.035)');
  plotBg.addColorStop(1,'rgba(15,23,42,0)');
  ctx.fillStyle=plotBg;
  ctx.fillRect(pad.l,pad.t,W-pad.l-pad.r,H-pad.t-pad.b);

  const all = series.flatMap(s=>s.values).filter(v=>v!==null && v!==undefined && !Number.isNaN(v));
  if(!all.length){
    ctx.fillStyle='#5f6f8d'; ctx.font='12px '+SANS; ctx.textAlign='center'; ctx.textBaseline='middle';
    ctx.fillText('Awaiting training data', W/2, H/2);
    ctx.textAlign='start'; ctx.textBaseline='alphabetic';
    return;
  }
  let min=Math.min(...all), max=Math.max(...all);
  if(min===max){ min -= 1; max += 1; }
  const ticks=niceTicks(min,max,4);
  min=ticks[0]; max=ticks[ticks.length-1];
  const x0=pad.l,x1=W-pad.r,y0=H-pad.b,y1=pad.t;
  const n=Math.max(labels.length,1);
  const X=i=>n===1?(x0+x1)/2:x0+i*(x1-x0)/(n-1);
  const Y=v=>y0-((v-min)/(max-min||1))*(y0-y1);

  ctx.lineWidth=1; ctx.font='11px '+SANS; ctx.textAlign='right'; ctx.textBaseline='middle';
  const span=max-min;
  const dec = span>=100?0 : span>=10?1 : span>=1?2 : span>=0.1?3 : 4;
  ticks.forEach(t=>{
    const y=Y(t);
    ctx.strokeStyle='rgba(148,163,184,.1)';
    ctx.beginPath(); ctx.moveTo(x0,y); ctx.lineTo(x1,y); ctx.stroke();
    ctx.fillStyle='#5f6f8d';
    ctx.fillText(t.toFixed(dec), x0-10, y);
  });
  ctx.textAlign='center'; ctx.textBaseline='alphabetic';
  const step=Math.max(1,Math.ceil(n/7));
  labels.forEach((lab,i)=>{
    if(i%step!==0 && i!==n-1) return;
    ctx.fillStyle='#5f6f8d';
    ctx.fillText(String(lab), X(i), H-11);
  });

  series.forEach((s,si)=>{
    const color=COLORS[si%COLORS.length];
    const pts=s.values.map((v,i)=> (v===null||v===undefined||Number.isNaN(v)) ? null : {x:X(i), y:Y(v)});
    const segs=[]; let cur=[];
    pts.forEach(p=>{ if(p){ cur.push(p); } else if(cur.length){ segs.push(cur); cur=[]; } });
    if(cur.length) segs.push(cur);

    segs.forEach(seg=>{
      if(seg.length===1){
        ctx.fillStyle=color; ctx.beginPath(); ctx.arc(seg[0].x,seg[0].y,2.5,0,Math.PI*2); ctx.fill();
        return;
      }
      const grad=ctx.createLinearGradient(0,y1,0,y0);
      grad.addColorStop(0,hexToRgba(color,.22));
      grad.addColorStop(1,hexToRgba(color,0));
      ctx.beginPath();
      ctx.moveTo(seg[0].x,y0);
      ctx.lineTo(seg[0].x,seg[0].y);
      smoothTo(ctx,seg);
      ctx.lineTo(seg[seg.length-1].x,y0);
      ctx.closePath();
      ctx.fillStyle=grad; ctx.fill();

      ctx.beginPath();
      ctx.moveTo(seg[0].x,seg[0].y);
      smoothTo(ctx,seg);
      ctx.strokeStyle=color; ctx.lineWidth=2.2; ctx.lineJoin='round'; ctx.lineCap='round';
      ctx.shadowColor=hexToRgba(color,.5); ctx.shadowBlur=10; ctx.stroke(); ctx.shadowBlur=0;

      const last=seg[seg.length-1];
      ctx.fillStyle=color; ctx.beginPath(); ctx.arc(last.x,last.y,3,0,Math.PI*2); ctx.fill();
    });

    const lx=x0+si*150, ly=16;
    ctx.fillStyle=hexToRgba(color,.14);
    roundRect(ctx,lx,ly-9,10,10,3); ctx.fill();
    ctx.fillStyle=color;
    roundRect(ctx,lx+2.5,ly-6.5,5,5,1.5); ctx.fill();
    ctx.fillStyle='#a8b6cf'; ctx.font='11.5px '+SANS; ctx.textAlign='left'; ctx.textBaseline='middle';
    ctx.fillText(s.name,lx+17,ly-3.5);
    ctx.textAlign='start'; ctx.textBaseline='alphabetic';
  });
}

function renderPipeline(pl){
  const steps=document.getElementById('pipeSteps');
  if(!steps) return;
  const detail=document.getElementById('pipeDetail');
  document.getElementById('pipeUpdated').textContent = pl ? ('updated '+new Date().toLocaleTimeString()) : '-';
  if(!pl || !pl.stages){ steps.innerHTML=''; detail.textContent='No pipeline data yet'; return; }
  const icons={done:'✓',active:'●',pending:'○'};
  steps.innerHTML=(pl.stages||[]).map((s,i)=>`${i?'<span class="pipe-arrow">→</span>':''}<span class="pipe-step ${s.state}"><span class="pipe-ic">${icons[s.state]||'○'}</span>${s.label}</span>`).join('');
  const lines=[];
  const d=pl.distill;
  if(d){
    const pct=d.percent!=null?Number(d.percent).toFixed(1):'-';
    lines.push(`<div class="pipe-line">Pseudo-labelling: <b>${d.done} / ${d.total}</b> images (${pct}%)${d.finished?' — complete':' — in progress on rank 0 (worker1), rank 1 waiting'}</div>`);
    lines.push(`<div class="progress-track val-track"><div class="progress-fill" style="width:${clampPct(d.percent)}%"></div></div>`);
    if(d.summary) lines.push(`<div class="pipe-line">Distill set: <b>${d.summary.gt_boxes}</b> GT boxes + <b>${d.summary.teacher_boxes}</b> teacher boxes (rejected ${d.summary.rejected_dup} dup · ${d.summary.rejected_shape} invalid · ${d.summary.rejected_conf} low-conf)</div>`);
  }
  const fmtEv=(name,m)=>m?`<div class="pipe-line">${name}: P <b>${Number(m.precision).toFixed(3)}</b> · R <b>${Number(m.recall).toFixed(3)}</b> · mAP50 <b>${Number(m.map50).toFixed(3)}</b> · mAP50-95 <b>${Number(m.map5095).toFixed(3)}</b></div>`:'';
  lines.push(fmtEv('Teacher validation', pl.teacher_eval));
  lines.push(fmtEv('Student validation', pl.student_eval));
  detail.innerHTML=lines.filter(Boolean).join('') || 'Stages appear here as the pipeline advances.';
}

function renderActivity(a){
  const titleEl=document.getElementById('activityTitle');
  if(!titleEl) return;
  const detailEl=document.getElementById('activityDetail');
  const pctEl=document.getElementById('activityPct');
  const fill=document.getElementById('activityFill');
  const track=document.getElementById('activityTrack');
  const feedEl=document.getElementById('activityFeed');
  document.getElementById('activityUpdated').textContent = a ? ('updated '+new Date().toLocaleTimeString()) : '-';
  if(!a || !a.current){
    titleEl.textContent='Waiting for activity…';
    detailEl.textContent='No recognizable pipeline activity in the log tail yet';
    pctEl.textContent='—';
    fill.classList.add('indeterminate'); fill.style.width='';
    track.setAttribute('aria-valuenow','0');
    if(feedEl) feedEl.innerHTML='';
    return;
  }
  const c=a.current;
  titleEl.textContent=c.label||'Working…';
  detailEl.textContent=c.detail||'';
  if(c.percent!=null){
    const p=clampPct(c.percent);
    fill.classList.remove('indeterminate');
    fill.style.width=p.toFixed(1)+'%';
    pctEl.textContent=p.toFixed(0)+'%';
    track.setAttribute('aria-valuenow', String(Math.round(p)));
  } else {
    fill.classList.add('indeterminate'); fill.style.width='';
    pctEl.textContent='…';
    track.setAttribute('aria-valuenow','0');
  }
  if(feedEl){
    feedEl.innerHTML='';
    const dotColors = {
      'Dataset download': '#38bdf8', 'Dataset merge': '#38bdf8', 'SAHI slicing': '#a78bfa',
      'Label scanning': '#34d399', 'Caching images': '#34d399', 'Label cache': '#34d399',
      'Dataloader ready': '#34d399', 'Teacher training': '#f59e0b', 'Teacher evaluation': '#f472b6',
      'Validation': '#f472b6', 'Pseudo-labelling': '#f59e0b', 'Pseudo-labelling done': '#34d399',
      'Online KD': '#a78bfa', 'Training': '#38bdf8', 'Rect fine-tune': '#38bdf8',
      'Student evaluation': '#f472b6', 'Export': '#34d399',
    };
    (a.recent||[]).forEach(ev=>{
      const div=document.createElement('div');
      div.className='pipe-line mono';
      div.style.fontSize='11.5px';
      div.innerHTML = `<span class="act-dot" style="background:${dotColors[ev.label] || '#8fa0bd'}"></span>`;
      div.appendChild(document.createTextNode(ev.percent!=null ? `${ev.label}: ${ev.detail} (${Math.round(ev.percent)}%)` : `${ev.label}: ${ev.detail}`));
      feedEl.appendChild(div);
    });
  }
}

function renderMasterGuard(g){
  const badge=document.getElementById('guardVerdict');
  if(!badge) return;
  const bestEl=document.getElementById('guardBest');
  const tbody=document.querySelector('#guardTable tbody');
  const alertsEl=document.getElementById('guardAlerts');
  if(!g){
    badge.textContent='no data yet';
    bestEl.textContent='Master validator has not evaluated a snapshot yet.';
    if(tbody) tbody.innerHTML='';
    if(alertsEl) alertsEl.innerHTML='';
    drawChart('masterChart', [], []);
    return;
  }
  const verdict=g.verdict||'tracking';
  badge.textContent=verdict.replace(/_/g,' ');
  badge.style.color = verdict.includes('STOP') ? '#fda4af' : verdict.includes('WARNING') ? '#fcd34d' : '';
  badge.style.borderColor = verdict.includes('STOP') ? 'rgba(251,113,133,.5)' : verdict.includes('WARNING') ? 'rgba(251,191,36,.5)' : '';
  const b=g.best;
  bestEl.innerHTML = b && b.epoch!=null ? `Best epoch: <b>${b.epoch}</b> (mAP50-95 <b>${Number(b.map5095).toFixed(4)}</b>) — snapshot preserved in runs_person/yolo11n_person_student_max_range/snapshots/` : 'Best epoch: - (no snapshot evaluated yet)';
  const rows=g.evaluated||[];
  const epochs=rows.map(r=>String(r.epoch));
  drawChart('masterChart',
    [{name:'mAP50',values:rows.map(r=>r.map50)},{name:'mAP50-95',values:rows.map(r=>r.map5095)}],
    epochs);
  if(tbody){
    tbody.innerHTML='';
    rows.slice().reverse().forEach(r=>{
      const tr=document.createElement('tr');
      tr.innerHTML=`<td>${r.epoch}</td><td>${Number(r.precision).toFixed(3)}</td><td>${Number(r.recall).toFixed(3)}</td><td>${Number(r.map50).toFixed(3)}</td><td>${Number(r.map5095).toFixed(3)}</td>`;
      tbody.appendChild(tr);
    });
  }
  if(alertsEl){
    alertsEl.innerHTML='';
    (g.alerts_tail||[]).forEach(line=>{
      const div=document.createElement('div');
      div.className='pipe-line';
      div.textContent=line;
      alertsEl.appendChild(div);
    });
  }
}

function renderMetrics(data){
  const runs = data.runs || [];
  const sel = document.getElementById('runSelect');
  sel.innerHTML = '';
  runs.forEach(r=>{ const o=document.createElement('option'); o.value=r.path; o.textContent=r.label; sel.appendChild(o); });
  if(selectedRun && runs.some(r=>r.path===selectedRun)) sel.value = selectedRun;
  else if(runs.length) { selectedRun = runs[0].path; sel.value = selectedRun; }
  const run = data.selected;
  document.getElementById('runName').textContent = run ? run.label : 'No run detected';
  const rows = (run && run.rows) || [];
  const last = rows[rows.length-1] || {};
  const epochs = rows.map(r=>pick(r,['epoch']) ?? '');
  const map50 = rows.map(r=>pick(r,['metrics/mAP50(B)','metrics/mAP50']));
  const map5095 = rows.map(r=>pick(r,['metrics/mAP50-95(B)','metrics/mAP50-95']));
  const box = rows.map(r=>pick(r,['train/box_loss']));
  const cls = rows.map(r=>pick(r,['train/cls_loss']));
  const dfl = rows.map(r=>pick(r,['train/dfl_loss']));
  const vbox = rows.map(r=>pick(r,['val/box_loss']));
  const vcls = rows.map(r=>pick(r,['val/cls_loss']));
  const vdfl = rows.map(r=>pick(r,['val/dfl_loss']));
  const p = rows.map(r=>pick(r,['metrics/precision(B)','metrics/precision']));
  const r = rows.map(r=>pick(r,['metrics/recall(B)','metrics/recall']));
  renderProgress(data.progress, run, rows);
  renderPipeline(data.pipeline);
  renderActivity(data.activity);
  renderMasterGuard(data.master_guard);
  document.getElementById('epoch').textContent = last.epoch !== undefined ? (Number(last.epoch)+1) : ((data.progress && data.progress.epoch) || '-');
  document.getElementById('epochSub').textContent = rows.length ? `${rows.length} logged epoch(s)` : 'No epochs logged yet';
  if(data.progress && data.progress.total_epochs){
    document.getElementById('epochSub').textContent += ` · of ${data.progress.total_epochs} planned` +
      (data.progress.percent!=null ? ` · ${clampPct(data.progress.percent).toFixed(1)}% overall` : '');
  }
  document.getElementById('map50').textContent = fmt(map50[map50.length-1]);
  document.getElementById('map5095').textContent = fmt(map5095[map5095.length-1]);
  const b50 = map50.filter(v=>v!==null); const b5095 = map5095.filter(v=>v!==null);
  document.getElementById('bestMap50').textContent = b50.length? Math.max(...b50).toFixed(4):'-';
  document.getElementById('bestMap5095').textContent = b5095.length? Math.max(...b5095).toFixed(4):'-';
  document.getElementById('boxLoss').textContent = fmt(box[box.length-1]);
  document.getElementById('valBoxLoss').textContent = fmt(vbox[vbox.length-1]);
  const lp = p[p.length-1], lr = r[r.length-1];
  document.getElementById('pr').textContent = (lp==null&&lr==null)?'-':`${fmt(lp,3)} / ${fmt(lr,3)}`;
  drawChart('mapChart', [{name:'mAP50',values:map50},{name:'mAP50-95',values:map5095}], epochs);
  drawChart('lossChart', [{name:'box',values:box},{name:'cls',values:cls},{name:'dfl',values:dfl}], epochs);
  drawChart('valLossChart', [{name:'val/box',values:vbox},{name:'val/cls',values:vcls},{name:'val/dfl',values:vdfl}], epochs);
  drawChart('prChart', [{name:'precision',values:p},{name:'recall',values:r}], epochs);
  const thead = document.querySelector('#tbl thead'); const tbody = document.querySelector('#tbl tbody'); thead.innerHTML=''; tbody.innerHTML='';
  const cols = ['epoch','train/box_loss','train/cls_loss','train/dfl_loss','metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)','val/box_loss','val/cls_loss','val/dfl_loss'];
  const present = cols.filter(c=>rows.length===0 || rows.some(row=>row[c]!==undefined));
  const trh=document.createElement('tr'); present.forEach(c=>{const th=document.createElement('th'); th.textContent=c.replace('metrics/','').replace('(B)',''); trh.appendChild(th);}); thead.appendChild(trh);
  rows.slice(-30).reverse().forEach(row=>{ const tr=document.createElement('tr'); present.forEach(c=>{ const td=document.createElement('td'); td.textContent = row[c]!==undefined ? row[c] : ''; tr.appendChild(td); }); tbody.appendChild(tr); });
}

function renderStatus(data){
  const gpu = data.gpu || {};
  document.getElementById('gpuUtil').textContent = gpu.util || '-';
  document.getElementById('gpuMem').textContent = gpu.mem || '-';
  const ds = data.datasets || {};
  document.getElementById('dsUpdated').textContent = new Date().toLocaleTimeString();
  document.getElementById('dsSummary').textContent = `Root: ${ds.root || '-'} | Total: ${ds.total_files||0} files, ${bytes(ds.total_bytes||0)} | Top-level items: ${(ds.entries||[]).length}`;
  const tbody = document.querySelector('#dsTable tbody'); tbody.innerHTML='';
  (ds.entries||[]).forEach(e=>{
    const tr=document.createElement('tr');
    tr.innerHTML = `<td class="mono">${e.path}</td><td>${e.files}</td><td>${bytes(e.bytes)}</td><td class="muted">${e.mtime || '-'}</td>`;
    tbody.appendChild(tr);
  });

  // cluster GPUs (+ rolling util history chart)
  const cbody = document.querySelector('#clusterTable tbody'); cbody.innerHTML='';
  const gpuHist = window.__gpuHist || (window.__gpuHist = {labels: [], master: [], worker1: [], worker2: []});
  const utilOf = node => {
    const g = (node.gpus || [])[0];
    const v = g ? parseFloat(g.util) : NaN;
    return Number.isFinite(v) ? v : null;
  };
  const byRole = {};
  (data.cluster || []).forEach(node => { byRole[node.role] = node; });
  gpuHist.labels.push(new Date().toLocaleTimeString());
  ['master', 'worker1', 'worker2'].forEach(r => {
    gpuHist[r].push(byRole[r] ? utilOf(byRole[r]) : null);
    if (gpuHist[r].length > 120) { gpuHist[r].shift(); }
  });
  if (gpuHist.labels.length > 120) gpuHist.labels.shift();
  drawChart('gpuChart', [
    {name: 'worker1', values: gpuHist.worker1},
    {name: 'worker2', values: gpuHist.worker2},
    {name: 'master', values: gpuHist.master},
  ], gpuHist.labels);
  const bar = (pct, cls) => {
    const p = (pct == null || !Number.isFinite(pct)) ? 0 : Math.max(0, Math.min(100, pct));
    return `<span class="bar ${cls || ''}"><i style="width:${p.toFixed(0)}%"></i></span>`;
  };
  (data.cluster || []).forEach(node=>{
    if(node.gpus && node.gpus.length){
      node.gpus.forEach(g=>{
        const tr=document.createElement('tr');
        const status = node.ok ? (node.local ? 'local' : 'online') : 'offline';
        const statusClass = node.ok ? (node.local ? 'local' : 'ok') : 'bad';
        const u = parseFloat(g.util);
        const memParts = String(g.memory || '').split('/');
        const memPct = memParts.length === 2 ? (parseFloat(memParts[0]) / parseFloat(memParts[1]) * 100) : NaN;
        const host = node.host || {};
        const ramPct = host.ram_total_mb ? (host.ram_avail_mb / host.ram_total_mb * 100) : NaN;
        const ramCell = host.ram_avail_mb != null ? `${bar(ramPct, 'ram')}${(host.ram_avail_mb/1024).toFixed(1)} GB` : '-';
        tr.innerHTML = `<td class="mono">${node.ip}${node.local?' <span class="muted">· this node</span>':''}</td><td>${node.role||'-'}</td><td>${g.name||'-'} [${g.index}]</td><td>${bar(u, u >= 90 ? 'hot' : '')}${g.util||'-'}</td><td>${bar(memPct, memPct >= 85 ? 'hot' : '')}${g.memory||'-'}</td><td>${ramCell}</td><td>${g.temp||'-'}</td><td>${g.power||'-'}</td><td><span class="status-pill ${statusClass}">${status}</span></td>`;
        cbody.appendChild(tr);
      });
    } else {
      const tr=document.createElement('tr');
      const status = node.ok ? 'no gpu' : 'offline';
      const statusClass = node.ok ? 'warn' : 'bad';
      tr.innerHTML = `<td class="mono">${node.ip}${node.local?' <span class="muted">· this node</span>':''}</td><td>${node.role||'-'}</td><td colspan="6" class="muted">${node.ok ? 'No GPUs reported' : 'Could not query GPUs'}</td><td><span class="status-pill ${statusClass}">${status}</span></td>`;
      cbody.appendChild(tr);
    }
  });
  document.getElementById('clusterUpdated').textContent = 'updated ' + new Date().toLocaleTimeString();
  const sys = data.system || {};
  const kv = document.getElementById('sysInfo'); kv.innerHTML='';
  const pairs = [
    ['Time', new Date().toLocaleTimeString()],
    ['Master', sys.master || '-'],
    ['Role', sys.role || '-'],
    ['Log file', sys.log_file || '-'],
    ['Log size', bytes(sys.log_size || 0)],
    ['Log updated', sys.log_age === undefined || sys.log_age === null ? '-' : (sys.log_age + 's ago' + (sys.log_stale ? ' · STALE' : ''))],
    ['Latest run', sys.latest_run || '-'],
    ['Python', sys.python || '-'],
  ];
  pairs.forEach(([k,v])=>{ const a=document.createElement('div'); a.className='k'; a.textContent=k; const b=document.createElement('div'); b.textContent=v; kv.appendChild(a); kv.appendChild(b); });
  document.getElementById('sysUpdated').textContent = 'updated ' + new Date().toLocaleTimeString();
  const logBox = document.getElementById('logBox');
  const atBottom = (logBox.scrollTop + logBox.clientHeight) >= (logBox.scrollHeight - 40);
  logBox.textContent = data.log_tail || 'Waiting for log output...';
  if(atBottom) logBox.scrollTop = logBox.scrollHeight;
  document.getElementById('logPath').textContent = sys.log_file || '';
}

async function load(){
  try{
    const q = selectedRun ? `?run=${encodeURIComponent(selectedRun)}` : '';
    const [mRes, sRes] = await Promise.all([fetch('/api/data'+q,{cache:'no-store'}), fetch('/api/status',{cache:'no-store'})]);
    renderMetrics(await mRes.json());
    renderStatus(await sRes.json());
  }catch(e){
    document.getElementById('dsSummary').textContent = 'Error polling dashboard: ' + e;
  }
}
document.getElementById('runSelect').addEventListener('change', e=>{ selectedRun=e.target.value; load(); });
document.getElementById('refreshBtn').addEventListener('click', load);
load();
setInterval(load, 3000);
</script>
</body>
</html>
"""


def _total_epochs_from_args(args_yaml):
    try:
        for line in Path(args_yaml).read_text(errors="replace").splitlines():
            m = re.match(r"\s*epochs\s*:\s*(\d+)\s*$", line)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return None


def find_runs():
    """Run dirs containing results.csv and/or args.yaml, newest first."""
    by_dir = {}
    for base in RUN_SEARCH_DIRS:
        if not base.exists():
            continue
        for marker in list(base.rglob("results.csv")) + list(base.rglob("args.yaml")):
            run_dir = marker.parent
            try:
                mtime = marker.stat().st_mtime
            except OSError:
                continue
            entry = by_dir.get(str(run_dir))
            if entry is None:
                try:
                    label = str(run_dir.relative_to(ROOT))
                except ValueError:
                    label = str(run_dir)
                entry = {
                    "path": str(run_dir / "results.csv"),
                    "label": label,
                    "mtime": mtime,
                    "run_dir": str(run_dir),
                    "total_epochs": None,
                }
                by_dir[str(run_dir)] = entry
            entry["mtime"] = max(entry["mtime"], mtime)
            if marker.name == "args.yaml":
                # Identifies the run before results.csv exists (epoch 1 still running).
                entry["path"] = str(marker)
                if entry["total_epochs"] is None:
                    entry["total_epochs"] = _total_epochs_from_args(marker)
    runs = sorted(by_dir.values(), key=lambda r: r["mtime"], reverse=True)
    return runs


def read_csv_rows(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {}
            for k, v in row.items():
                if k is None:
                    continue
                clean[k.strip()] = (v or "").strip()
            rows.append(clean)
    return rows


def tail_file(path: Path, max_bytes: int = 120_000) -> str:
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(-max_bytes, os.SEEK_END)
            data = f.read()
        return data.decode("utf-8", errors="replace")
    except Exception as e:
        return f"[log read error: {e}]"


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text):
    return _ANSI_RE.sub("", text or "").replace("\r", "\n")


def terminal_text(text, max_lines=800):
    """Render log text like a terminal: carriage returns overwrite, ANSI is stripped."""
    lines, current = [], []
    for token in re.split(r"(\r\n|\r|\n)", text or ""):
        if token == "\r":
            current = []
        elif token in ("\n", "\r\n"):
            line = _strip_ansi("".join(current)).rstrip()
            if line.strip():
                lines.append(line)
            current = []
        else:
            current.append(token)
    if current:
        line = _strip_ansi("".join(current)).rstrip()
        if line.strip():
            lines.append(line)
    return "\n".join(lines[-max_lines:])


def _duration_seconds(text):
    if not text:
        return None
    try:
        parts = [int(p) for p in str(text).split(":")]
    except ValueError:
        return None
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[-3] * 3600 + parts[-2] * 60 + parts[-1]


def _format_duration(seconds):
    if seconds is None:
        return None
    seconds = max(0, int(round(seconds)))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d {h}:{m:02d}:{s:02d}"
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# Ultralytics tqdm line, e.g.:
#   1/150  4.94G  2.447  3.547  1.342  1  1280: 2% ─── 231/9682 2.3s/it 9:03<5:55:26
_PROGRESS_RE = re.compile(
    r"(?P<epoch>\d+)\s*/\s*(?P<total_epochs>\d+)\b"
    r"(?:[^\n%]*?(?P<gpu_mem>[0-9.]+[GM])\s+(?P<box_loss>[0-9.]+)\s+(?P<cls_loss>[0-9.]+)\s+(?P<dfl_loss>[0-9.]+)\s+(?P<instances>\d+))?"
    r"[^\n%]*?(?P<pct>\d+)\s*%"
    r"[^\n]*?(?P<batch>\d+)\s*/\s*(?P<total_batches>\d+)\s+"
    r"(?P<speed>[0-9.]+(?:s/it|it/s))\s+(?P<elapsed>[\d:]+)<(?P<eta>[\d:]+)"
)

# Ultralytics validation tqdm line, e.g.:
#   Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 96% ━━━ 793/820 8.3it/s 1:19<3.3s
_VAL_PROGRESS_RE = re.compile(
    r"Class\s+Images\s+Instances[^\n]*?(?P<pct>\d+)\s*%"
    r"[^\n]*?(?P<batch>\d+)\s*/\s*(?P<total>\d+)\s+"
    r"(?P<speed>[0-9.]+(?:s/it|it/s))\s+(?P<elapsed>[\d:]+)(?:<(?P<eta>[\d:.]+s?))?"
)

# Final validation summary row, e.g.:
#   all        820       1234      0.912      0.845      0.921      0.712
_VAL_METRICS_RE = re.compile(
    r"^\s*all\s+(?P<images>\d+)\s+(?P<instances>\d+)\s+"
    r"(?P<precision>[0-9.]+)\s+(?P<recall>[0-9.]+)\s+"
    r"(?P<map50>[0-9.]+)\s+(?P<map5095>[0-9.]+)\s*$",
    re.MULTILINE,
)


# --- pipeline stage tracking: merge -> teacher -> eval -> distill -> student -> rect -> eval -> export ---
_DISTILL_START_RE = re.compile(r"Teacher pseudo-labelling (\d+) images")
_DISTILL_SUMMARY_RE = re.compile(
    r"Distillation Dataset:\s*(\d+) GT boxes \+ (\d+) clean teacher boxes added "
    r"\(rejected (\d+) duplicates, (\d+) invalid[^,]*, (\d+) low-confidence"
)
_PIPELINE_STAGES = [
    ("prep", "Dataset merge", r"All datasets already on disk|Unified classes"),
    ("teacher_train", "Teacher training", r"Training TEACHER|Resuming training from"),
    ("teacher_eval", "Teacher evaluation", r"===== TEACHER VALIDATION"),
    ("distill", "Pseudo-labelling", r"Teacher pseudo-labelling"),
    ("student_train", "Student training", r"Training STUDENT"),
    ("rect_ft", "Rect fine-tune", r"rectangular 16:9 refinement"),
    ("student_eval", "Student evaluation", r"===== STUDENT VALIDATION"),
    ("export", "Export ONNX/NCNN", r"===== STUDENT TEST \(visdrone only\)"),
]
_EXPORT_DONE_RE = re.compile(r"NCNN model exported to:")


def _current_run_segment(clean, include_stage_starts=False):
    """Log slice since the last cluster relaunch banner (ignores previous runs' markers).

    The launch scripts do not always print the '===== NIDAR CLUSTER' banner, so
    include_stage_starts also resets on per-stage startup markers - otherwise the
    dashboard keeps showing progress lines from runs that already ended.
    """
    marks = list(re.finditer(r"===== (?:NIDAR CLUSTER|TWO-4070|SOLO(?:-MIN|-OPT)?)\b", clean))
    if include_stage_starts:
        marks += list(re.finditer(r"Target Resolution Profile:|\[DDP\] initializing default process group", clean))
        marks.sort(key=lambda m: m.start())
    return clean[marks[-1].start():] if marks else clean


def _launch_segment(clean):
    """Log slice for the CURRENT launch only.

    Anchors on the launch banner when present, and otherwise on the merged-dataset
    build ('Generated N zoom-controlled ... patches'), which rank 0 prints near the
    start of every launch. Without this the pipeline card kept treating stages from
    previous runs as 'done' (e.g. an export from yesterday while a new run is at
    student training).
    """
    marks = [m.start() for m in re.finditer(r"===== (?:NIDAR CLUSTER|TWO-4070|SOLO(?:-MIN|-OPT)?)\b", clean)]
    marks += [m.start() for m in re.finditer(r"Generated \d+ zoom-controlled", clean)]
    return clean[max(marks):] if marks else clean


def _count_dir_files(path):
    try:
        return sum(1 for e in os.scandir(path) if e.is_file())
    except OSError:
        return 0


def _distill_progress(clean):
    seg = _current_run_segment(clean)
    starts = list(_DISTILL_START_RE.finditer(seg))
    if not starts:
        return None
    last = starts[-1]
    total = int(last.group(1))
    summaries = [m for m in _DISTILL_SUMMARY_RE.finditer(seg) if m.start() > last.start()]
    summary = None
    if summaries:
        g = summaries[-1].groups()
        summary = {"gt_boxes": int(g[0]), "teacher_boxes": int(g[1]),
                   "rejected_dup": int(g[2]), "rejected_shape": int(g[3]), "rejected_conf": int(g[4])}
    finished = summary is not None
    done = total if finished else _count_dir_files(ROOT / "datasets" / "distill" / "train" / "labels")
    pct = 100.0 if finished else (min(100.0, done / total * 100.0) if total else None)
    return {"active": not finished, "finished": finished, "done": done, "total": total,
            "percent": pct, "summary": summary, "start_pos": last.start()}


def _last_eval_metrics(clean, who):
    """Last non-zero P/R/mAP block printed by evaluate_all's print_metrics for TEACHER/STUDENT val.

    Both DDP ranks print the block; rank >0 first prints its local zeros before the
    gather, so keep the last block with a real mAP.
    """
    seg = _current_run_segment(clean)
    out = None
    pats = (("precision", r"Precision\s*:\s*([0-9.]+)"), ("recall", r"(?m)^Recall\s*:\s*([0-9.]+)"),
            ("map50", r"mAP@0\.5\s+:\s*([0-9.]+)"), ("map5095", r"mAP@0\.5:0\.95:\s*([0-9.]+)"))
    for m in re.finditer(rf"===== {who} VALIDATION \(merged\) =====", seg):
        chunk = seg[m.end():m.end() + 800]
        vals = {}
        for key, pat in pats:
            mm = re.search(pat, chunk)
            if mm:
                vals[key] = float(mm.group(1))
        if vals.get("map50"):
            out = vals
    return out


def pipeline_status(log_text=None):
    if log_text is None:
        log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
        log_text = tail_file(log_file, 4_000_000)
    seg = _launch_segment(_strip_ansi(log_text))
    starts = []
    for _key, _label, pat in _PIPELINE_STAGES:
        ms = list(re.finditer(pat, seg))
        starts.append(ms[-1].start() if ms else None)
    export_done = bool(_EXPORT_DONE_RE.search(seg))
    stages = []
    current = None
    for i, (key, label, _pat) in enumerate(_PIPELINE_STAGES):
        if starts[i] is None:
            # No marker for this stage, but a later stage already ran: it was skipped
            # or completed before the log window (e.g. --trust-teacher skips training).
            state = "done" if any(s is not None for s in starts[i + 1:]) else "pending"
        elif key == "export" and export_done:
            state = "done"
        elif any(s is not None and s > starts[i] for s in starts[i + 1:]):
            state = "done"
        else:
            state = "active"
            current = key
        stages.append({"key": key, "label": label, "state": state})
    distill = _distill_progress(seg)
    if distill is not None:
        distill.pop("start_pos", None)
    return {
        "stages": stages,
        "current": current,
        "distill": distill,
        "teacher_eval": _last_eval_metrics(seg, "TEACHER"),
        "student_eval": _last_eval_metrics(seg, "STUDENT"),
    }


def master_guard_status():
    """Master-node validation + overfit-guard status (guardian/master_eval.log + state)."""
    out = {"evaluated": [], "best": None, "verdict": "tracking", "alerts_tail": []}
    gdir = ROOT / "guardian"
    try:
        st = json.loads((gdir / "master_guard_state.json").read_text())
        out["best"] = st.get("best")
    except Exception:
        pass
    try:
        lines = (gdir / "master_eval.log").read_text(errors="replace").splitlines()[-600:]
    except OSError:
        lines = []
    for line in lines:
        m = re.search(r"EVAL epoch (\d+): P=([0-9.]+) R=([0-9.]+) mAP50=([0-9.]+) mAP50-95=([0-9.]+)", line)
        if m:
            out["evaluated"].append({"epoch": int(m.group(1)), "precision": float(m.group(2)),
                                     "recall": float(m.group(3)), "map50": float(m.group(4)),
                                     "map5095": float(m.group(5))})
        if "[MasterGuard]" in line and "verdict=" in line:
            out["verdict"] = line.split("verdict=", 1)[-1].strip().split()[0]
    out["evaluated"] = out["evaluated"][-15:]
    try:
        out["alerts_tail"] = (gdir / "master_guard_alerts.log").read_text(errors="replace").splitlines()[-5:]
    except OSError:
        pass
    return out


def activity_status(log_text=None):
    """Live 'what is happening now' parsed from the log tail: dataset merge,
    SAHI slicing, label scanning/caching, dataloader builds, eval, pseudo-
    labelling, training epochs, KD attach, export. Returns current phase +
    detail + optional percent, plus a recent-events feed (oldest→newest)."""
    if log_text is None:
        log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
        log_text = tail_file(log_file, 2_000_000)
    seg = _current_run_segment(_strip_ansi(log_text), include_stage_starts=True)
    events = []  # (pos, label, detail, percent)

    def add(m, label, detail, pct=None):
        events.append((m.start(), label, detail, pct))

    for m in re.finditer(r"All datasets already on disk|Downloading dataset|download_assets", seg):
        add(m, "Dataset download", "Roboflow datasets on disk / downloading")
    for m in re.finditer(r"(insan|sard|visdrone)\s+(train|valid|test)\s*:\s*(\d+) images", seg):
        add(m, "Dataset merge", f"{m.group(1)} {m.group(2)}: {m.group(3)} images")
    for m in re.finditer(r"Dropped (\d+) non-person label lines", seg):
        add(m, "Dataset merge", f"dropped {m.group(1)} non-person label lines")
    for m in re.finditer(r"SAHI patches \[(\w+)\]: (\d+) \(budget (\d+)\)", seg):
        add(m, "SAHI slicing", f"{m.group(1)} patches: {m.group(2)} / {m.group(3)}")
    for m in re.finditer(r"Generated (\d+) zoom-controlled.*patches", seg):
        add(m, "SAHI slicing", f"generated {m.group(1)} zoom patches")
    for m in re.finditer(r"Scanning (\S*?)(train|valid|test|val)/labels\.cache\.\.\. (\d+) images, (\d+) backgrounds, (\d+) corrupt:.*?(\d+)%.*?(\d+)/(\d+)", seg):
        add(m, "Label scanning", f"{m.group(2)} split: {m.group(7)}/{m.group(8)} images ({m.group(5)} corrupt)",
            pct=float(m.group(6)))
    for m in re.finditer(r"Caching images \(([0-9.]+)([GM]B) Disk\):\s*(\d+)%.*?(\d+)/(\d+)", seg):
        add(m, "Caching images", f"{m.group(4)}/{m.group(5)} ({m.group(1)}{m.group(2)} disk)", pct=float(m.group(3)))
    for m in re.finditer(r"New cache created: (\S+)", seg):
        add(m, "Label cache", f"created {Path(m.group(1)).name}")
    for m in re.finditer(r"Using (\d+) train, (\d+) val images", seg):
        add(m, "Dataloader ready", f"{m.group(1)} train / {m.group(2)} val images")
    for m in re.finditer(r"Resuming training from .*?at epoch (\d+)|Found valid trained teacher|Training TEACHER model", seg):
        add(m, "Teacher training", "teacher training / resume")
    for m in re.finditer(r"===== (TEACHER|STUDENT) ([A-Z ]+)\(merged\) =====", seg):
        add(m, f"{m.group(1).title()} evaluation", m.group(2).strip().lower())
    vm = list(_VAL_PROGRESS_RE.finditer(seg))
    if vm:
        g = vm[-1].groupdict()
        add(vm[-1], "Validation", f"batch {g['batch']}/{g['total']}", pct=float(g["pct"]))
    for m in re.finditer(r"Teacher pseudo-labelling (\d+) images", seg):
        d = _distill_progress(seg)
        if d:
            add(m, "Pseudo-labelling", f"{d['done']}/{d['total']} images labelled", pct=d["percent"])
    for m in re.finditer(r"Distillation Dataset: (\d+) GT boxes \+ (\d+) clean teacher boxes", seg):
        add(m, "Pseudo-labelling done", f"{m.group(1)} GT + {m.group(2)} teacher boxes", pct=100.0)
    for m in re.finditer(r"Engine attached with (\d+) feature-pair", seg):
        add(m, "Online KD", f"attached with {m.group(1)} feature pairs")
    tm = list(_PROGRESS_RE.finditer(seg))
    if tm:
        g = tm[-1].groupdict()
        add(tm[-1], "Training", f"epoch {g['epoch']}/{g['total_epochs']} batch {g['batch']}/{g['total_batches']}",
            pct=float(g["pct"]) if g.get("pct") else None)
    for m in re.finditer(r"\[sync\] epoch (\d+) rank (\d+) \([^)]*\): dataset=(\d+) images/epoch=(-?\d+) batches=(\d+)", seg):
        add(m, "Rank sync", f"epoch {m.group(1)} rank {m.group(2)}: {m.group(4)} images, {m.group(5)} batches", pct=100.0)
    for m in re.finditer(r"\[sync\] epoch (\d+): all (\d+) ranks agree \((-?\d+) images, (\d+) batches\)", seg):
        add(m, "Rank sync", f"epoch {m.group(1)}: all {m.group(2)} ranks agree ({m.group(3)} images, {m.group(4)} batches)", pct=100.0)
    for m in re.finditer(r"\[sync\] epoch (\d+): WARNING ranks DISAGREE", seg):
        add(m, "Rank sync", f"MISMATCH epoch {m.group(1)}: ranks disagree on images/epoch")
    for m in re.finditer(r"\[sync\] epoch (\d+): WARNING only (\d+)/(\d+) ranks reported", seg):
        add(m, "Rank sync", f"epoch {m.group(1)}: only {m.group(2)}/{m.group(3)} ranks reported")
    for m in re.finditer(r"\[sync\] epoch (\d+): all \d+ ranks have the same (\w[\w ]*) \((\d+)\)", seg):
        add(m, "Rank sync", f"epoch {m.group(1)}: same {m.group(2)} ({m.group(3)})", pct=100.0)
    for m in re.finditer(r"\[sync\] epoch (\d+): WARNING - (\w[\w ]*) DIFFER across ranks: (\[[^\]]*\])", seg):
        add(m, "Rank sync", f"MISMATCH epoch {m.group(1)} {m.group(2)}: {m.group(3)}")
    for m in re.finditer(r"\[sync\] waiting for every rank", seg):
        add(m, "Rank sync", "waiting at barrier (epoch end)")
    for m in re.finditer(r"\[sync\] validation finished on all ranks", seg):
        add(m, "Rank sync", "validation finished on all ranks", pct=100.0)
    for m in re.finditer(r"rectangular 16:9 refinement", seg):
        add(m, "Rect fine-tune", "20-epoch rectangular refinement")
    for m in re.finditer(r"NCNN model exported to: (\S+)", seg):
        add(m, "Export", f"NCNN → {Path(m.group(1)).name}", pct=100.0)
    for m in re.finditer(r"ONNX.*export|Exporting model", seg):
        add(m, "Export", "exporting ONNX/NCNN")

    if not events:
        return {"current": None, "recent": []}
    events.sort(key=lambda e: e[0])
    # recent feed: last event per label kept latest, chronological, cap 10
    recent_map = {}
    for pos, label, detail, pct in events:
        recent_map[label] = (pos, label, detail, pct)
    recent = sorted(recent_map.values())[-10:]
    cur = events[-1]
    return {
        "current": {"label": cur[1], "detail": cur[2], "percent": cur[3]},
        "recent": [{"label": r[1], "detail": r[2], "percent": r[3]} for r in recent],
    }


def parse_training_progress(log_text, total_epochs_hint=None, completed_epochs=0):
    """Live overall + per-epoch progress parsed from the Ultralytics log tail."""
    clean = _current_run_segment(_strip_ansi(log_text), include_stage_starts=True)
    train_matches = list(_PROGRESS_RE.finditer(clean))
    val_matches = list(_VAL_PROGRESS_RE.finditer(clean))
    last_train = train_matches[-1] if train_matches else None
    last_val = val_matches[-1] if val_matches else None
    # Pseudo-labelling (distill build) runs before the student train() exists, so no
    # epoch lines appear during it; surface it as its own phase with live file counts.
    _seg = _current_run_segment(clean, include_stage_starts=True)
    _distill = _distill_progress(_seg)
    if _distill and _distill["active"]:
        _offset = len(clean) - len(_seg)
        _last_any = max([m.start() for m in (last_train, last_val) if m is not None], default=-1)
        if _offset + _distill["start_pos"] > _last_any:
            _pct = _distill["percent"]
            return {
                "active": True, "phase": "labelling",
                "label": "Pseudo-labelling dataset",
                "percent": _pct, "epoch_percent": _pct,
                "epoch": None, "total_epochs": total_epochs_hint,
                "batch": _distill["done"], "total_batches": _distill["total"],
                "batch_percent": int(_pct) if _pct is not None else None,
                "speed": None, "sec_per_it": None, "elapsed": None, "eta": None,
                "elapsed_overall": None, "eta_overall": None,
                "gpu_mem": None, "box_loss": None, "cls_loss": None, "dfl_loss": None, "instances": None,
                "detail": f"Teacher labelling {_distill['done']} / {_distill['total']} images (rank 0 builds, rank 1 waits)",
                "distill": {k: v for k, v in _distill.items() if k != "start_pos"},
            }
    if last_val is not None and (last_train is None or last_val.start() > last_train.start()):
        g = last_val.groupdict()
        total_epochs = total_epochs_hint
        epoch = int(last_train.group("epoch")) if last_train else (completed_epochs + 1)
        if total_epochs is None and last_train:
            total_epochs = int(last_train.group("total_epochs")) or None
        val_total = int(g["total"])
        val_batch = int(g["batch"])
        val_fraction = (val_batch / val_total) if val_total else (int(g["pct"]) / 100.0)
        val_metrics = None
        metric_matches = [mm for mm in _VAL_METRICS_RE.finditer(clean) if mm.start() > last_val.start()]
        if metric_matches:
            mg = metric_matches[-1].groupdict()
            val_metrics = {
                "images": int(mg["images"]), "instances": int(mg["instances"]),
                "precision": float(mg["precision"]), "recall": float(mg["recall"]),
                "map50": float(mg["map50"]), "map5095": float(mg["map5095"]),
            }
        return {
            "active": True, "phase": "validating",
            "label": f"Validating epoch {epoch} / {total_epochs}" if total_epochs else f"Validating epoch {epoch}",
            "percent": (epoch / total_epochs * 100.0) if total_epochs else None,
            "epoch_percent": 100.0, "val_percent": val_fraction * 100.0,
            "epoch": epoch, "total_epochs": total_epochs,
            "batch": None, "total_batches": None, "batch_percent": None,
            "speed": None, "sec_per_it": None, "elapsed": None, "eta": None,
            "elapsed_overall": None, "eta_overall": None,
            "val_batch": val_batch, "val_total": val_total,
            "val_speed": g.get("speed"), "val_elapsed": g.get("elapsed"), "val_eta": g.get("eta"),
            "val_metrics": val_metrics,
            "gpu_mem": None, "box_loss": None, "cls_loss": None, "dfl_loss": None, "instances": None,
            "detail": "Running validation",
        }
    if last_train is not None:
        m = last_train
        g = m.groupdict()
        epoch = int(g["epoch"])
        total_epochs = int(g["total_epochs"]) or total_epochs_hint
        batch = int(g["batch"])
        total_batches = int(g["total_batches"])
        epoch_fraction = (batch / total_batches) if total_batches else (int(g["pct"]) / 100.0)
        percent = ((epoch - 1 + epoch_fraction) / total_epochs * 100.0) if total_epochs else None
        sec_per_it = None
        speed = g.get("speed")
        if speed:
            sm = re.match(r"([0-9.]+)(s/it|it/s)", speed)
            if sm:
                val = float(sm.group(1))
                sec_per_it = val if sm.group(2) == "s/it" else (1.0 / val if val > 0 else None)
        epoch_eta_sec = _duration_seconds(g.get("eta"))
        remaining_iters = None
        if total_epochs and total_batches:
            remaining_iters = (total_epochs - epoch) * total_batches + max(0, total_batches - batch)
        eta_overall_sec = None
        if remaining_iters is not None and sec_per_it is not None:
            eta_overall_sec = remaining_iters * sec_per_it
        elif epoch_eta_sec is not None and total_epochs:
            eta_overall_sec = epoch_eta_sec * (total_epochs - epoch + (1 - epoch_fraction))
        elapsed_overall_sec = None
        if total_batches and sec_per_it is not None:
            elapsed_overall_sec = ((epoch - 1) * total_batches + batch) * sec_per_it
        return {
            "active": True, "phase": "training",
            "label": f"Epoch {epoch} / {total_epochs}" if total_epochs else f"Epoch {epoch}",
            "percent": percent, "epoch_percent": epoch_fraction * 100.0,
            "epoch": epoch, "total_epochs": total_epochs,
            "batch": batch, "total_batches": total_batches, "batch_percent": int(g["pct"]),
            "speed": speed, "sec_per_it": sec_per_it,
            "elapsed": g.get("elapsed"), "eta": g.get("eta"),
            "elapsed_overall": _format_duration(elapsed_overall_sec) or g.get("elapsed"),
            "eta_overall": _format_duration(eta_overall_sec) or g.get("eta"),
            "gpu_mem": g.get("gpu_mem"), "box_loss": g.get("box_loss"),
            "cls_loss": g.get("cls_loss"), "dfl_loss": g.get("dfl_loss"),
            "instances": g.get("instances"), "detail": "Training in progress",
        }
    starting = list(re.finditer(r"Starting training for\s+(\d+)\s+epochs", clean))
    total_epochs = total_epochs_hint or (int(starting[-1].group(1)) if starting else None)
    base = {"batch": None, "total_batches": None, "batch_percent": None, "speed": None,
            "sec_per_it": None, "elapsed": None, "eta": None,
            "elapsed_overall": None, "eta_overall": None}
    if total_epochs and completed_epochs:
        percent = min(100.0, completed_epochs / total_epochs * 100.0)
        if percent >= 100.0:
            return {"active": False, "phase": "complete",
                    "label": f"Training complete — {completed_epochs} / {total_epochs} epochs",
                    "percent": 100.0, "epoch_percent": 100.0,
                    "epoch": completed_epochs, "total_epochs": total_epochs,
                    **base, "detail": "All epochs finished"}
        return {"active": False, "phase": "between_epochs",
                "label": f"Epoch {completed_epochs} / {total_epochs} complete",
                "percent": percent, "epoch_percent": 100.0,
                "epoch": completed_epochs, "total_epochs": total_epochs,
                **base, "detail": "Waiting for next epoch / validation"}
    if total_epochs:
        return {"active": False, "phase": "starting",
                "label": f"Starting training — {total_epochs} epochs planned",
                "percent": 0.0, "epoch_percent": 0.0, "epoch": 0,
                "total_epochs": total_epochs, **base,
                "detail": "Building dataloader / first epoch starting"}
    phase, label, detail = "idle", "Waiting for training to start", "No epoch/batch progress found in the log yet"
    for key, ph, lab, det in [
        ("Training TEACHER", "starting", "Training teacher model", "First epoch starting"),
        ("Training STUDENT", "starting", "Training student model", "First epoch starting"),
        ("Downloading", "downloading", "Downloading dataset", "Dataset download in progress"),
        ("Extracting", "preparing", "Preparing dataset", "Extracting / merging dataset"),
        ("SAHI patches", "preparing", "Preparing dataset", "Generating SAHI patches"),
    ]:
        if key in clean:
            phase, label, detail = ph, lab, det
            break
    return {"active": False, "phase": phase, "label": label, "detail": detail,
            "percent": None, "epoch_percent": None, "epoch": None, "total_epochs": None, **base}


def log_status():
    """Freshness of the training log, so the GUI can flag stale data."""
    log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
    try:
        st = log_file.stat()
    except OSError:
        return {"path": str(log_file), "exists": False, "size": 0, "mtime": None, "age": None, "stale": True}
    age = max(0, int(time.time() - st.st_mtime))
    return {
        "path": str(log_file), "exists": True, "size": st.st_size,
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        "age": age, "stale": age > 120,
    }


def get_training_progress(selected=None, rows=None):
    log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
    try:
        log_mtime = log_file.stat().st_mtime
    except OSError:
        log_mtime = 0
    runs = find_runs()
    is_latest = (not runs) or (selected is not None and selected.get("path") == runs[0]["path"])
    # A run whose markers are much older than the log is not the live run: training
    # writes no results.csv for the current run, so the newest CSV is often an old
    # completed run. Trusting it would show its completed-epoch count as current.
    selected_is_stale = (
        selected is not None and log_mtime and selected.get("mtime") and selected["mtime"] < log_mtime - 600
    )
    use_rows = selected is not None and is_latest and not selected_is_stale
    if selected is not None and not use_rows:
        return parse_training_progress(tail_file(log_file, 300_000), total_epochs_hint=None, completed_epochs=0)
    hint = selected.get("total_epochs") if selected is not None else None
    if hint is None and runs:
        hint = runs[0].get("total_epochs")
    completed = len(rows or []) if use_rows else 0
    return parse_training_progress(tail_file(log_file, 300_000), total_epochs_hint=hint,
                                   completed_epochs=completed)


def dir_stats(path: Path):
    total_bytes = 0
    total_files = 0
    latest = 0
    if not path.exists():
        return 0, 0, None
    for root, dirs, files in os.walk(path):
        for name in files:
            p = Path(root) / name
            try:
                st = p.stat()
                total_files += 1
                total_bytes += st.st_size
                if st.st_mtime > latest:
                    latest = st.st_mtime
            except OSError:
                pass
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(latest)) if latest else None
    return total_files, total_bytes, mtime


def dataset_status():
    entries = []
    total_files = 0
    total_bytes = 0
    if DATASETS_DIR.exists():
        # show top-level and one level deeper for useful granularity
        paths = []
        for p in sorted(DATASETS_DIR.iterdir()):
            paths.append(p)
            if p.is_dir():
                try:
                    children = sorted(p.iterdir())
                except OSError:
                    children = []
                for c in children[:20]:
                    paths.append(c)
        seen = set()
        for p in paths:
            rp = str(p.relative_to(ROOT))
            if rp in seen:
                continue
            seen.add(rp)
            files, size, mtime = dir_stats(p) if p.is_dir() else (1, p.stat().st_size if p.exists() else 0, None)
            if p.is_file():
                try:
                    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
                except OSError:
                    mtime = None
            entries.append({"path": rp, "files": files, "bytes": size, "mtime": mtime})
        total_files, total_bytes, _ = dir_stats(DATASETS_DIR)
    return {"root": str(DATASETS_DIR), "entries": entries, "total_files": total_files, "total_bytes": total_bytes}


def _parse_nvidia_smi_csv(text):
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            idx, name, util, mem_used, mem_total, temp = parts[:6]
            power = parts[6].strip() if len(parts) > 6 else ""
            gpus.append({
                "index": idx,
                "name": name,
                "util": f"{util}%",
                "memory": f"{mem_used}/{mem_total} MiB",
                "temp": f"{temp}C",
                "power": f"{power}W" if power else "",
            })
        elif line.strip():
            gpus.append({"index": "?", "name": line.strip(), "util": "-", "memory": "-", "temp": "-", "power": ""})
    return gpus


def query_gpus_local():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=2
        )
        return {"ok": True, "gpus": _parse_nvidia_smi_csv(out), "error": ""}
    except Exception as e:
        return {"ok": False, "gpus": [], "error": str(e)}


def query_gpus_remote(ip, user=None):
    # 1) Try HTTP GPU agent first (no SSH needed, avoids lockouts). Default port 8767.
    agent_port = os.environ.get("CLUSTER_GPU_AGENT_PORT", "8767")
    try:
        import urllib.request
        url = f"http://{ip}:{agent_port}/api/gpu"
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        gpus = data.get("gpus") if isinstance(data, dict) else data
        if isinstance(gpus, list):
            return {"ok": True, "gpus": gpus, "error": "", "source": "http-agent",
                    "host": (data.get("host") or {}) if isinstance(data, dict) else {}}
    except Exception:
        pass

    # 2) Fallback to SSH key authentication (no password/sshpass path). The
    # per-host user comes from the CLUSTER_NODES entry, else CLUSTER_SSH_USER
    # or the dashboard process user.
    if not user:
        user = os.environ.get("CLUSTER_SSH_USER") or getpass.getuser()
    target = f"{user}@{ip}" if user else ip
    remote_cmd = "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits"
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "PasswordAuthentication=no", "-o", "PubkeyAuthentication=yes",
        target, remote_cmd,
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=8)
        return {"ok": True, "gpus": _parse_nvidia_smi_csv(out), "error": "", "source": "ssh"}
    except Exception as e:
        msg = str(e)
        if hasattr(e, 'output') and e.output:
            msg = e.output.strip().splitlines()[-1] if e.output.strip() else msg
        return {"ok": False, "gpus": [], "error": msg}


def _parse_cluster_node(part, default_user=""):
    """Parse one CLUSTER_NODES entry.

    Accepted forms: ``ip``, ``ip:role``, ``ip:role:user``, ``user@ip[:role]``.
    The role defaults to ``"node"`` and the user falls back to ``default_user``.
    """
    part = part.strip()
    user = default_user
    if "@" in part:
        user_part, part = part.split("@", 1)
        user = user_part.strip() or user
    fields = [f.strip() for f in part.split(":")]
    ip = fields[0] if fields else ""
    role = fields[1] if len(fields) > 1 and fields[1] else "node"
    if len(fields) > 2 and fields[2]:
        user = fields[2]
    return ip, role, user


def cluster_status():
    # CLUSTER_NODES format: "ip[:role][:user]" (or "user@ip[:role]") comma-separated.
    # First is treated as master by default.
    raw = os.environ.get(
        "CLUSTER_NODES",
        "10.42.0.1:master:jathnielj,10.42.0.2:worker1:jathnielj,10.42.1.50:worker2:arco",
    )
    default_user = os.environ.get("CLUSTER_SSH_USER") or getpass.getuser()
    nodes = []
    local_ips = {"127.0.0.1", "localhost"}
    try:
        host_ip = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL, timeout=1).split()
        local_ips.update(host_ip)
    except Exception:
        pass
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        ip, role, user = _parse_cluster_node(part, default_user)
        is_local = ip in local_ips
        if is_local:
            res = query_gpus_local()
        else:
            res = query_gpus_remote(ip, user=user)
        nodes.append({
            "ip": ip,
            "role": role,
            "user": user,
            "local": is_local,
            "ok": res["ok"],
            "error": res["error"],
            "gpus": res["gpus"],
            "host": res.get("host") or {},
        })
    return nodes


def gpu_status():
    # Backward-compat summary for top cards (local GPU)
    local = query_gpus_local()
    if not local.get("ok") or not local.get("gpus"):
        return {}
    g = local["gpus"][0]
    return {"util": g.get("util","-"), "mem": f"{g.get('memory','-')} | {g.get('temp','-')} | {g.get('power','-')} | {g.get('name','-')}"}



class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/data":
            runs = find_runs()
            qs = parse_qs(parsed.query)
            selected_path = qs.get("run", [None])[0]
            selected = None
            if selected_path:
                for r in runs:
                    if r["path"] == selected_path:
                        selected = r
                        break
            if selected is None and runs:
                selected = runs[0]
            payload = {"runs": [{"path": r["path"], "label": r["label"], "mtime": r["mtime"], "run_dir": r.get("run_dir"), "total_epochs": r.get("total_epochs")} for r in runs], "selected": None, "progress": None}
            rows = []
            if selected:
                csv_path = Path(selected.get("run_dir") or "") / "results.csv" if selected.get("run_dir") else Path(selected["path"])
                try:
                    rows = read_csv_rows(csv_path) if csv_path.exists() else []
                except Exception:
                    rows = []
                payload["selected"] = {"path": selected["path"], "label": selected["label"], "csv": str(csv_path), "run_dir": selected.get("run_dir"), "total_epochs": selected.get("total_epochs"), "rows": rows}
            payload["progress"] = get_training_progress(selected, rows)
            payload["log"] = log_status()
            payload["activity"] = activity_status()
            payload["master_guard"] = master_guard_status()
            payload["pipeline"] = pipeline_status()
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/status":
            log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
            runs = find_runs()
            payload = {
                "gpu": gpu_status(),
                "cluster": cluster_status(),
                "datasets": dataset_status(),
                "progress": get_training_progress(),
                "pipeline": pipeline_status(),
                "log_tail": terminal_text(tail_file(log_file, 4_000_000), max_lines=800),
                "system": {
                    "master": os.environ.get("MASTER_ADDR", "10.42.0.1"),
                    "role": f"rank={os.environ.get('RANK','0')} world_size={os.environ.get('WORLD_SIZE','3')}",
                    "log_file": str(log_file),
                    "log_size": log_file.stat().st_size if log_file.exists() else 0,
                    "log_age": log_status().get("age"),
                    "log_stale": log_status().get("stale"),
                    "log_mtime": log_status().get("mtime"),
                    "latest_run": runs[0]["label"] if runs else None,
                    "python": os.environ.get("PYTHON_EXECUTABLE", ""),
                },
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/log":
            log_file = Path(os.environ.get("TRAINING_LOG_FILE", str(DEFAULT_LOG)))
            if not log_file.exists():
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{log_file.name}"')
            self.send_header("Content-Length", str(log_file.stat().st_size))
            self.end_headers()
            with open(log_file, "rb") as f:
                try:
                    while True:
                        chunk = f.read(64 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *args):
        return


def serve(host, port):
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[Dashboard] Serving training dashboard at http://{host}:{port}")
    print(f"[Dashboard] Watching runs under: {RUNS_DIR}")
    print(f"[Dashboard] Watching datasets under: {DATASETS_DIR}")
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
