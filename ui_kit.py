"""Design system for the trading-terminal look: colour tokens, one stylesheet, chart theme and small helpers.

Every page uses these so the app stays visually consistent. Colours mean the same everywhere:
green = bullish / profit, red = bearish / loss, grey = sideways / no trade, amber = pending / delayed, blue = accent.
"""
import html
import json
import re
from pathlib import Path

import streamlit as st

UP, DOWN, FLAT, WARN, ACCENT = "#22c55e", "#ef4444", "#8a93a6", "#f5b942", "#3b82f6"
BG, PANEL, PANEL2, LINE, LINE2, TEXT, MUTED = "#0b0e14", "#10141c", "#151a24", "#1e2533", "#2a3345", "#e8ebf1", "#8a93a6"
GREEN_BG = "rgba(34,197,94,.14)"
FONT = 'Inter, "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", Arial, sans-serif'

CSS = """
<style>
:root{--bg:#0b0e14;--panel:#10141c;--panel2:#151a24;--line:#1e2533;--line2:#2a3345;--txt:#e8ebf1;--txt2:#c9cfdb;--mut:#8a93a6;--dim:#5d667a;
--up:#22c55e;--dn:#ef4444;--flat:#8a93a6;--warn:#f5b942;--acc:#3b82f6;--acc2:#6ea8fe;--r:10px;
--up-bg:#0e1a15;--dn-bg:#1b1215;--logo-bg:#0f1a2e;--logo-line:#1d2b47;--hover:rgba(255,255,255,.04);--grid:#141a26;
--font:Inter,"Segoe UI",-apple-system,BlinkMacSystemFont,Roboto,"Helvetica Neue",Arial,sans-serif}
/* Light theme: switched on by assets/theme_sync.js, which follows the Streamlit theme chosen in the app menu */
html[data-theme="light"]{--bg:#f5f7fa;--panel:#ffffff;--panel2:#f0f3f8;--line:#e3e8ef;--line2:#cdd5e0;--txt:#111827;--txt2:#374151;--mut:#5b6577;--dim:#8a93a6;
--up:#16a34a;--dn:#dc2626;--flat:#6b7280;--warn:#b45309;--acc:#2563eb;--acc2:#1d4ed8;
--up-bg:#ecfdf3;--dn-bg:#fef2f2;--logo-bg:#e8efff;--logo-line:#c7d6fb;--hover:rgba(15,23,42,.05);--grid:#eaeef4}
.stApp,.stApp p,.stApp label,.stApp input,.stApp button,.stApp textarea{font-family:var(--font)}
/* Colour styles (sidebar "Colour style"): theme_sync.js sets <html data-skin>. Light / dark still comes from the Streamlit theme. */
/* Colour styles (sidebar "Colour style"): theme_sync.js sets <html data-skin>. A style applies only in its own light/dark mode. */
html[data-skin="midnight"][data-theme="dark"]{--dim:#8a8a8a;--flat:#8a8a8a;--bg:#000000;--panel:#0a0a0a;--panel2:#141414;--line:#262626;--line2:#3a3a3a;--grid:#141414;--txt:#f5f5f5;--txt2:#d4d4d4;--mut:#9a9a9a;--acc:None;--acc2:None;--logo-bg:#141414;--up-bg:#04140a;--dn-bg:#170707}
html[data-skin="dracula"][data-theme="dark"]{--dim:#9aa3c7;--flat:#9aa3c7;--bg:#282a36;--panel:#21222c;--panel2:#343746;--line:#44475a;--line2:#6272a4;--grid:#343746;--txt:#f8f8f2;--txt2:#e0e0e6;--mut:#b4b9d6;--acc:#bd93f9;--acc2:#d6b8ff;--logo-bg:#343746;--up-bg:#0f3a2a;--dn-bg:#4a1f2f}
html[data-skin="nord"][data-theme="dark"]{--dim:#a9b6cb;--flat:#a9b6cb;--bg:#2e3440;--panel:#3b4252;--panel2:#434c5e;--line:#4c566a;--line2:#616e88;--grid:#434c5e;--txt:#eceff4;--txt2:#d8dee9;--mut:#a9b4c8;--acc:#88c0d0;--acc2:#8fbcbb;--logo-bg:#434c5e;--up-bg:#1f3d36;--dn-bg:#442a33}
html[data-skin="tokyo"][data-theme="dark"]{--dim:#8088b4;--flat:#8088b4;--bg:#1a1b26;--panel:#16161e;--panel2:#24283b;--line:#2f334d;--line2:#414868;--grid:#24283b;--txt:#c0caf5;--txt2:#a9b1d6;--mut:#8c93be;--acc:#7aa2f7;--acc2:#9ece6a;--logo-bg:#24283b;--up-bg:#16301f;--dn-bg:#3d1d2b}
html[data-skin="catppuccin"][data-theme="dark"]{--dim:#9399b2;--flat:#9399b2;--bg:#1e1e2e;--panel:#181825;--panel2:#313244;--line:#45475a;--line2:#585b70;--grid:#313244;--txt:#cdd6f4;--txt2:#bac2de;--mut:#a6adc8;--acc:#cba6f7;--acc2:#f5c2e7;--logo-bg:#313244;--up-bg:#1c3a2b;--dn-bg:#45212f}
html[data-skin="github"][data-theme="dark"]{--dim:#8b949e;--flat:#8b949e;--bg:#0d1117;--panel:#161b22;--panel2:#1c2128;--line:#30363d;--line2:#484f58;--grid:#1c2128;--txt:#e6edf3;--txt2:#c9d1d9;--mut:#9198a1;--acc:#58a6ff;--acc2:#79c0ff;--logo-bg:#1c2128;--up-bg:#0f2d1c;--dn-bg:#3d1519}
html[data-skin="solardark"][data-theme="dark"]{--dim:#93a1a1;--flat:#93a1a1;--bg:#002b36;--panel:#073642;--panel2:#0b4150;--line:#1d5a68;--line2:#2f7683;--grid:#0b4150;--txt:#eee8d5;--txt2:#d3cdb9;--mut:#93a1a1;--acc:#35b8ae;--acc2:#b58900;--logo-bg:#0b4150;--up-bg:#0a3d2e;--dn-bg:#47202a}
html[data-skin="ocean"][data-theme="dark"]{--dim:#7fa3cf;--flat:#7fa3cf;--bg:#071c36;--panel:#0b2a4d;--panel2:#103559;--line:#1d4a7a;--line2:#2c63a0;--grid:#103559;--txt:#eaf4ff;--txt2:#c7def5;--mut:#8fb4dc;--acc:#38bdf8;--acc2:#7dd3fc;--logo-bg:#103559;--up-bg:#07332e;--dn-bg:#33142a}
html[data-skin="forest"][data-theme="dark"]{--dim:#82b596;--flat:#82b596;--bg:#0a2014;--panel:#0f3220;--panel2:#154029;--line:#21533a;--line2:#32764f;--grid:#154029;--txt:#eafbf0;--txt2:#c6ead2;--mut:#93c4a6;--acc:#34d399;--acc2:#6ee7b7;--logo-bg:#154029;--up-bg:#0b3a22;--dn-bg:#3a1a1a}
html[data-skin="aurora"][data-theme="dark"]{--dim:#9b92d6;--flat:#9b92d6;--bg:#140a33;--bgimg:linear-gradient(135deg,#1b0f4d 0%,#0e2a5c 50%,#0b4a4f 100%);--panel:#1a1250;--panel2:#231a66;--line:#3a2f85;--line2:#5144a8;--grid:#231a66;--txt:#f1edff;--txt2:#d6cffa;--mut:#a9a0e0;--acc:#a78bfa;--acc2:#c4b5fd;--logo-bg:#231a66;--up-bg:#0b3a3a;--dn-bg:#3a1445}
html[data-skin="sunset"][data-theme="dark"]{--dim:#d29c8c;--flat:#d29c8c;--bg:#2a0a1f;--bgimg:linear-gradient(135deg,#3b0f33 0%,#5a1a2e 50%,#6b2f1a 100%);--panel:#3a1230;--panel2:#4a1a3a;--line:#6a2a4e;--line2:#8a3f66;--grid:#4a1a3a;--txt:#fff1ea;--txt2:#f6d5c8;--mut:#e0a99a;--acc:#fb923c;--acc2:#fdba74;--logo-bg:#4a1a3a;--up-bg:#12361f;--dn-bg:#4a1426}
html[data-skin="githublight"][data-theme="light"]{--dim:#59636e;--flat:#6e7781;--bg:#ffffff;--panel:#f6f8fa;--panel2:#eaeef2;--line:#d0d7de;--line2:#afb8c1;--grid:#eaeef2;--txt:#1f2328;--txt2:#32383f;--mut:#59636e;--acc:#0969da;--acc2:#0550ae;--logo-bg:#eaeef2;--up-bg:#e6f6ea;--dn-bg:#ffebe9;--logo-line:#afb8c1}
html[data-skin="solarlight"][data-theme="light"]{--dim:#586e75;--bg:#fdf6e3;--panel:#eee8d5;--panel2:#e6dfc8;--line:#d9d2bb;--line2:#c3bca4;--grid:#e6dfc8;--txt:#073642;--txt2:#2c4a52;--mut:#4a6068;--acc:#1a6fae;--acc2:#2aa198;--logo-bg:#e6dfc8;--up-bg:#e3f1d4;--dn-bg:#fde2d6;--logo-line:#c3bca4}
html[data-skin="latte"][data-theme="light"]{--dim:#5f6278;--flat:#7c7f93;--bg:#eff1f5;--panel:#e6e9ef;--panel2:#dce0e8;--line:#ccd0da;--line2:#bcc0cc;--grid:#dce0e8;--txt:#4c4f69;--txt2:#5c5f77;--mut:#565971;--acc:#8839ef;--acc2:#7287fd;--logo-bg:#dce0e8;--up-bg:#dff3e4;--dn-bg:#fbe3e8;--logo-line:#bcc0cc}
html[data-skin="paper"][data-theme="light"]{--dim:#7a7059;--flat:#948a74;--bg:#f6f1e7;--panel:#fffaf0;--panel2:#f0e9da;--line:#e4dac4;--line2:#d3c6a8;--grid:#f0e9da;--txt:#2b2113;--txt2:#4a3d28;--mut:#6b6250;--acc:#b45309;--acc2:#92400e;--logo-bg:#f0e9da;--up-bg:#e6f4df;--dn-bg:#fbe5df;--logo-line:#d3c6a8}
html[data-skin="sky"][data-theme="light"]{--dim:#56658d;--flat:#6b7ba3;--bg:#e8f1ff;--bgimg:linear-gradient(135deg,#e0ecff 0%,#f3e8ff 55%,#ffe9f0 100%);--panel:#ffffff;--panel2:#eef3ff;--line:#d5e0f5;--line2:#b8c9ec;--grid:#eef3ff;--txt:#14213d;--txt2:#2f3e63;--mut:#5b6a8f;--acc:#6d5bd0;--acc2:#5646b8;--logo-bg:#eef3ff;--up-bg:#e0f5ea;--dn-bg:#fde4ea;--logo-line:#b8c9ec}
html[data-skin="midnight"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="dracula"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="nord"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="tokyo"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="catppuccin"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="github"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="solardark"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="ocean"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="forest"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="aurora"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="sunset"][data-theme="dark"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="githublight"][data-theme="light"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="solarlight"][data-theme="light"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="latte"][data-theme="light"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="paper"][data-theme="light"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]),
html[data-skin="sky"][data-theme="light"] :is(.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"],[data-testid="stBottom"]){background:var(--bg)!important}
html[data-skin="midnight"][data-theme="dark"] .stApp,
html[data-skin="dracula"][data-theme="dark"] .stApp,
html[data-skin="nord"][data-theme="dark"] .stApp,
html[data-skin="tokyo"][data-theme="dark"] .stApp,
html[data-skin="catppuccin"][data-theme="dark"] .stApp,
html[data-skin="github"][data-theme="dark"] .stApp,
html[data-skin="solardark"][data-theme="dark"] .stApp,
html[data-skin="ocean"][data-theme="dark"] .stApp,
html[data-skin="forest"][data-theme="dark"] .stApp,
html[data-skin="aurora"][data-theme="dark"] .stApp,
html[data-skin="sunset"][data-theme="dark"] .stApp,
html[data-skin="githublight"][data-theme="light"] .stApp,
html[data-skin="solarlight"][data-theme="light"] .stApp,
html[data-skin="latte"][data-theme="light"] .stApp,
html[data-skin="paper"][data-theme="light"] .stApp,
html[data-skin="sky"][data-theme="light"] .stApp{background-color:var(--bg)!important;background-image:var(--bgimg,none)!important;background-attachment:fixed!important}
html[data-skin="midnight"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="dracula"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="nord"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="tokyo"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="catppuccin"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="github"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="solardark"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="ocean"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="forest"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="aurora"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="sunset"][data-theme="dark"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="githublight"][data-theme="light"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="solarlight"][data-theme="light"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="latte"][data-theme="light"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="paper"][data-theme="light"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]),
html[data-skin="sky"][data-theme="light"] :is([data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stHeader"]){background:transparent!important}
html[data-skin="midnight"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="dracula"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="nord"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="tokyo"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="catppuccin"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="github"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="solardark"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="ocean"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="forest"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="aurora"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="sunset"][data-theme="dark"] [data-testid="stSidebar"],
html[data-skin="githublight"][data-theme="light"] [data-testid="stSidebar"],
html[data-skin="solarlight"][data-theme="light"] [data-testid="stSidebar"],
html[data-skin="latte"][data-theme="light"] [data-testid="stSidebar"],
html[data-skin="paper"][data-theme="light"] [data-testid="stSidebar"],
html[data-skin="sky"][data-theme="light"] [data-testid="stSidebar"]{background:var(--panel)!important}
html[data-skin="midnight"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="dracula"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="nord"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="tokyo"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="catppuccin"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="github"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="solardark"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="ocean"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="forest"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="aurora"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="sunset"][data-theme="dark"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="githublight"][data-theme="light"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="solarlight"][data-theme="light"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="latte"][data-theme="light"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="paper"][data-theme="light"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p),
html[data-skin="sky"][data-theme="light"] :is(.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stMetricValue"],.stApp [data-testid="stWidgetLabel"] p){color:var(--txt)}
html[data-skin="midnight"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="dracula"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="nord"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="tokyo"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="catppuccin"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="github"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="solardark"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="ocean"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="forest"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="aurora"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="sunset"][data-theme="dark"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="githublight"][data-theme="light"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="solarlight"][data-theme="light"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="latte"][data-theme="light"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="paper"][data-theme="light"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p),
html[data-skin="sky"][data-theme="light"] :is(.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stMetricLabel"] p){color:var(--mut)}
/* Streamlit draws icons with a ligature font; never let the text font override it */
[data-testid="stIconMaterial"],.material-icons,.material-symbols-rounded,[class*="material-symbols"]{font-family:"Material Symbols Rounded","Material Symbols Outlined"!important;font-feature-settings:"liga"!important}
.st-key-theme_sync{display:none}
[data-testid="stAppDeployButton"]{display:none}
/* ---- layout ---- */
.block-container{padding:1rem 1.6rem 2.4rem;max-width:1480px}
footer,#MainMenu{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4,h5{letter-spacing:-.01em;font-weight:700}
h5{font-size:1.02rem!important;text-transform:none;letter-spacing:-.015em;color:var(--txt);font-weight:700;margin:.85rem 0 .35rem}
hr{border-color:var(--line)}
[data-testid="stVerticalBlock"]{gap:.85rem}
/* ---- page header ---- */
.ph{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin:0 0 .85rem;padding:12px 16px;background:var(--panel);border:1px solid var(--line);border-radius:12px}
.ph .t{font-size:1.2rem;font-weight:750;line-height:1.2;letter-spacing:-.02em}
.ph .s{color:var(--mut);font-size:.82rem;margin-top:2px;max-width:720px;line-height:1.35}
.ph .chips{display:flex;gap:6px;flex-wrap:wrap}
/* ---- sidebar ---- */
[data-testid="stSidebar"]{background:var(--panel);border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container,[data-testid="stSidebarUserContent"]{padding-top:.6rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.55rem}
.brand{display:flex;align-items:center;gap:11px;padding:.2rem .1rem .5rem}
.brand .lg{flex:0 0 34px;height:34px;border-radius:9px;background:var(--logo-bg);border:1px solid var(--logo-line);display:flex;align-items:center;justify-content:center}
.brand .nm{font-size:1.05rem;font-weight:800;letter-spacing:-.01em;line-height:1.1}
.brand .nm b{color:var(--acc)}
.brand small{display:block;font-size:.68rem;font-weight:500;color:var(--mut);letter-spacing:.03em;margin-top:2px}
.ctx{background:var(--panel2);border:1px solid var(--line);border-radius:var(--r);padding:10px 12px;margin:.1rem 0 .2rem}
.ctx .top{display:flex;justify-content:space-between;align-items:center;font-size:.66rem;letter-spacing:.09em;text-transform:uppercase;color:var(--mut);font-weight:700}
.ctx .sym{font-size:1.15rem;font-weight:750;margin:3px 0 2px;line-height:1.2}
.ctx .meta{font-size:.74rem;color:var(--mut);display:flex;align-items:center;gap:6px}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--flat)}
.dot.on{background:var(--up);box-shadow:0 0 0 3px rgba(34,197,94,.18)}
.navgrp{font-size:.64rem;letter-spacing:.12em;text-transform:uppercase;color:var(--dim);margin:.85rem 0 .2rem .35rem;font-weight:700}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]{padding:.42rem .7rem;border-radius:8px;color:var(--mut)!important;font-size:.88rem;font-weight:550;border-left:3px solid transparent}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover{background:var(--hover);color:var(--txt)!important}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p{color:inherit!important;font-size:.88rem}
.foot{font-size:.68rem;color:var(--dim);line-height:1.4;margin-top:1rem;padding-top:.7rem;border-top:1px solid var(--line)}
[class*="st-key-nav_"]{gap:0;margin-bottom:.2rem}
.navhint{font-size:.69rem;color:var(--dim);line-height:1.25;margin:-.15rem 0 .1rem 2.5rem;padding-right:.4rem}
/* ---- inputs ---- */
[data-testid="stSidebar"] label p,.stSelectbox label p,.stTextInput label p,.stNumberInput label p,.stDateInput label p,.stSlider label p{font-size:.7rem!important;letter-spacing:.07em;text-transform:uppercase;color:var(--mut)!important;font-weight:650}
div[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input,.stDateInput input{background:var(--panel2)!important;border-color:var(--line2)!important;border-radius:8px!important}
.stButton>button,.stDownloadButton>button{border-radius:8px;border:1px solid var(--line2);background:var(--panel2);font-weight:600;font-size:.86rem}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--acc);color:var(--acc)}
.stButton>button[kind="primary"]{background:var(--acc);border-color:var(--acc);color:#fff}
.stButton>button[kind="primary"]:hover{filter:brightness(1.1)}
/* ---- tabs / expanders / alerts ---- */
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:40px;padding:0 14px;font-weight:600;font-size:.86rem;color:var(--mut);background:transparent}
.stTabs [aria-selected="true"]{color:var(--txt)}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:var(--r);background:var(--panel)}
[data-testid="stExpander"] summary{font-weight:600;font-size:.88rem}
[data-testid="stAlert"]{border-radius:var(--r);border:1px solid var(--line2);font-size:.88rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:var(--r)}
/* ---- native metric -> card ---- */
[data-testid="stMetric"]{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 14px}
[data-testid="stMetricLabel"] p{font-size:.68rem!important;letter-spacing:.08em;text-transform:uppercase;color:var(--mut)!important;font-weight:650}
[data-testid="stMetricValue"]{font-size:1.35rem;font-weight:750;font-variant-numeric:tabular-nums}
/* ---- data tables ---- */
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:var(--r);overflow:hidden}
/* ---- cards ---- */
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:12px 14px;min-height:92px;height:100%}
.kpi .l{color:var(--mut);font-size:.66rem;letter-spacing:.09em;text-transform:uppercase;font-weight:700}
.kpi .v{font-size:1.32rem;font-weight:750;line-height:1.3;margin-top:3px;font-variant-numeric:tabular-nums}
.kpi .s{color:var(--mut);font-size:.74rem;line-height:1.4;margin-top:1px}
.kpi .bar{height:5px;border-radius:3px;background:var(--line2);margin-top:8px}
.kpi .bar>div{height:5px;border-radius:3px;background:var(--acc)}
.kpi.t-up{border-top:2px solid var(--up)}.kpi.t-down{border-top:2px solid var(--dn)}
.up{color:var(--up)}.down{color:var(--dn)}.flat{color:var(--flat)}.warn{color:var(--warn)}.muted{opacity:.55}
.badge,.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-weight:700;font-size:.7rem;letter-spacing:.05em;line-height:1.4;border:1px solid}
.b-live,.p-up{background:rgba(34,197,94,.12);color:var(--up);border-color:rgba(34,197,94,.45)}
.b-delayed,.p-warn{background:rgba(245,185,66,.12);color:var(--warn);border-color:rgba(245,185,66,.45)}
.b-hist,.p-flat{background:rgba(138,147,166,.12);color:var(--flat);border-color:rgba(138,147,166,.4)}
.p-down{background:rgba(239,68,68,.12);color:var(--dn);border-color:rgba(239,68,68,.45)}
.p-acc{background:rgba(59,130,246,.12);color:var(--acc2);border-color:rgba(59,130,246,.45)}
/* ---- ticker bar ---- */
.tb{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:14px 18px}
.tb .nm{display:flex;align-items:center;gap:10px;font-size:.95rem;font-weight:700;color:var(--mut)}
.tb .px{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-top:2px}
.tb .price{font-size:2rem;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.1}
.tb .chg{font-size:.98rem;font-weight:700;font-variant-numeric:tabular-nums}
.tb .ohlc{font-size:.74rem;color:var(--mut);margin-top:5px;font-variant-numeric:tabular-nums}
.tb .ohlc b{color:var(--txt);font-weight:600;margin-right:10px}
.tb .cells{display:flex;gap:22px;flex-wrap:wrap}
.tb .cell .k{font-size:.62rem;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);font-weight:700;margin-bottom:4px}
.tb .cell .d{font-size:.7rem;color:var(--mut);margin-top:3px;max-width:230px;line-height:1.3}
/* ---- signal card ---- */
.sc{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px 22px 18px 26px;overflow:hidden}
.sc::before{content:"";position:absolute;left:0;top:0;bottom:0;width:5px;background:var(--tone,var(--flat))}
.sc-up{--tone:var(--up);background:var(--up-bg);border-color:rgba(34,197,94,.35)}
.sc-down{--tone:var(--dn);background:var(--dn-bg);border-color:rgba(239,68,68,.35)}
.sc-wait{--tone:var(--flat)}.sc-closed{--tone:var(--dim)}
.sc .row1{display:flex;justify-content:space-between;gap:18px;align-items:flex-start;flex-wrap:wrap}
.sc .eb{font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);font-weight:700}
.sc .ti{font-size:2.15rem;font-weight:800;letter-spacing:-.02em;line-height:1.15;color:var(--tone);margin-top:4px}
.sc .ti small{font-size:.9rem;font-weight:650;color:var(--mut);letter-spacing:0;margin-left:6px}
.sc .sub{font-size:.92rem;line-height:1.5;margin-top:6px;max-width:620px;color:var(--txt2)}
.sc .score{text-align:right;min-width:112px}
.sc .score .n{font-size:2.3rem;font-weight:800;line-height:1;font-variant-numeric:tabular-nums;color:var(--tone)}
.sc .score .n small{font-size:.85rem;color:var(--mut);font-weight:600}
.sc .score .lb{font-size:.7rem;color:var(--mut);margin-top:4px;letter-spacing:.06em;text-transform:uppercase;font-weight:650}
.sc .meter{position:relative;height:6px;border-radius:3px;background:var(--line2);margin:14px 0 4px}
.sc .meter>i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:var(--tone)}
.sc .meter>u{position:absolute;top:-3px;bottom:-3px;width:1px;background:var(--dim)}
.sc .mlab{display:flex;justify-content:space-between;font-size:.62rem;color:var(--dim);letter-spacing:.04em}
.sc .grid{display:grid;grid-template-columns:repeat(var(--n,5),1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:9px;overflow:hidden;margin-top:14px}
.sc .grid>div{background:var(--panel);padding:9px 12px}
.sc-up .grid>div{background:var(--up-bg)}.sc-down .grid>div{background:var(--dn-bg)}
.sc .grid .k{font-size:.6rem;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);font-weight:700}
.sc .grid .v{font-size:1.1rem;font-weight:750;font-variant-numeric:tabular-nums;margin-top:2px}
.sc .grid .d{font-size:.68rem;color:var(--mut);font-variant-numeric:tabular-nums}
.sc .chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
/* ---- confirmations ---- */
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;height:100%}
.panel .ph2{font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;color:var(--mut);font-weight:700;margin-bottom:8px;display:flex;justify-content:space-between}
.cf{display:flex;gap:10px;align-items:flex-start;padding:7px 0;border-top:1px solid var(--line);font-size:.84rem;line-height:1.4}
.cf:first-of-type{border-top:0}
.cf i{flex:0 0 18px;height:18px;border-radius:50%;font-style:normal;font-size:.7rem;font-weight:800;display:flex;align-items:center;justify-content:center;margin-top:1px}
.cf.y i{background:rgba(34,197,94,.16);color:var(--up)}.cf.n i{background:rgba(239,68,68,.14);color:var(--dn)}.cf.s i{background:var(--line2);color:var(--mut)}
.cf.n{color:var(--mut)}
/* ---- steps / callouts ---- */
.step{display:flex;gap:12px;align-items:flex-start;padding:10px 14px;margin:6px 0;border-radius:var(--r);background:var(--panel);border:1px solid var(--line)}
.step .n{flex:0 0 24px;height:24px;border-radius:6px;background:var(--line2);font-weight:800;font-size:.75rem;display:flex;align-items:center;justify-content:center}
.step .x{font-size:.9rem;line-height:1.5}
.callout{border:1px solid var(--line2);border-left:3px solid var(--warn);background:var(--panel);padding:10px 14px;border-radius:8px;font-size:.88rem;margin:.4rem 0;line-height:1.5}
.callout.c-flat{border-left-color:var(--flat)}.callout.c-acc{border-left-color:var(--acc)}.callout.c-up{border-left-color:var(--up)}.callout.c-down{border-left-color:var(--dn)}
/* ---- lists of levels / scenarios ---- */
.lv{display:flex;justify-content:space-between;align-items:center;padding:7px 0;border-top:1px solid var(--line);font-size:.86rem;font-variant-numeric:tabular-nums}
.lv:first-of-type{border-top:0}.lv .a{color:var(--mut)}.lv .b{font-weight:700}
.scn{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--panel);height:100%}
.scn.bu{border-top:2px solid var(--up)}.scn.be{border-top:2px solid var(--dn)}
.scn .h{font-size:.74rem;letter-spacing:.1em;text-transform:uppercase;font-weight:750;margin-bottom:6px}
.scn ul{margin:0;padding-left:1.1rem;font-size:.86rem;line-height:1.55;color:var(--txt2)}
/* ---- options ladder ---- */
.oc-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--panel)}
table.oc{width:100%;border-collapse:collapse;font-size:.78rem;font-variant-numeric:tabular-nums;min-width:860px}
table.oc th{position:sticky;top:0;background:var(--panel2);color:var(--mut);font-size:.62rem;letter-spacing:.08em;text-transform:uppercase;font-weight:700;padding:8px 8px;text-align:right;border-bottom:1px solid var(--line2);white-space:nowrap}
table.oc th.grp{text-align:center;font-size:.7rem;letter-spacing:.14em}
table.oc th.grp.c{color:var(--up)}table.oc th.grp.p{color:var(--dn)}
table.oc td{padding:6px 8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap;position:relative}
table.oc td.k{text-align:center;font-weight:800;font-size:.86rem;background:var(--panel2);border-left:1px solid var(--line2);border-right:1px solid var(--line2)}
table.oc td.tg{text-align:center;font-size:.6rem;letter-spacing:.08em;color:var(--dim);font-weight:700;width:34px}
table.oc tr.atm td{border-top:1px solid var(--acc);border-bottom:1px solid var(--acc)}
table.oc tr.atm td.k{background:rgba(59,130,246,.18);color:var(--txt)}
table.oc td.itm{background:rgba(245,185,66,.06)}
table.oc td.bar{background-repeat:no-repeat;background-size:var(--w,0%) 78%;background-position:right center}
table.oc td.bar.cb{background-image:linear-gradient(rgba(239,68,68,.30),rgba(239,68,68,.30))}
table.oc td.bar.pb{background-image:linear-gradient(rgba(34,197,94,.30),rgba(34,197,94,.30));background-position:left center}
table.oc td.pos{color:var(--up)}table.oc td.neg{color:var(--dn)}table.oc td.dim{color:var(--dim)}
.oc-legend{display:flex;gap:16px;flex-wrap:wrap;font-size:.72rem;color:var(--mut);margin:.2rem 0 .5rem}
.oc-legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
/* ---- charts: keep wheel/pinch gestures on the chart instead of the page ---- */
.stPlotlyChart,.js-plotly-plot{overscroll-behavior:contain;touch-action:pan-y}
[data-testid="stPlotlyChart"]{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:4px}
/* ---- responsive ---- */
@media (max-width:1100px){.sc .grid{grid-template-columns:repeat(3,1fr)}}
@media (max-width:820px){
 .block-container{padding:.8rem .8rem 3rem}
 .tb{padding:12px 14px}.tb .price{font-size:1.6rem}.tb .cells{gap:14px}
 .sc{padding:16px 16px 14px 20px}.sc .ti{font-size:1.65rem}.sc .score{text-align:left}
 .ph .t{font-size:1.2rem}
}
@media (max-width:560px){.sc .grid{grid-template-columns:repeat(2,1fr)}.tb .cells{display:grid;grid-template-columns:1fr 1fr}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


_theme_component = None


def _skin_file() -> Path:
    return Path(__file__).parent / "data" / "ui_skin.json"


def load_saved_skin() -> None:
    """Put the last colour style back before the page draws. A browser refresh starts a new session."""
    if "ui_skin" in st.session_state:
        return
    try:
        name = json.loads(_skin_file().read_text(encoding="utf-8")).get("skin")
    except Exception:
        return
    if name in SKINS:
        st.session_state["ui_skin"] = name


def _save_skin() -> None:
    name = st.session_state.get("ui_skin")
    if name not in SKINS:
        return
    path = _skin_file()
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"skin": name}), encoding="utf-8")


def theme_sync(paths: list[str] | None = None) -> None:
    """Invisible component that copies the active Streamlit theme (light / dark) onto <html data-theme=...> so our CSS and charts follow it.
    It also flips Streamlit's own theme each time the sidebar toggle (theme_toggle) is pressed, and remembers the choice for every page.
    The chosen colour style is copied onto <html data-skin=...>."""
    global _theme_component
    if _theme_component is None:
        code = (Path(__file__).parent / "assets" / "theme_sync.js").read_text(encoding="utf-8")
        _theme_component = st.components.v2.component("theme_sync", js=code)
    with st.container(key="theme_sync"):
        _theme_component(key="theme_sync_cmp", data={"n": st.session_state.get("theme_n", 0), "paths": paths or [],
                                                     "skin": SKINS.get(st.session_state.get("ui_skin", ""), "default")})


def _bump_theme() -> None:
    st.session_state["theme_n"] = st.session_state.get("theme_n", 0) + 1


SKINS = {"Default": "default",
         "Midnight (pure black) ? dark": "midnight",
         "Dracula ? dark": "dracula",
         "Nord ? dark": "nord",
         "Tokyo Night ? dark": "tokyo",
         "Catppuccin Mocha ? dark": "catppuccin",
         "GitHub Dark ? dark": "github",
         "Solarized Dark ? dark": "solardark",
         "Ocean (blue) ? dark": "ocean",
         "Forest (green) ? dark": "forest",
         "Aurora (gradient) ? dark": "aurora",
         "Sunset (gradient) ? dark": "sunset",
         "GitHub Light ? light": "githublight",
         "Solarized Light ? light": "solarlight",
         "Catppuccin Latte ? light": "latte",
         "Paper (warm) ? light": "paper",
         "Sky (gradient) ? light": "sky"}


def theme_toggle() -> None:
    """Sidebar button that switches the whole app between light and dark, plus a colour style picker."""
    st.button("◐  Light / dark mode", key="theme_btn", on_click=_bump_theme, width="stretch",
              help="Switch between the light and dark look. Everything follows: cards, tables and charts.")
    st.selectbox("Colour style", list(SKINS), key="ui_skin", on_change=_save_skin,
                 help="Dark styles: Midnight, Dracula, Nord, Tokyo Night, Catppuccin Mocha, GitHub Dark, Solarized Dark, Ocean, Forest, Aurora, Sunset. Light styles: GitHub Light, Solarized Light, Catppuccin Latte, Paper, Sky. A style only shows in its own mode, so use the Light / dark button to match.")
    _save_skin()


# Wheel / pinch over a chart zooms the CHART (not the page); double-click resets; drag pans.
PLOT_CONFIG = {"scrollZoom": True, "displaylogo": False, "doubleClick": "reset", "responsive": True,
               "modeBarButtonsToRemove": ["select2d", "lasso2d"]}

_GRID = "rgba(128,128,128,.16)"
_AXIS = "rgba(128,128,128,.35)"


def terminal_layout(fig) -> None:
    """Apply the terminal look to any Plotly figure. Backgrounds are transparent and greys are mid-tone, so it reads on light and dark themes."""
    fig.update_layout(template="none", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=11, color="#7f8aa0"),
                      hoverlabel=dict(bgcolor=PANEL2, bordercolor=LINE2, font=dict(family=FONT, size=12, color=TEXT)))
    fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_AXIS, tickfont=dict(size=10))
    fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID, linecolor=_AXIS, tickfont=dict(size=10))


def plot(fig, **kwargs) -> None:
    terminal_layout(fig)
    fig.update_layout(dragmode=kwargs.pop("dragmode", "pan"))
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, **kwargs)


def esc(x) -> str:
    return html.escape(str(x))


def md(htm: str) -> None:
    """Render an HTML snippet (kept free of blank/indented lines so Markdown never treats it as code)."""
    st.markdown(htm, unsafe_allow_html=True)


def pill(text: str, tone: str = "flat") -> str:
    return f'<span class="pill p-{tone}">{esc(text)}</span>'


def page_header(title: str, subtitle: str = "", chips: str = "") -> None:
    sub = f'<div class="s">{esc(subtitle)}</div>' if subtitle else ""
    right = f'<div class="chips">{chips}</div>' if chips else ""
    md(f'<div class="ph"><div><div class="t">{esc(title)}</div>{sub}</div>{right}</div>')


def nav_group(label: str) -> None:
    md(f'<div class="navgrp">{esc(label)}</div>')


def kpi(col, label: str, value: str, sub: str = "", cls: str = "", bar: float | None = None) -> None:
    """A metric card. `cls` may contain up / down / flat / warn (colours the value) and muted (dims it)."""
    b = f'<div class="bar"><div style="width:{max(0, min(100, bar)):.0f}%"></div></div>' if bar is not None else ""
    col.markdown(f'<div class="kpi"><div class="l">{esc(label)}</div><div class="v {esc(cls)}">{esc(value)}</div>'
                 f'<div class="s">{esc(sub)}</div>{b}</div>', unsafe_allow_html=True)


def steps_html(items: list[str]) -> str:
    """Numbered step cards. Items may contain **bold** markdown."""
    out = []
    for i, s in enumerate(items, 1):
        body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(s))
        out.append(f'<div class="step"><div class="n">{i}</div><div class="x">{body}</div></div>')
    return "".join(out)
