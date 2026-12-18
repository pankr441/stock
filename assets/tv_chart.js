// TradingView-style price chart for the live page, built on TradingView Lightweight Charts (Apache-2.0).
// Python passes one JSON payload (see tv_chart.py). The chart object lives on the parent element so every
// refresh only swaps data: zoom, pan and the crosshair are kept and nothing flickers.
const C = () => window.LightweightCharts;
const UP = "#22c55e", DN = "#ef4444";
const CALL = "#00b386", PUT = "#eb5b3c";   // one colour for a call, one for a put — same as the strategy tags
// Colours that the canvas chart needs as real values come from the CSS variables in ui_kit.py, so they follow the light / dark theme.
const cv = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
const pal = () => ({ BG: cv("--bg", "#0b0e14"), GRID: cv("--grid", "#141a26"), LINE: cv("--line", "#1e2533"), LINE2: cv("--line2", "#2a3345"), TXT: cv("--mut", "#9aa4b6") });
const FONT = 'Inter, "Segoe UI", -apple-system, Roboto, Arial, sans-serif';
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DAY = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const p2 = (n) => String(n).padStart(2, "0");
const price = (v) => Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const sgn = (v) => (v >= 0 ? "+" : "") + price(v);

// Times arrive as exchange-local wall-clock seconds labelled UTC, so the UTC getters print exchange time.
function stamp(t) {
  const d = new Date(t * 1000);
  return `${DAY[d.getUTCDay()]} ${p2(d.getUTCDate())} ${MON[d.getUTCMonth()]} '${String(d.getUTCFullYear()).slice(2)}  ${p2(d.getUTCHours())}:${p2(d.getUTCMinutes())}`;
}

function el(tag, css, text) {
  const e = document.createElement(tag);
  if (css) e.style.cssText = css;
  if (text !== undefined) e.textContent = text;
  return e;
}

function build(root, data) {
  const P = pal();
  const host = el("div", `position:relative;width:100%;height:${data.height}px;background:var(--bg);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-family:${FONT}`);
  const area = el("div", `position:absolute;left:0;top:0;right:0;bottom:30px`);
  const over = el("div", "position:absolute;left:0;top:0;right:0;bottom:0;pointer-events:none;overflow:hidden;z-index:3");   // pattern / strategy name labels
  const tag = el("div", `position:absolute;bottom:3px;display:none;z-index:6;pointer-events:none;background:#000;color:#fff;font:600 12px ${FONT};padding:3px 8px;border-radius:3px;white-space:nowrap`);
  area.appendChild(tag);
  const legend = el("div", "position:absolute;left:10px;top:8px;z-index:5;pointer-events:none;  font-size:12.5px;line-height:1.55;color:var(--txt2);text-shadow:0 0 4px var(--bg),0 0 4px var(--bg)");
    const foot = el("div", `position:absolute;left:0;right:0;bottom:0;height:30px;display:flex;align-items:center;gap:4px;padding:0 8px;border-top:1px solid var(--line);background:var(--bg)`);
  host.append(area, legend, foot);
  root.appendChild(host);

  const L = C();
  const chart = L.createChart(area, {
    autoSize: true,
    layout: { background: { type: "solid", color: P.BG }, textColor: P.TXT, fontFamily: FONT, fontSize: 11,
              panes: { separatorColor: P.LINE, separatorHoverColor: P.LINE2, enableResize: true } },
    grid: { vertLines: { color: P.GRID }, horzLines: { color: P.GRID } },
    crosshair: {
      mode: L.CrosshairMode.Normal,       // free-moving: the horizontal line and its price label follow the mouse exactly
      vertLine: { color: "#758696", width: 1, style: L.LineStyle.Dashed, labelBackgroundColor: "#000000", labelVisible: data.interval_min <= (data.readout_min || 1) },
      horzLine: { color: "#758696", width: 1, style: L.LineStyle.Dashed, labelBackgroundColor: "#000000" },
    },
    rightPriceScale: { borderColor: P.LINE, scaleMargins: { top: 0.08, bottom: 0.08 } },
    timeScale: { borderColor: P.LINE, timeVisible: true, secondsVisible: false, rightOffset: 6, barSpacing: 9, minBarSpacing: 1.5 },
    localization: { timeFormatter: stamp, priceFormatter: price },
    handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true, axisDoubleClickReset: true },
  });
  area.appendChild(over);

  const candle = chart.addSeries(L.CandlestickSeries, {
    upColor: UP, downColor: DN, borderUpColor: UP, borderDownColor: DN, wickUpColor: UP, wickDownColor: DN,
    lastValueVisible: false, priceLineVisible: false,
  });
  const lines = data.lines.map((ln) => chart.addSeries(L.LineSeries, {
    color: ln.color, lineWidth: ln.width, lineStyle: ln.dash ? L.LineStyle.Dashed : L.LineStyle.Solid,
    priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false,
  }, 0));
  let pane = 1, vol = null, rsi = null;
  if (data.has_volume) {
    vol = chart.addSeries(L.HistogramSeries, { priceFormat: { type: "volume" }, priceLineVisible: false, lastValueVisible: false }, pane++);
  }
  if (data.has_rsi) {
    rsi = chart.addSeries(L.LineSeries, {
      color: "#a78bfa", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: true,
      autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 100 } }),
    }, pane);
    for (const [lvl, col] of data.rsi_levels) {
      rsi.createPriceLine({ price: lvl, color: col, lineWidth: 1, lineStyle: L.LineStyle.Dashed, axisLabelVisible: false, title: "" });
    }
  }
  try {
    const ps = chart.panes();
    ps.forEach((p, i) => { if (i > 0) p.setHeight(i === ps.length - 1 && rsi ? 110 : 80); });
  } catch (e) { /* older builds keep equal panes */ }

  const st = { host, chart, candle, lines, vol, rsi, legend, over, n: 0, lastBar: null, price: [], marks: L.createSeriesMarkers(candle, []),
               sig: data.sig, data, hover: null, minMap: new Map(), area, tag };

  // Follow the app's light / dark theme (theme_sync.js flips <html data-theme>); also covers the chart being built before the first reading.
  const retheme = () => {
    if (!host.isConnected) { obs.disconnect(); return; }
    const Q = pal();
    chart.applyOptions({
      layout: { background: { type: "solid", color: Q.BG }, textColor: Q.TXT, panes: { separatorColor: Q.LINE, separatorHoverColor: Q.LINE2 } },
      grid: { vertLines: { color: Q.GRID }, horzLines: { color: Q.GRID } },
      rightPriceScale: { borderColor: Q.LINE }, timeScale: { borderColor: Q.LINE },
    });
  };
  const obs = new MutationObserver(retheme);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-skin"] });
  retheme();

  // Under the mouse: the exact 1-minute bar when the chart is built from bigger candles, otherwise the candle itself.
  const under = (param) => {
    const d = st.data, r = d.readout_min || 1;
    if (!param || !param.time || !param.point || d.interval_min <= r || !st.minMap.size) return null;
    const logical = chart.timeScale().coordinateToLogical(param.point.x);
    if (logical === null || logical === undefined) return null;
    const frac = logical - Math.round(logical) + 0.5;                  // 0..1 across the candle
    const per = d.interval_min / r;
    const k = Math.max(0, Math.min(Math.ceil(per) - 1, Math.floor(frac * per)));
    const t = param.time + k * r * 60;
    const row = st.minMap.get(t);
    return row ? { t, open: row[0], high: row[1], low: row[2], close: row[3] } : { t, none: true };
  };

  // Legend: OHLC of the minute (or bar) under the cursor, plus the indicator values at that bar.
  const draw = (param) => {
    const d = st.data;
    const m = under(param);
    const bar = m && !m.none ? m : (param && param.time ? param.seriesData.get(candle) : st.lastBar);
    legend.textContent = "";
    const head = el("div", "white-space:nowrap");
    head.append(el("span", "font-weight:700;color:var(--txt)", d.title));
    if (m && !m.none) head.append(el("span", "margin-left:10px;color:var(--txt);font-weight:600", `${stamp(m.t).slice(-5)} · ${d.readout_min || 1} min`));
    if (bar) {
      const col = bar.close >= bar.open ? UP : DN, chg = bar.close - bar.open;
      for (const [k, v] of [["O", bar.open], ["H", bar.high], ["L", bar.low], ["C", bar.close]]) {
        head.append(el("span", "margin-left:10px;color:var(--mut)", k), el("span", `margin-left:3px;color:${col}`, price(v)));
      }
      head.append(el("span", `margin-left:10px;color:${col}`, `${sgn(chg)} (${sgn(chg / bar.open * 100)}%)`));
    }
    legend.append(head);
    const row = el("div", "white-space:nowrap;font-size:11.5px");
    lines.forEach((s, i) => {
      const v = param && param.time ? param.seriesData.get(s) : st.lastVal[i];
      if (v && v.value !== undefined) row.append(el("span", `margin-right:12px;color:${d.lines[i].color}`, `${d.lines[i].name} ${price(v.value)}`));
      else if (typeof v === "number") row.append(el("span", `margin-right:12px;color:${d.lines[i].color}`, `${d.lines[i].name} ${price(v)}`));
    });
    legend.append(row);

    // Candle info: patterns on the candle under the cursor (or the latest one) and the plan if a signal fired on it.
    const t0 = param && param.time ? param.time : (st.lastBar ? st.lastBar.time : null);
    const inf = t0 !== null && st.info ? st.info[t0] : null;
    if (inf) {
      const box = el("div", "font-size:11.5px;max-width:480px");
      if (inf.sig) {
        const [side, sc, e, sl, t1, t2] = inf.sig, c = side === "CE" ? CALL : PUT;
        box.append(el("span", `margin-right:12px;color:${c};font-weight:700`, `BUY ${side === "CE" ? "CALL" : "PUT"} score ${sc}`),
                   el("span", "margin-right:12px;color:var(--txt2)", `Entry ${price(e)} · SL ${price(sl)} · T1 ${price(t1)} · T2 ${price(t2)}`));
      }
      const word = { bull: ["▲", UP], bear: ["▼", DN], flat: ["●", "#94a3b8"] };
      for (const row of inf.pat || []) {
        const name = row[0], side = typeof row[1] === "string" ? row[1] : (row[1] ? "bull" : "bear");
        const [mark, col] = word[side] || word.flat;
        box.append(el("span", `margin-right:10px;color:${col}`, `${mark} ${name}`));
      }
      if (inf.strat) {
        const [nb, ns, sc] = inf.strat;
        box.append(el("span", `margin-left:4px;color:${CALL};font-weight:600`, `${nb} BUY`),
                   el("span", "color:var(--txt2)", " · "),
                   el("span", `color:${PUT};font-weight:600`, `${ns} SELL`),
                   el("span", "color:var(--txt2)", ` (consensus ${sc > 0 ? "+" : ""}${sc})`));
      }
      legend.append(box);
    }
    // Time label on the axis showing the exact minute (the built-in label can only show the candle's start).
    if (m && param.point) {
      tag.textContent = stamp(m.t);
      tag.style.display = "block";
      const w = tag.offsetWidth, maxLeft = area.clientWidth - w - 72;
      tag.style.left = Math.max(0, Math.min(maxLeft, param.point.x - w / 2)) + "px";
    } else {
      tag.style.display = "none";
    }
  };
  st.draw = draw;
  st.lastVal = [];
  st.patHits = [];
  chart.subscribeCrosshairMove((param) => {
    draw(param);
    const p = param && param.point;
    const onPat = p && st.patHits && st.patHits.some((h) => p.x >= h.l && p.x <= h.r && p.y >= h.t && p.y <= h.b);
    area.style.cursor = onPat ? "pointer" : "";
  });
  chart.subscribeClick((param) => {
    const p = param && param.point;
    if (!p || !st.patHits || !st.setTriggerValue) return;
    const hit = st.patHits.find((h) => p.x >= h.l && p.x <= h.r && p.y >= h.t && p.y <= h.b);
    if (!hit) return;
    const inf = (st.info && (st.info[hit.lb.t] || st.info[String(hit.lb.t)])) || {};
    st.setTriggerValue("pattern", { name: hit.lb.text, t: hit.lb.t, strat: inf.strat || null, sig: inf.sig || null });
  });

  const ts = chart.timeScale();
  const store = (window.__tvRange = window.__tvRange || {});
  const rangeId = () => (st.data && st.data.range_key) || st.sig;
  ts.subscribeVisibleLogicalRangeChange((r) => { if (r && st.n) store[rangeId()] = { f: r.from - st.n, t: r.to - st.n }; });

  // Range shortcuts, like TradingView's bottom-left bar.
  const btn = (label, fn) => {
    const b = el("button", `background:transparent;border:0;border-radius:5px;    color:var(--mut);font:600 12px ${FONT};padding:3px 8px;cursor:pointer`, label);
        b.onmouseenter = () => (b.style.background = "var(--panel2)");
    b.onmouseleave = () => (b.style.background = "transparent");
    b.onclick = fn;
    foot.append(b);
  };
  const showBars = (k) => ts.setVisibleLogicalRange({ from: st.n - k, to: st.n + 6 });
  const bpd = Math.max(1, st.data.bars_per_day);
  btn("1D", () => showBars(bpd)); btn("3D", () => showBars(bpd * 3)); btn("5D", () => showBars(bpd * 5));
  btn("All", () => showBars(st.n)); btn("Fit", () => { ts.fitContent(); chart.priceScale("right").applyOptions({ autoScale: true }); });
  btn("Live", () => ts.scrollToRealTime());
  foot.append(el("div", "flex:1"));
  foot.append(el("span", "font-size:11px;color:var(--dim)", "Wheel = zoom · drag = pan · drag a price/time axis to stretch · double-click an axis to reset"));

  armLabels(st);
  return st;
}

// Keep STRAT BUY / STRAT SELL (and pattern names) on their candles while the chart moves.
// A refresh used to detach the chart for a moment; the old watcher stopped and the tags were never drawn again.
function armLabels(st) {
  if (st.watchOn) return;
  st.watchOn = true;
  let gone = 0, lastSig = "";
  const watch = () => {
    if (!st.watchOn) return;
    if (!st.host.isConnected) {
      if (++gone > 120) { st.watchOn = false; return; }
      requestAnimationFrame(watch);
      return;
    }
    gone = 0;
    const ts = st.chart.timeScale(), r = ts.getVisibleLogicalRange(), b = st.lastBar;
    const sig = [r && r.from, r && r.to, st.area.clientWidth, st.area.clientHeight,
                 b && st.candle.priceToCoordinate(b.high), b && st.candle.priceToCoordinate(b.low),
                 st.n, st.data && st.data.labels ? st.data.labels.length : 0].join("|");
    if (sig !== lastSig) { lastSig = sig; drawLabels(st); }
    requestAnimationFrame(watch);
  };
  requestAnimationFrame(watch);
}

// Candlestick-pattern names and strategy BUY / SELL tags drawn next to their candle. Each takes the first free spot above / below the candle,
// and the space around the BUY CE / BUY PE arrows is kept free, so nothing overlaps; a label that finds no free spot is left out.
function drawLabels(st) {
  const d = st.data, over = st.over, ts = st.chart.timeScale();
  if (!d || !d.labels || !d.labels.length || !st.barMap) { over.textContent = ""; st.patHits = []; return; }
  const W = st.area.clientWidth - 72;
  let H = st.area.clientHeight * 0.6;
  try { H = st.chart.paneSize(0).height; } catch (e) { /* older builds: keep the estimate */ }
  const LH = 15, ROWS = 7;
  const items = [];
  let waiting = false;
  for (const lb of d.labels) {
    const bar = st.barMap.get(lb.t) || st.barMap.get(Number(lb.t));
    if (!bar) continue;
    const x = ts.timeToCoordinate(lb.t);
    if (x === null || x === undefined) { waiting = true; continue; }
    if (x < -30 || x > W + 30) continue;
    const y = st.candle.priceToCoordinate(lb.side === "up" ? bar[1] : bar[2]);
    if (y === null || y === undefined) { waiting = true; continue; }
    const text = lb.kind === "pat" ? `● ${lb.text}` : lb.text;
    items.push({ lb, x, y, text, w: measureText(text, lb.kind === "strat") + 14 });
  }
  // The chart has not laid out yet. Leave the tags that are already on screen.
  if (!items.length && waiting) return;
  over.textContent = "";
  st.patHits = [];
  if (!items.length) return;
  const rank = (lb) => (lb.kind === "strat" ? 0 : 1);
  items.sort((a, b) => (a.x - b.x) || (rank(a.lb) - rank(b.lb)));
  const placed = [];                                          // rectangles already taken: [left, top, right, bottom]
  const lg = st.legend;                                       // keep the OHLC / indicator header readable
  if (lg && lg.offsetWidth) placed.push([0, 0, lg.offsetLeft + lg.offsetWidth + 8, lg.offsetTop + lg.offsetHeight + 4]);
  const taken = (l, t, r, b) => placed.some(([pl, pt, pr, pb]) => l - 3 < pr && r + 3 > pl && t - 1 < pb && b + 1 > pt);
  for (const m of d.markers || []) {                         // keep the BUY arrows (and their text) clear
    if (!m.text.startsWith("BUY ")) continue;
    const x = ts.timeToCoordinate(m.t), bar = st.barMap.get(m.t);
    if (x === null || x === undefined || !bar) continue;
    if (m.pos === "aboveBar") {
      const y = st.candle.priceToCoordinate(bar[1]);
      if (y !== null && y !== undefined) placed.push([x - 46, y - 64, x + 46, y]);
    } else {
      const y = st.candle.priceToCoordinate(bar[2]);
      if (y !== null && y !== undefined) placed.push([x - 46, y, x + 46, y + 64]);
    }
  }
  for (const it of items) {
    const l = it.x - it.w / 2, r = it.x + it.w / 2, up = it.lb.side === "up";
    let top = null;
    for (let k = 0; k < ROWS; k++) {
      const t = up ? it.y - 10 - (k + 1) * LH : it.y + 8 + k * LH;
      if (t < 0 || t > H - LH) break;
      if (!taken(l, t, r, t + LH - 2)) { top = t; break; }
    }
    if (top === null) continue;                               // no free space: leave this label out rather than overlap
    placed.push([l, top, r, top + LH - 2]);
    const strat = it.lb.kind === "strat";
    const col = it.lb.color;
    const chip = el("div", `position:absolute;left:${l}px;top:${top}px;height:${LH - 2}px;line-height:${LH - 2}px;padding:0 5px;border-radius:3px;white-space:nowrap;` +
      `font:${strat ? 700 : 600} 10.5px ${FONT};` +
      (strat ? `color:#fff;background:${col};`
             : `color:${col};text-shadow:0 0 3px var(--bg),0 0 3px var(--bg);`), it.text);
    if (!strat) st.patHits.push({ l, t: top, r, b: top + LH - 2, lb: it.lb });
    over.append(chip);
  }
}

const measureCtx = document.createElement("canvas").getContext("2d");
function measureText(text, bold) {
  measureCtx.font = `${bold ? 700 : 600} 10.5px ${FONT}`;
  return measureCtx.measureText(text).width;
}

function paintMarkers(st, on) {
  const ms = [];
  for (const m of st.data.markers) {
    if (m.latest && !on) continue;                           // the blinking arrow is hidden on the "off" beat
    ms.push({ time: m.t, position: m.pos, color: m.color, shape: m.shape, text: m.text, size: m.latest ? 2 : m.small ? 0.6 : 1.2 });
  }
  st.marks.setMarkers(ms);
}

function update(st, data, firstBuild) {
  st.data = data;
  const L = C(), ts = st.chart.timeScale();
  const before = ts.getVisibleLogicalRange(), oldN = st.n;
  const follow = !before || before.to >= oldN - 1;       // was the user looking at the newest bar?

  const bars = data.candles.map(([t, o, h, l, c]) => ({ time: t, open: o, high: h, low: l, close: c }));
  st.candle.setData(bars);
  st.barMap = new Map(bars.map((b) => [b.time, [b.open, b.high, b.low, b.close]]));
  st.n = bars.length;
  st.lastBar = bars[bars.length - 1] || null;
  st.minMap = new Map((data.minutes || []).map(([t, o, h, l, c]) => [t, [o, h, l, c]]));
  if (st.vol) st.vol.setData(data.volume.map(([t, v, up]) => ({ time: t, value: v, color: up ? "rgba(34,197,94,.45)" : "rgba(239,68,68,.45)" })));
  if (st.rsi) st.rsi.setData(data.rsi.map(([t, v]) => ({ time: t, value: v })));
  st.lastVal = st.lines.map((s, i) => {
    const pts = data.lines[i].points;
    s.setData(pts.map(([t, v]) => ({ time: t, value: v })));
    return pts.length ? pts[pts.length - 1][1] : null;
  });
  paintMarkers(st, true);
  if (st.blink) { clearInterval(st.blink); st.blink = null; }
  if (data.markers.some((m) => m.latest)) {                 // newest BUY CE / BUY PE arrow blinks so it stands out
    let on = true;
    st.blink = setInterval(() => {
      if (!st.host.isConnected) { clearInterval(st.blink); st.blink = null; return; }
      on = !on;
      paintMarkers(st, on);
    }, 600);
  }
  st.info = data.info || {};

  st.price.forEach((pl) => st.candle.removePriceLine(pl));
  if (st.liveLine) { try { st.candle.removePriceLine(st.liveLine); } catch (e) { /* already gone */ } st.liveLine = null; }
  st.price = data.levels.map((lv) => st.candle.createPriceLine({
    price: lv.price, color: lv.color, lineWidth: lv.width || 1, lineStyle: lv.style, axisLabelVisible: !!lv.axis, title: lv.title || "",
    axisLabelColor: lv.color, axisLabelTextColor: "#ffffff",
  }));
  if (data.last_price != null) {
    st.liveLine = st.candle.createPriceLine({
      price: data.last_price, color: data.last_color, lineWidth: 1, lineStyle: L.LineStyle.Dotted, axisLabelVisible: true, title: "",
      axisLabelColor: data.last_color, axisLabelTextColor: "#ffffff",
    });
  }

  const store = (window.__tvRange = window.__tvRange || {}), saved = store[(data && data.range_key) || st.sig];
  if (firstBuild) {
    if (saved) ts.setVisibleLogicalRange({ from: st.n + saved.f, to: st.n + saved.t });
    else ts.setVisibleLogicalRange({ from: Math.max(0, st.n - data.view_bars), to: st.n + 6 });
  } else if (follow && before && st.n > oldN) {
    const d = st.n - oldN;
    ts.setVisibleLogicalRange({ from: before.from + d, to: before.to + d });
  }
  st.draw(null);
  drawLabels(st);
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let st = parentElement.__tv;
  if (st && (!st.host.isConnected || st.sig !== data.sig)) {
    st.watchOn = false;
    if (st.quoteTimer) { clearInterval(st.quoteTimer); st.quoteTimer = null; }
    try { st.chart.remove(); } catch (e) { /* already gone */ }
    st.host.remove();
    st = parentElement.__tv = null;
  }
  const first = !st;
  if (first) st = parentElement.__tv = build(parentElement, data);
  st.setTriggerValue = setTriggerValue;
  const last = (data.candles || [])[data.candles.length - 1] || [];
  const dataSig = data.candles.length + "|" + last.join(",") + "|" + (data.markers || []).length + "|" + ((data.labels || []).length) + "|" + (data.show_sig || "");
  if (first || st.dataSig !== dataSig) {
    st.dataSig = dataSig;
    update(st, data, first);
  } else {
    st.data = data;
    drawLabels(st);
  }
  armLabels(st);
  if (!st.quoteTimer) {
    st.quoteTimer = setInterval(() => {
      // A Streamlit rerun (the P&L card, for example) can detach this node for a moment.
      // Stopping the timer there left the candle frozen until a full reload.
      if (!st.host.isConnected) return;
      const url = st.data && st.data.quote_url;
      const sym = st.data && st.data.index_symbol;
      if (!url || !sym) return;
      fetch(url).then((r) => r.json()).then((q) => { if (q[sym]) nudge(st, q[sym]); }).catch(() => {});
    }, 1000);
  }
}

// Exchange wall-clock, encoded the same way as the candle times (so 9:15 IST lines up with the axis).
function exchangeNow(st) {
  return Math.floor(Date.now() / 1000) + ((st.data && st.data.tz_offset) || 0);
}

// Candle open for "now", aligned to the session (9:15, 9:20, …) like Groww. Outside market hours, stay on the last bar.
function bucket(st, now) {
  const bar = st.lastBar;
  const step = Math.max(60, ((st.data && st.data.interval_min) || 1) * 60);
  const openMin = (st.data && st.data.session_open_min != null) ? st.data.session_open_min : 9 * 60 + 15;
  const closeMin = (st.data && st.data.session_close_min != null) ? st.data.session_close_min : 15 * 60 + 30;
  const day = Math.floor(now / 86400) * 86400;
  const sod = now - day;
  const dow = new Date(day * 1000).getUTCDay();
  if (!bar || dow === 0 || dow === 6 || sod < openMin * 60 || sod >= closeMin * 60) return bar ? bar.time : day;
  const k = Math.floor((sod - openMin * 60) / step);
  return day + openMin * 60 + k * step;
}

// Groww-style tick: the current candle breathes with each price, and a new candle opens when the timeframe rolls.
function nudge(st, px) {
  paintPrice(px, st.data && st.data.prev_close);
  const bar = st.lastBar;
  if (!bar || !st.candle || !st.chart) return;
  const ps = st.chart.priceScale("right");
  let held = null;
  try { held = ps.getVisibleRange(); } catch (e) { held = null; }
  // A tick inside the picture must not slide every candle. Lock the scale, and only widen it on a breakout.
  try { ps.applyOptions({ autoScale: false }); } catch (e) { /* scale busy */ }
  const open = bucket(st, exchangeNow(st));
  const rolled = open > bar.time;
  const next = rolled
    ? { time: open, open: px, high: px, low: px, close: px }
    : { time: bar.time, open: bar.open, high: Math.max(bar.high, px), low: Math.min(bar.low, px), close: px };
  try { st.candle.update(next); } catch (e) { return; }
  if (held && held.to > held.from && (px < held.from || px > held.to)) {
    const pad = (held.to - held.from) * 0.06;
    try { ps.setVisibleRange({ from: Math.min(held.from, px - pad), to: Math.max(held.to, px + pad) }); } catch (e) { /* scale busy */ }
  }
  if (rolled && st.chart) {
    const ts = st.chart.timeScale();
    const before = ts.getVisibleLogicalRange();
    const follow = !before || before.to >= st.n - 1;
    st.n += 1;
    if (follow && before) ts.setVisibleLogicalRange({ from: before.from + 1, to: before.to + 1 });
  }
  st.lastBar = next;
  if (st.barMap) st.barMap.set(next.time, [next.open, next.high, next.low, next.close]);
  const col = px >= ((st.data && st.data.prev_close) || next.open) ? UP : DN;
  if (st.liveLine) { try { st.liveLine.applyOptions({ price: px, color: col, axisLabelColor: col }); } catch (e) { /* line replaced */ } }
  if (st.draw) st.draw(null);
}

function paintPrice(px, prev) {
  const el = document.getElementById("fo-live-px");
  if (el) el.textContent = px.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const ch = document.getElementById("fo-live-ch");
  if (!ch || !prev) return;
  const d = px - prev, pct = d / prev * 100;
  ch.textContent = (d >= 0 ? "+" : "") + d.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    + " (" + (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%)";
  ch.style.color = d >= 0 ? UP : DN;
}
