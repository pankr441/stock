// TradingView-style price chart for the live page, built on TradingView Lightweight Charts (Apache-2.0).
// Python passes one JSON payload (see tv_chart.py). The chart object lives on the parent element so every
// refresh only swaps data: zoom, pan and the crosshair are kept and nothing flickers.
const C = () => window.LightweightCharts;
const UP = "#22c55e", DN = "#ef4444";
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

  const st = { host, chart, candle, lines, vol, rsi, legend, n: 0, lastBar: null, price: [], marks: L.createSeriesMarkers(candle, []),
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
      const box = el("div", "white-space:nowrap;font-size:11.5px");
      if (inf.sig) {
        const [side, sc, e, sl, t1, t2] = inf.sig, c = side === "CE" ? UP : DN;
        box.append(el("span", `margin-right:12px;color:${c};font-weight:700`, `BUY ${side === "CE" ? "CALL" : "PUT"} score ${sc}`),
                   el("span", "margin-right:12px;color:var(--txt2)", `Entry ${price(e)} · SL ${price(sl)} · T1 ${price(t1)} · T2 ${price(t2)}`));
      }
      for (const [name, bull] of inf.pat || []) box.append(el("span", `margin-right:10px;color:${bull ? UP : DN}`, `${bull ? "▲" : "▼"} ${name}`));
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
  chart.subscribeCrosshairMove(draw);

  const ts = chart.timeScale();
  const store = (window.__tvRange = window.__tvRange || {});
  ts.subscribeVisibleLogicalRangeChange((r) => { if (r && st.n) store[st.sig] = { f: r.from - st.n, t: r.to - st.n }; });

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
  return st;
}

function update(st, data, firstBuild) {
  st.data = data;
  const L = C(), ts = st.chart.timeScale();
  const before = ts.getVisibleLogicalRange(), oldN = st.n;
  const follow = !before || before.to >= oldN - 1;       // was the user looking at the newest bar?

  const bars = data.candles.map(([t, o, h, l, c]) => ({ time: t, open: o, high: h, low: l, close: c }));
  st.candle.setData(bars);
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
  st.marks.setMarkers(data.markers.map((m) => ({
    time: m.t, position: m.pos, color: m.color, shape: m.shape, text: m.text, size: m.small ? 0.6 : 1.2,
  })));
  st.info = data.info || {};

  st.price.forEach((pl) => st.candle.removePriceLine(pl));
  st.price = data.levels.map((lv) => st.candle.createPriceLine({
    price: lv.price, color: lv.color, lineWidth: lv.width || 1, lineStyle: lv.style, axisLabelVisible: !!lv.axis, title: lv.title || "",
    axisLabelColor: lv.color, axisLabelTextColor: "#ffffff",
  }));
  if (data.last_price != null) {
    st.price.push(st.candle.createPriceLine({
      price: data.last_price, color: data.last_color, lineWidth: 1, lineStyle: L.LineStyle.Dotted, axisLabelVisible: true, title: "",
      axisLabelColor: data.last_color, axisLabelTextColor: "#ffffff",
    }));
  }

  const store = (window.__tvRange = window.__tvRange || {}), saved = store[st.sig];
  if (firstBuild) {
    if (saved) ts.setVisibleLogicalRange({ from: st.n + saved.f, to: st.n + saved.t });
    else ts.setVisibleLogicalRange({ from: Math.max(0, st.n - data.view_bars), to: st.n + 6 });
  } else if (follow && before && st.n > oldN) {
    const d = st.n - oldN;
    ts.setVisibleLogicalRange({ from: before.from + d, to: before.to + d });
  }
  st.draw(null);
}

export default function (component) {
  const { data, parentElement } = component;
  let st = parentElement.__tv;
  if (st && (!st.host.isConnected || st.sig !== data.sig)) {
    try { st.chart.remove(); } catch (e) { /* already gone */ }
    st.host.remove();
    st = parentElement.__tv = null;
  }
  const first = !st;
  if (first) st = parentElement.__tv = build(parentElement, data);
  update(st, data, first);
}
