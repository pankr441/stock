// Option chain that updates prices in place. Python draws it once; a local quote
// feed (quote_board.py) is polled every second and only the numbers change.
const fmt = (n) => Number(n).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pct = (n) => (n >= 0 ? "+" : "") + n.toFixed(1) + "%";

function rowHTML(r) {
  if (r.spot != null) return `<div class="gc-spotline"><span data-spot>${fmt(r.spot)}</span></div>`;
  const px = (side, sym, ltp, prev) => {
    if (!ltp) return `<div class="gc-na">—</div>`;
    const chg = prev ? (ltp - prev) / prev * 100 : null;
    const tone = chg > 0 ? "up" : chg < 0 ? "dn" : "";
    const sub = chg == null ? "" : `<small>${pct(chg)}</small>`;
    return `<button type="button" class="gc-px ${tone}" data-pick="${r.k}-${side}" data-sym="${sym || ""}" data-prev="${prev || ""}"><b>${fmt(ltp)}</b>${sub}</button>`;
  };
  const k = `${r.k}${r.atm ? "<em>ATM</em>" : ""}`;
  return `<div class="gc-row">${r.ce_oi || ""}
    ${px("CE", r.ce_sym, r.ce_ltp, r.ce_prev)}
    <div class="gc-k${r.atm ? " atm" : ""}">${k}</div>
    ${px("PE", r.pe_sym, r.pe_ltp, r.pe_prev)}
    ${r.pe_oi || ""}</div>`;
}

function liveOutside(quotes) {
  document.querySelectorAll("[data-live-sym]").forEach((el) => {
    const px = quotes[el.dataset.liveSym];
    if (px) el.textContent = "₹" + fmt(px);
  });
}

function paint(root, data) {
  root.querySelectorAll(".gc-px").forEach((b) => b.classList.toggle("on", b.dataset.pick === data.selected));
}

function apply(root, quotes) {
  root.querySelectorAll("[data-sym]").forEach((el) => {
    const px = quotes[el.dataset.sym];
    if (!px) return;
    const prevN = Number(el.dataset.prev);
    const shown = el.querySelector("b") || el;
    const was = Number(String(shown.textContent).replace(/,/g, ""));
    const next = fmt(px);
    if (shown.textContent && shown.textContent !== next) {
      el.classList.add(px > was ? "tickup" : "tickdn");
      setTimeout(() => el.classList.remove("tickup", "tickdn"), 450);
    }
    shown.textContent = next;
    if (prevN) {
      const chg = (px - prevN) / prevN * 100;
      el.classList.toggle("up", chg > 0);
      el.classList.toggle("dn", chg < 0);
      const sm = el.querySelector("small");
      if (sm) sm.textContent = pct(chg);
    }
  });
  const spot = root.querySelector("[data-spot]");
  const ipx = quotes[root.dataset.index];
  if (spot && ipx) spot.textContent = fmt(ipx);
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let st = parentElement.__chain;
  if (!st) {
    const root = document.createElement("div");
    root.className = "gc";
    parentElement.appendChild(root);
    st = parentElement.__chain = { root };
    st.timer = setInterval(() => {
      if (!st.root.isConnected) { clearInterval(st.timer); return; }
      if (!st.url) return;
      fetch(st.url).then((r) => r.json()).then((q) => { apply(st.root, q); liveOutside(q); }).catch(() => {});
    }, 1000);
  }
  st.url = data.url || "";
  st.root.dataset.index = data.index || "";
  if (st.sig !== data.sig) {
    st.sig = data.sig;
    const head = `<div class="gc-top"><span class="gc-spot">${data.name || ""} <b data-sym="${data.index || ""}">${fmt(data.spot || 0)}</b></span>${data.pcr != null ? `<span>PCR <b>${Number(data.pcr).toFixed(2)}</b></span>` : ""}</div>`;
    const headRow = `<div class="gc-row"><div class="gc-lab ce">CALLS</div><div></div><div></div><div></div><div class="gc-lab pe">PUTS</div></div>
      <div class="gc-row"><div class="gc-col">OI</div><div class="gc-col">Price</div><div class="gc-col">Strike</div><div class="gc-col">Price</div><div class="gc-col">OI</div></div>`;
    st.root.innerHTML = head + headRow + (data.rows || []).map(rowHTML).join("");
    st.root.querySelectorAll("[data-pick]").forEach((b) => {
      b.onclick = () => setTriggerValue("pick", b.dataset.pick);
    });
  }
  paint(st.root, data);
}
