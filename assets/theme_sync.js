// Keeps <html data-theme="light|dark"> in step with the Streamlit theme, and flips that theme when the sidebar toggle is pressed.
// Streamlit's own widgets follow its theme natively; this lets our CSS variables (ui_kit.py) and the TradingView-style chart follow it too.
// The page background is read from the rendered app, so "System", Light and Dark are all detected.
const TARGET = { light: "Dark", dark: "Light" };

const current = () => document.documentElement.dataset.theme || "dark";

const closeMenu = () => {
  if (!document.querySelector('[role="menu"]')) return;
  document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
  document.body.click();
};

// Streamlit remembers the theme choice per page address, so a page you have not toggled on would fall back to "System".
// Write the choice for every page of the app, so the look sticks across pages and refreshes.
function remember(target, paths) {
  try {
    for (const p of paths && paths.length ? paths : [window.location.pathname]) {
      localStorage.setItem(`stActiveTheme-${p}-v2`, JSON.stringify(target));
    }
  } catch (e) { /* storage blocked: the choice just will not carry over */ }
}

// Preferred: use Streamlit's own menu (Theme: System / Light / Dark), so nothing reloads and every widget re-themes.
async function viaMenu(target) {
  const btn = document.querySelector('[data-testid="stMainMenuButton"]');
  if (!btn) return false;
  btn.click();
  for (let i = 0; i < 10; i++) {
    await new Promise((r) => setTimeout(r, 120));
    const item = [...document.querySelectorAll('[role="menuitemradio"]')].find((e) => e.textContent.trim().endsWith(target));
    if (item) {
      item.click();
      setTimeout(closeMenu, 250);
      setTimeout(closeMenu, 900);
      return true;
    }
  }
  closeMenu();
  return false;
}

// Fallback: set the stored choice and reload.
function viaStorage(target) {
  try { window.location.reload(); } catch (e) { /* nothing else to do */ }
}

try {
  const kept = localStorage.getItem("ui_skin");
  if (kept) document.documentElement.dataset.skin = kept;
} catch (e) { /* storage blocked */ }

export default function (component) {
  const n = (component.data && component.data.n) || 0;
  const paths = (component.data && component.data.paths) || [];
  const skin = (component.data && component.data.skin) || "default";
  document.documentElement.dataset.skin = skin;
  try {
    if (skin === "default") localStorage.removeItem("ui_skin");
    else localStorage.setItem("ui_skin", skin);
  } catch (e) { /* storage blocked */ }
  if (!window.__themeSync) {
    const root = document.documentElement;
    const apply = () => {
      const app = document.querySelector('[data-testid="stApp"]') || document.body;
      const m = getComputedStyle(app).backgroundColor.match(/[\d.]+/g);
      if (!m || m.length < 3) return;
      if (m.length > 3 && Number(m[3]) === 0) return;               // transparent: not a real reading
      const [r, g, b] = m.map(Number);
      const theme = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 > 0.5 ? "light" : "dark";
      if (root.dataset.theme !== theme) root.dataset.theme = theme;
    };
    apply();
    window.__themeSync = setInterval(apply, 400);
    window.__themeN = n;                                            // the first render only records the counter
    return;
  }
  if (n > window.__themeN) {
    window.__themeN = n;
    const target = TARGET[current()];
    remember(target, paths);
    viaMenu(target).then((ok) => { if (!ok) viaStorage(target); });
  }
}
