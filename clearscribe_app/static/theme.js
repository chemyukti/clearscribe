// Light / dark switch shared by ClearScribe, the Noise Lab and the Project journey: Auto -> Light -> Dark.
// The choice is kept in localStorage "g9_theme"; a small inline script in each page's <head> applies it before the
// CSS loads (no flash). Auto removes data-theme, so the page follows the system setting.
(function () {
  const KEY = "g9_theme";
  const ORDER = ["auto", "light", "dark"];
  const LABEL = { auto: "◐ Auto", light: "☀ Light", dark: "☾ Dark" };
  const get = () => { try { return localStorage.getItem(KEY) || "auto"; } catch { return "auto"; } };
  function apply(mode) {
    if (mode === "light" || mode === "dark") document.documentElement.dataset.theme = mode;
    else delete document.documentElement.dataset.theme;
    try { if (mode === "auto") localStorage.removeItem(KEY); else localStorage.setItem(KEY, mode); } catch { /* off */ }
    document.querySelectorAll("[data-theme-button]").forEach((b) => {
      b.textContent = LABEL[mode];
      b.title = `Colour theme: ${mode} (click for ${ORDER[(ORDER.indexOf(mode) + 1) % 3]})`;
    });
    document.dispatchEvent(new CustomEvent("g9-theme", { detail: mode }));
  }
  window.g9Theme = { get, apply, next: () => apply(ORDER[(ORDER.indexOf(get()) + 1) % 3]) };
  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-theme-button]").forEach((b) => b.addEventListener("click", window.g9Theme.next));
    apply(get());
  });
})();
