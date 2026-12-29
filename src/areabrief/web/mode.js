// Day or night view, the same on every page. This runs before the page is drawn, so the wrong one never shows for a moment.
const isNight = () => document.documentElement.dataset.mode === "night";

// One value from the design system, as it is now, by day or by night.
const token = name => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();

// Put on one view, day or night.
function wear(mode) {
  document.documentElement.dataset.mode = mode;
  // On a phone, the browser's own bars take the colour of the page.
  document.querySelector("meta[name=theme-color]").content = token("page");
}

// Start in the view chosen last time, or the one this device uses.
let saved;
try { saved = localStorage.getItem("mode"); } catch {}  // a browser that blocks cookies blocks this too
wear(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "night" : "day"));
