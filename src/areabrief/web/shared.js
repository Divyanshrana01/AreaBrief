// What every page shares: day or night view, and a few short helpers.

// Day or night. This runs before the page is drawn, so the wrong one never shows for a moment.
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

// Find a part of the page by its name.
const $ = id => document.getElementById(id);

// Make an element. Text is always added as text, never as HTML, because answers, adverts and the names of shops come
// from outside and must not run as code.
function el(tag, text, className) {
  const node = document.createElement(tag);
  // The AI likes long dashes, and so do the titles of other websites. A comma reads better.
  if (text !== undefined && text !== null) node.textContent = String(text).replace(/\s*\u2014\s*/g, ", ");
  if (className) node.className = className;
  return node;
}

// Send something to our server. Cutting a long text can leave half an emoji, and the server does not take that, so it goes.
const whole = (name, value) => typeof value === "string" ? value.replace(/\p{Cs}/gu, "") : value;
const post = (address, body) => fetch(address, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body, whole)});
// What to say when something went wrong. The browser gives a TypeError when it cannot reach the server.
const problem = error => error instanceof TypeError ? "Could not reach AreaBrief. Check that the server is running." : error.message;

// The JSON in a reply. When the server said no, stop with its own words, or with a plain sentence if it gave none.
async function readJson(reply, otherwise = "Something in that message is not valid. Please check the numbers.") {
  const found = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(typeof found.detail === "string" ? found.detail : otherwise);
  return found;
}

// Read a reply as it arrives: one event per line. An event that says "error" stops the reading.
async function* listen(reply, otherwise) {
  if (!reply.ok) await readJson(reply, otherwise);  // this always throws
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();  // the last piece may be half a line, so keep it for the next round
    for (const line of lines) {
      const now = JSON.parse(line);
      if (now.event === "error") throw new Error(now.message);
      yield now;
    }
  }
}
