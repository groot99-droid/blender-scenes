/* Model library: characters and props from data/models.json, each with its own 3D preview. */
import { Stage } from "./stage.js";

const { h, icon, ICONS, fadeIn, lockScroll } = window.ROSW;
const $ = (id) => document.getElementById(id);
const num = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + " million" : (Math.round(n / 1000) * 1000).toLocaleString("en-GB"));
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

let models = [], stage = null, current = null, opener = null;

function tile(m) {
  return h("a", {
      class: "tile tile--" + m.kind,
      href: "models.html?model=" + m.slug,
      onclick: (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return;
        e.preventDefault();
        opener = e.currentTarget;
        open(m);
      },
    },
    h("div", { class: "tile__media" }, fadeIn(h("img", { class: "fade", src: m.thumb, alt: "", loading: "lazy", decoding: "async" }))),
    h("div", { class: "tile__body" },
      h("h3", { class: "tile__name", text: m.name }),
      m.kind === "character" ? h("p", { class: "tile__from", text: m.group }) : null)
  );
}

function showProps(group) {
  const list = models.filter((m) => m.kind === "prop" && (group === "All" || m.group === group));
  $("props").replaceChildren(...list.map(tile));
}

const press = (row, btn) => { for (const b of row.children) b.setAttribute("aria-pressed", String(b === btn)); };

/** A row of choices, the first one pressed. */
function chips(row, items, on) {
  row.replaceChildren(...items.map(([label, value], i) =>
    h("button", {
      type: "button", class: "chip", "aria-pressed": String(i === 0), text: label,
      onclick: (e) => { press(row, e.currentTarget); on(value); },
    })));
}

function pause(p) {
  if (stage) stage.setPaused(p);
  $("v-pause").textContent = p ? "Play" : "Pause";
}

async function open(m) {
  current = m;
  const d = $("viewer"), state = $("v-state");
  $("v-group").textContent = m.group;
  $("v-name").textContent = m.name;
  $("v-desc").textContent = m.description || "";
  $("v-desc").hidden = !m.description;

  const facts = [["Triangles", num(m.triangles)]];
  if (m.kind === "character") {
    facts.push(["Joints", m.joints + ", with every finger separate"]);
    if (m.cloth) facts.push(["Cloth", "The " + m.cloth + " has joints of its own"]);
  }
  if (m.shown && m.shown < m.triangles) facts.push(["Preview", "Reduced to " + num(m.shown) + " triangles"]);
  $("v-facts").replaceChildren(...facts.map(([k, v]) => h("div", null, h("dt", { text: k }), h("dd", { text: v }))));

  const clips = m.clips || [];
  $("v-clips-box").hidden = !clips.length;
  chips($("v-clips"), clips.map((c) => [c.label, c]), (c) => { if (stage) stage.play(c); pause(false); });

  state.textContent = "Loading the model.";
  state.hidden = false;
  if (!d.open) { d.showModal(); lockScroll(true); }
  d.querySelector(".viewer__side").scrollTop = 0;
  history.replaceState(null, "", "models.html?model=" + m.slug);
  try {
    if (!stage) stage = new Stage($("v-canvas"));
    pause(calm);
    stage.start();
    const ok = await stage.load(m, (p) => {
      if (current === m) state.textContent = "Loading the model, " + Math.min(99, Math.round(p * 100)) + "%";
    });
    if (ok) state.hidden = true;
  } catch (err) {
    console.error(err);
    if (current === m) state.textContent = "This model could not be loaded. Reload the page to try again.";
  }
}

function step(by) {
  const set = models.filter((x) => x.kind === current.kind);
  open(set[(set.indexOf(current) + by + set.length) % set.length]);
}

function wire() {
  const d = $("viewer");
  $("v-close").append(icon(ICONS.close));
  $("v-prev").append(icon(ICONS.left));
  $("v-next").append(icon(ICONS.right));
  $("v-close").onclick = () => d.close();
  $("v-prev").onclick = () => step(-1);
  $("v-next").onclick = () => step(1);
  $("v-pause").onclick = () => stage && pause(!stage.paused);
  $("v-home").onclick = () => stage && stage.home();
  chips($("v-looks"), [["Studio", "studio"], ["Firelight", "fire"], ["Moonlight", "moon"]], (k) => {
    d.dataset.look = k;
    if (stage) stage.setLook(k);
  });
  d.addEventListener("close", () => {
    if (stage) stage.stop();
    current = null;
    lockScroll(false);
    history.replaceState(null, "", "models.html");
    if (opener) opener.focus();
  });
}

async function main() {
  wire();
  try {
    const res = await fetch("data/models.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("data/models.json: HTTP " + res.status);
    models = (await res.json()).models;
  } catch (err) {
    console.error(err);
    $("characters").replaceChildren(h("p", { class: "muted", text: "The model list could not be read (data/models.json). Serve the site over http and reload." }));
    return;
  }
  $("characters").replaceChildren(...models.filter((m) => m.kind === "character").map(tile));
  const groups = ["All", ...new Set(models.filter((m) => m.kind === "prop").map((m) => m.group))];
  chips($("filters"), groups.map((g) => [g, g]), showProps);
  showProps("All");
  if (location.hash) {
    const at = document.getElementById(location.hash.slice(1));
    if (at) at.scrollIntoView();
  }
  const want = models.find((m) => m.slug === new URLSearchParams(location.search).get("model"));
  if (want) open(want);
}

main();
