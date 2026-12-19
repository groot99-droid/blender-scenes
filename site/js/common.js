/* Shared helpers for both pages. Plain script, no modules, no dependencies. */
(function () {
  "use strict";

  /** Build an element. attrs: {class, text, ...attributes, on<Event>: fn}. */
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  /** Inline SVG icon from a path string (decorative). */
  function icon(d, size) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    const s = size || 18;
    svg.setAttribute("width", s);
    svg.setAttribute("height", s);
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.5");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", d);
    svg.append(p);
    return svg;
  }

  const ICONS = {
    left: "M15 5l-7 7 7 7",
    right: "M9 5l7 7-7 7",
    back: "M20 12H5M11 6l-6 6 6 6",
    close: "M6 6l12 12M18 6L6 18",
    down: "M12 4v12M6 11l6 6 6-6M5 20h14",
    walk: "M4 20l5-14 3 8 3-4 5 10",
  };

  async function loadData() {
    const res = await fetch("data/scenes.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("data/scenes.json: HTTP " + res.status);
    const doc = await res.json();
    const scenes = Array.isArray(doc) ? doc : doc.scenes || [];
    return { site: (doc && doc.site) || {}, scenes };
  }

  function badge(status) {
    const warm = !/first/i.test(status || "");
    return h("span", { class: "badge" + (warm ? " badge--ember" : ""), text: status || "Status not set" });
  }

  /** "CAM_W_BucksRow__day_overcast.jpg" -> "Bucks Row · day overcast" */
  function caption(path, sceneName) {
    const file = String(path).split("/").pop().replace(/\.[a-z0-9]+$/i, "");
    if (/^hero$/i.test(file)) return sceneName || "";
    const [view, look] = file.split("__");
    const words = (s) =>
      s.replace(/^CAM_/i, "")
        .replace(/^(C|W|LAB|CELLAR|PUB|MC|PS|HALL|WLAB2)_/, "")
        .replace(/_/g, " ")
        .replace(/([a-z])([A-Z0-9])/g, "$1 $2")
        .trim();
    return look ? words(view) + " · " + look.replace(/_/g, " ") : words(view);
  }

  /** Only same-site relative paths or http(s) links are followed. */
  function safeUrl(u) {
    if (typeof u !== "string" || !u.trim()) return null;
    const s = u.trim();
    if (/^https?:\/\//i.test(s)) return s;
    if (/^[a-z][a-z0-9+.-]*:/i.test(s) || s.startsWith("//")) return null;
    return s;
  }

  /** Fade an image in once it has loaded (no-op look under reduced motion via CSS). */
  function fadeIn(img) {
    const done = () => img.classList.add("is-in");
    if (img.complete && img.naturalWidth) done();
    else {
      img.addEventListener("load", done, { once: true });
      img.addEventListener("error", done, { once: true });
    }
    return img;
  }

  function lockScroll(on) {
    document.documentElement.classList.toggle("is-locked", !!on);
  }

  /**
   * Poly Haven credits: a small "Credits" button and the pop-up it opens.
   * assets: [{id, title, authors, type, link}]. Returns {button, dialog}, or null when the list is empty.
   */
  function polyhavenCredits(assets, sceneName) {
    const list = (assets || []).filter((a) => a && a.id);
    if (!list.length) return null;
    const dlg = h("dialog", { class: "panel ph", "aria-label": "Credits: Poly Haven assets in " + sceneName });
    const close = () => dlg.close();
    const row = (a) => {
      const url = "https://polyhaven.com/a/" + encodeURIComponent(a.id);
      return h(
        "li",
        {},
        h("a", { href: url, target: "_blank", rel: "noopener", text: a.title || a.id }),
        h("span", { class: "ph__by", text: a.authors ? "by " + a.authors : "author not recorded" }),
        a.type ? h("span", { class: "ph__type", text: a.type }) : null
      );
    };
    dlg.append(
      h(
        "div",
        { class: "panel__in" },
        h(
          "div",
          { class: "panel__top" },
          h("div", {}, h("p", { class: "eyebrow eyebrow--ember", text: sceneName }), h("h2", { class: "display", text: "Credits" })),
          h("button", { class: "x", type: "button", "aria-label": "Close the credits", onclick: close }, icon(ICONS.close, 20))
        ),
        h("p", { class: "ph__lede", text: "This scene uses free CC0 assets from Poly Haven." }),
        h("ul", { class: "ph__list" }, list.map(row)),
        h(
          "p",
          { class: "ph__support" },
          "Poly Haven makes these for everyone, free. ",
          h("a", { href: "https://polyhaven.com", target: "_blank", rel: "noopener", text: "Visit polyhaven.com" }),
          " to support them or to get the full packs."
        )
      )
    );
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", () => lockScroll(false));
    const button = h(
      "button",
      { class: "btn btn--ghost btn--small", type: "button", "aria-haspopup": "dialog", onclick: () => { dlg.showModal(); lockScroll(true); } },
      "Credits"
    );
    return { button, dialog: dlg };
  }

  window.ROSW = { h, icon, ICONS, loadData, badge, caption, safeUrl, fadeIn, lockScroll, polyhavenCredits };
})();
