/* Project page: project.html?id=<esc|lot|wdi>, rendered from data/projects.json (written by tools/import_refined.py). */
(function () {
  "use strict";
  const { h, icon, ICONS, safeUrl, fadeIn, lockScroll, polyhavenCredits } = window.ROSW;
  const main = document.getElementById("main");

  /* one lightbox for every picture on the page */
  function buildLightbox() {
    const items = [];
    let at = 0;
    const img = h("img", { alt: "" });
    const count = h("span", { class: "lightbox__count", "aria-live": "polite" });
    const cap = h("p", { class: "lightbox__cap" });
    const dlg = h("dialog", { class: "lightbox", "aria-label": "Pictures" });
    const show = (i) => {
      at = (i + items.length) % items.length;
      img.src = items[at].src;
      img.alt = items[at].cap;
      cap.textContent = items[at].cap;
      count.textContent = String(at + 1).padStart(2, "0") + " / " + String(items.length).padStart(2, "0");
    };
    const prev = h("button", { class: "x lightbox__nav lightbox__nav--prev", type: "button", "aria-label": "Previous picture", onclick: () => show(at - 1) }, icon(ICONS.left, 24));
    const next = h("button", { class: "x lightbox__nav lightbox__nav--next", type: "button", "aria-label": "Next picture", onclick: () => show(at + 1) }, icon(ICONS.right, 24));
    const stage = h("div", { class: "lightbox__stage" }, img, prev, next);
    dlg.append(
      h("div", { class: "lightbox__bar" }, count, h("button", { class: "x", type: "button", "aria-label": "Close", onclick: () => dlg.close() }, icon(ICONS.close, 20))),
      stage,
      cap
    );
    dlg.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { e.preventDefault(); show(at - 1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); show(at + 1); }
    });
    stage.addEventListener("click", (e) => { if (e.target === stage) dlg.close(); });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", () => lockScroll(false));
    return {
      el: dlg,
      add(src, cap) { items.push({ src, cap }); return items.length - 1; },
      open(i) { show(i); dlg.showModal(); lockScroll(true); },
    };
  }

  function pic(box, src, cap, cls) {
    const i = box.add(src, cap);
    return h(
      "button",
      { class: "thumb " + (cls || ""), type: "button", "aria-label": "Open " + cap, onclick: () => box.open(i) },
      fadeIn(h("img", { class: "fade", src, alt: "", loading: "lazy", decoding: "async" }))
    );
  }

  function sceneBlock(scene, box, dialogs) {
    const ph = polyhavenCredits(scene.polyhaven, scene.name);
    if (ph) dialogs.push(ph.dialog);
    const sheets = (scene.sheets || []).filter((s) => safeUrl(s.src));
    const pairs = (scene.pairs || []).filter((p) => safeUrl(p.before) && safeUrl(p.after));
    const stills = (scene.stills || []).filter((s) => safeUrl(s.src));
    const overview = (scene.overview || []).filter((s) => safeUrl(s.src));
    const changed = scene.changed || [];
    return h(
      "section",
      { class: "section section--tight section--rule wrap pscene", id: scene.slug, "aria-labelledby": scene.slug + "-t" },
      h(
        "div",
        { class: "pscene__head" },
        h("div", {}, scene.family ? h("p", { class: "eyebrow", text: scene.family }) : null, h("h2", { class: "display", id: scene.slug + "-t", text: scene.name })),
        ph ? ph.button : null
      ),
      changed.length
        ? h("details", { class: "pscene__changed" }, h("summary", { text: "What the refining pass changed" }), h("ul", {}, changed.map((c) => h("li", { text: c }))))
        : null,
      sheets.map((s) => h("figure", { class: "pscene__sheet" }, pic(box, s.src, scene.name + ": " + (s.title || "comparison sheet"), "thumb--sheet"), h("figcaption", { text: s.title || "" }))),
      pairs.length
        ? h(
            "ul",
            { class: "pairs" },
            pairs.map((p) =>
              h(
                "li",
                { class: "pair" },
                h("div", { class: "pair__half" }, pic(box, p.before, scene.name + ", " + p.camera + ": before"), h("span", { class: "pair__tag", text: "Before" })),
                h("div", { class: "pair__half" }, pic(box, p.after, scene.name + ", " + p.camera + ": after"), h("span", { class: "pair__tag pair__tag--after", text: "After" })),
                h("p", { class: "pair__cap", text: p.camera })
              )
            )
          )
        : null,
      stills.length
        ? h(
            "ul",
            { class: "gallery" },
            stills.map((s) => h("li", {}, pic(box, s.src, scene.name + ", " + s.camera), h("span", { class: "pair__cap", text: s.camera + (pairs.length ? " (no before picture)" : "") })))
          )
        : null,
      overview.length
        ? h(
            "div",
            {},
            h("h3", { class: "pair__cap", text: "Overhead and map" }),
            h("ul", { class: "gallery" }, overview.map((s) => h("li", {}, pic(box, s.src, scene.name + ": " + s.title), h("span", { class: "pair__cap", text: s.title }))))
          )
        : null
    );
  }

  function render(project, all) {
    document.title = project.name + " · ROSW film sets";
    const box = buildLightbox();
    const dialogs = [];
    const scenes = project.scenes || [];
    const others = all.filter((p) => p.slug !== project.slug);
    main.replaceChildren(
      h(
        "div",
        { class: "wrap scene-top" },
        h("a", { class: "back", href: "index.html#projects" }, icon(ICONS.back, 16), "All projects"),
        h(
          "header",
          { class: "scene-head" },
          h("p", { class: "eyebrow eyebrow--ember", text: project.story || "Project" }),
          h("h1", { class: "display", text: project.name }),
          project.blurb ? h("p", { class: "lede muted", text: project.blurb }) : null,
          h("p", { class: "scene-head__note", text: scenes.length + (scenes.length === 1 ? " pilot scene so far" : " pilot scenes so far") + ". More are added as the refining runs finish." })
        ),
        scenes.length ? h("nav", { class: "pnav", "aria-label": "Scenes in this project" }, scenes.map((s) => h("a", { href: "#" + s.slug, text: s.name }))) : null
      ),
      ...scenes.map((s) => sceneBlock(s, box, dialogs)),
      others.length
        ? h("nav", { class: "wrap", "aria-label": "Other projects" }, h("div", { class: "pager" }, others.map((p) => h("a", { href: "project.html?id=" + encodeURIComponent(p.slug) }, h("span", { class: "eyebrow", text: "Project" }), h("b", { text: p.name })))))
        : null,
      box.el,
      ...dialogs
    );
  }

  async function start() {
    const id = new URLSearchParams(location.search).get("id");
    let doc;
    try {
      const res = await fetch("data/projects.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("data/projects.json: HTTP " + res.status);
      doc = await res.json();
    } catch (err) {
      console.error(err);
      main.replaceChildren(h("div", { class: "empty" }, h("h1", { class: "display", text: "The project list could not be read" }), h("a", { class: "btn", href: "index.html" }, "Back to the front page")));
      return;
    }
    const all = doc.projects || [];
    const project = all.find((p) => p.slug === id);
    if (!project) {
      main.replaceChildren(
        h("div", { class: "empty" }, h("h1", { class: "display", text: "No project by that name" }), h("p", { class: "lede muted", text: "Pick one from the front page." }), h("a", { class: "btn", href: "index.html#projects" }, "See the projects"))
      );
      return;
    }
    render(project, all);
  }

  start();
})();
