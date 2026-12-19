/* Scene page: scene.html?id=<slug>, rendered from data/scenes.json. */
(function () {
  "use strict";
  const { h, icon, ICONS, loadData, badge, caption, safeUrl, fadeIn, lockScroll } = window.ROSW;

  const QUALITY =
    "The walkable version is baked for the browser and looks much lower in quality than the rendered scene. " +
    "To get the movie-quality result, download the project and render it.";

  const CONTENTS = [
    ["Blender scene scripts", "The Python that builds the set from nothing, part by part."],
    ["Textures and art", "The surface textures, painted art and decals the set uses."],
    ["Models", "The props and set pieces placed in the scene."],
    ["Render settings", "Cameras, lighting and the settings behind the stills."],
  ];

  const main = document.getElementById("main");

  /* ---------- dialogs ---------- */

  function openDialog(dlg) {
    dlg.showModal();
    lockScroll(true);
  }
  function wireDialog(dlg, onClose) {
    dlg.addEventListener("close", () => {
      lockScroll(false);
      if (onClose) onClose();
    });
    // a click on the backdrop (the dialog element itself) closes it
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg) dlg.close();
    });
    return dlg;
  }
  const closeBtn = (dlg, label) =>
    h("button", { class: "x", type: "button", "aria-label": label || "Close", onclick: () => dlg.close() }, icon(ICONS.close, 20));

  /* ---------- lightbox ---------- */

  function buildLightbox(scene) {
    const images = scene.images || [];
    let at = 0;
    const img = h("img", { alt: "" });
    const count = h("span", { class: "lightbox__count", "aria-live": "polite" });
    const cap = h("p", { class: "lightbox__cap" });
    const dlg = h("dialog", { class: "lightbox", "aria-label": scene.name + ", stills" });

    function show(i) {
      at = (i + images.length) % images.length;
      const text = caption(images[at], scene.name);
      img.src = images[at];
      img.alt = scene.name + (text && text !== scene.name ? ": " + text : "");
      count.textContent = String(at + 1).padStart(2, "0") + " / " + String(images.length).padStart(2, "0");
      cap.textContent = text;
      // warm the neighbours
      [at + 1, at - 1].forEach((n) => {
        const pre = new Image();
        pre.src = images[(n + images.length) % images.length];
      });
    }

    const many = images.length > 1;
    const prev = h("button", { class: "x lightbox__nav lightbox__nav--prev", type: "button", "aria-label": "Previous still", onclick: () => show(at - 1) }, icon(ICONS.left, 24));
    const next = h("button", { class: "x lightbox__nav lightbox__nav--next", type: "button", "aria-label": "Next still", onclick: () => show(at + 1) }, icon(ICONS.right, 24));
    const stage = h("div", { class: "lightbox__stage" }, img, many ? prev : null, many ? next : null);

    dlg.append(h("div", { class: "lightbox__bar" }, count, closeBtn(dlg, "Close the stills")), stage, cap);

    dlg.addEventListener("keydown", (e) => {
      if (!many) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); show(at - 1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); show(at + 1); }
      else if (e.key === "Home") { e.preventDefault(); show(0); }
      else if (e.key === "End") { e.preventDefault(); show(images.length - 1); }
    });
    // clicking the empty stage around the picture closes
    stage.addEventListener("click", (e) => { if (e.target === stage) dlg.close(); });
    // swipe
    let x0 = null;
    stage.addEventListener("touchstart", (e) => { x0 = e.changedTouches[0].clientX; }, { passive: true });
    stage.addEventListener("touchend", (e) => {
      if (x0 === null || !many) return;
      const dx = e.changedTouches[0].clientX - x0;
      if (Math.abs(dx) > 48) show(at + (dx < 0 ? 1 : -1));
      x0 = null;
    }, { passive: true });

    let opener = null;
    wireDialog(dlg, () => { if (opener) opener.focus(); });
    return {
      el: dlg,
      open(i, from) { opener = from || null; show(i); openDialog(dlg); },
    };
  }

  /* ---------- download panel ---------- */

  function buildDownload(scene) {
    const url = safeUrl(scene.download);
    const dlg = h("dialog", { class: "panel", "aria-labelledby": "dl-title" });
    const action = url
      ? h("a", { class: "btn", href: url, rel: "noopener" }, icon(ICONS.down), "Download the project")
      : h("button", { class: "btn", type: "button", disabled: true }, "Download not open yet");
    dlg.append(
      h(
        "div",
        { class: "panel__in" },
        h(
          "div",
          { class: "panel__top" },
          h("div", {}, h("p", { class: "eyebrow eyebrow--ember", text: scene.name }), h("h2", { class: "display", id: "dl-title", text: "What the download contains" })),
          closeBtn(dlg, "Close the download panel")
        ),
        h(
          "ol",
          { class: "panel__list" },
          CONTENTS.map(([name, what], i) =>
            h("li", {}, h("i", { "aria-hidden": "true", text: String(i + 1).padStart(2, "0") }), h("div", {}, h("b", { text: name }), h("span", { text: what })))
          )
        ),
        h("p", {
          class: "panel__state",
          text: url
            ? "The project is ready to download."
            : "Downloads open with membership. Membership is planned and not open yet.",
        }),
        action
      )
    );
    wireDialog(dlg);
    return dlg;
  }

  /* ---------- walk overlay ---------- */

  function buildWalk(scene, url) {
    const frame = h("iframe", { title: scene.name + ", walkable version", allowfullscreen: true });
    const dlg = h("dialog", { class: "walk", "aria-label": scene.name + ", walkable version" });
    dlg.append(
      h(
        "div",
        { class: "walk__bar" },
        h("p", { class: "walk__title", text: scene.name }),
        h("p", { class: "walk__note" }, h("b", { text: "Browser bake. " }), QUALITY),
        h("button", { class: "btn btn--ghost", type: "button", onclick: () => dlg.close() }, icon(ICONS.close, 16), "Close")
      ),
      frame
    );
    let opener = null;
    wireDialog(dlg, () => {
      frame.src = "about:blank"; // unload the viewer and free the model
      if (opener) opener.focus();
    });
    return {
      el: dlg,
      open(from) { opener = from; frame.src = url; openDialog(dlg); },
    };
  }

  /* ---------- page ---------- */

  function empty(title, body, id) {
    document.title = title + " · ROSW film sets";
    main.replaceChildren(
      h(
        "div",
        { class: "empty" },
        h("p", { class: "eyebrow eyebrow--moon", text: "Nothing on this stage" }),
        h("h1", { class: "display", text: title }),
        h("p", { class: "lede muted" }, body, id ? h("code", { text: id }) : null, id ? "." : null),
        h("a", { class: "btn", href: "index.html#scenes" }, "See all the scenes")
      )
    );
  }

  function render(scene, scenes, site) {
    document.title = scene.name + " · ROSW film sets";
    const images = scene.images || [];
    const box = buildLightbox(scene);
    const dl = buildDownload(scene);
    const walkUrl = safeUrl(scene.walk);
    const walk = walkUrl ? buildWalk(scene, walkUrl) : null;

    const dlBtn = h("button", { class: "btn", type: "button", "aria-haspopup": "dialog", onclick: () => openDialog(dl) }, icon(ICONS.down), "Download the project");
    const walkBtn = walk
      ? h("button", { class: "btn btn--moon", type: "button", "aria-haspopup": "dialog", onclick: (e) => walk.open(e.currentTarget) }, icon(ICONS.walk), "Walk the scene")
      : h("p", { class: "btn is-off", text: "Walk version in preparation" });

    const plate = images.length
      ? h(
          "button",
          { class: "plate", type: "button", "aria-label": "Open the stills, starting with the lead still", onclick: (e) => box.open(0, e.currentTarget) },
          fadeIn(h("img", { class: "fade", src: images[0], alt: scene.name + ", lead still", decoding: "async", fetchpriority: "high" })),
          h("span", { class: "plate__hint", "aria-hidden": "true", text: images.length + (images.length === 1 ? " still" : " stills") })
        )
      : null;

    const clips = (scene.clips || []).map((c) => ({ title: c.title || "", src: safeUrl(c.src), poster: safeUrl(c.poster), pending: !c.src && !!c.pending })).filter((c) => c.src || c.pending);
    const ph = window.ROSW.polyhavenCredits(scene.polyhaven, scene.name);
    const sheet = safeUrl(scene.sheet);
    const facts = (scene.facts || []).filter((f) => f && f.label && f.value);
    const credits = scene.credits || [];
    const at = scenes.indexOf(scene);
    const prev = scenes[(at - 1 + scenes.length) % scenes.length];
    const next = scenes[(at + 1) % scenes.length];

    const parts = [
      h(
        "div",
        { class: "wrap scene-top" },
        h("a", { class: "back", href: "index.html#scenes" }, icon(ICONS.back, 16), "All scenes"),
        h(
          "header",
          { class: "scene-head" },
          h("p", { class: "eyebrow eyebrow--ember", text: scene.story || "" }),
          h("h1", { class: "display", text: scene.name }),
          h(
            "div",
            { class: "scene-head__meta" },
            badge(scene.status),
            scene.note ? h("p", { class: "scene-head__note", text: scene.note }) : null
          )
        ),
        plate
      ),

      h(
        "section",
        { class: "section section--tight wrap scene-grid", "aria-label": "About this scene" },
        h(
          "div",
          {},
          scene.description ? h("p", { class: "scene-desc", text: scene.description }) : null,
          facts.length
            ? h("dl", { class: "facts" }, facts.map((f) => h("div", {}, h("dt", { text: f.label }), h("dd", { text: f.value }))))
            : null
        ),
        h(
          "div",
          { class: "actions" },
          dlBtn,
          h("p", { class: "actions__sub", text: "Scripts, textures and art, models, render settings." }),
          walkBtn,
          h("aside", { class: "quality", "aria-label": "About the walkable version" }, h("b", { text: "Before you walk" }), h("p", { text: QUALITY }))
        )
      ),

      clips.length
        ? h(
            "section",
            { class: "section section--tight section--rule wrap", "aria-labelledby": "clips-title" },
            h("div", { class: "gallery-head" }, h("h2", { class: "display", id: "clips-title", text: clips.length > 1 ? "Fly-throughs" : "Fly-through" })),
            h(
              "div",
              { class: "clips" },
              clips.map((c) =>
                c.pending
                  ? h(
                      "figure",
                      { class: "clip clip--pending" },
                      h(
                        "div",
                        { class: "clip__wait" },
                        c.poster ? h("img", { src: c.poster, alt: "", loading: "lazy", decoding: "async" }) : null,
                        h("p", {}, h("b", { text: "Still rendering. " }), "The fly-through is being rendered and will appear here when it is done.")
                      ),
                      h("figcaption", { text: c.title })
                    )
                  : h(
                  "figure",
                  { class: "clip" },
                  h("video", { src: c.src, poster: c.poster || "", controls: true, loop: true, playsinline: true, preload: "none", "aria-label": scene.name + ", " + c.title }),
                  h("figcaption", { text: c.title })
                )
              )
            )
          )
        : null,

      images.length
        ? h(
            "section",
            { class: "section section--tight section--rule wrap", "aria-labelledby": "stills-title" },
            h(
              "div",
              { class: "gallery-head" },
              h("h2", { class: "display", id: "stills-title", text: "Stills" }),
              site.stillsNote ? h("p", { text: site.stillsNote }) : null,
              sheet ? h("p", {}, h("a", { href: sheet, target: "_blank", rel: "noopener", text: "Open the contact sheet" })) : null
            ),
            h(
              "ul",
              { class: "gallery" },
              images.map((src, i) => {
                const text = caption(src, scene.name);
                return h(
                  "li",
                  {},
                  h(
                    "button",
                    { class: "thumb", type: "button", "aria-label": "Open still " + (i + 1) + " of " + images.length + (text ? ": " + text : ""), onclick: (e) => box.open(i, e.currentTarget) },
                    fadeIn(h("img", { class: "fade", src, alt: "", loading: "lazy", decoding: "async" })),
                    h("span", { class: "thumb__cap", "aria-hidden": "true", text: text })
                  )
                );
              })
            )
          )
        : null,

      h(
        "section",
        { class: "section section--tight section--rule wrap credits", "aria-labelledby": "credits-title" },
        h("h2", { class: "display", id: "credits-title", text: "Credits and licence" }),
        h(
          "div",
          {},
          credits.length ? h("ul", {}, credits.map((c) => h("li", { text: c }))) : h("p", { class: "muted", text: "No third-party credits are recorded for this scene." }),
          ph ? h("p", {}, "Free CC0 assets from Poly Haven: ", ph.button) : null,
          h("p", { class: "licence" }, h("b", { text: "Not settled" }), "Licence terms for paid downloads: to be confirmed.")
        )
      ),

      scenes.length > 1
        ? h(
            "nav",
            { class: "wrap", "aria-label": "Other scenes" },
            h(
              "div",
              { class: "pager" },
              h("a", { href: "scene.html?id=" + encodeURIComponent(prev.slug) }, h("span", { class: "eyebrow", text: "Previous scene" }), h("b", { text: prev.name })),
              h("a", { href: "scene.html?id=" + encodeURIComponent(next.slug) }, h("span", { class: "eyebrow", text: "Next scene" }), h("b", { text: next.name }))
            )
          )
        : null,

      box.el,
      dl,
      walk ? walk.el : null,
      ph ? ph.dialog : null,
    ];
    main.replaceChildren(...parts.filter(Boolean));
  }

  async function start() {
    const id = new URLSearchParams(location.search).get("id");
    let data;
    try {
      data = await loadData();
    } catch (err) {
      console.error(err);
      empty("The scene list could not be read", "data/scenes.json did not load. Serve the site over http and reload.");
      return;
    }
    const scene = id ? data.scenes.find((s) => s.slug === id) : null;
    if (!scene) {
      if (id) empty("No scene by that name", "There is no scene with the id ", id.slice(0, 80));
      else empty("No scene chosen", "This page shows one scene at a time. Pick one from the catalogue.");
      return;
    }
    render(scene, data.scenes, data.site);
  }

  start();
})();
