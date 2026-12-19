/* Landing page: hero still and the scene grid, both from data/scenes.json. */
(function () {
  "use strict";
  const { h, loadData, badge, fadeIn } = window.ROSW;

  const pad = (n) => String(n).padStart(2, "0");

  function card(scene, i, total) {
    const img = scene.images && scene.images[0];
    return h(
      "a",
      { class: "card" + (i === 0 ? " card--lead" : ""), href: "scene.html?id=" + encodeURIComponent(scene.slug) },
      h(
        "div",
        { class: "card__media" },
        h("span", { class: "card__no", "aria-hidden": "true", text: pad(i + 1) + " / " + pad(total) }),
        img
          ? fadeIn(h("img", {
              class: "fade",
              src: img,
              alt: "",
              loading: i < 3 ? "eager" : "lazy",
              decoding: "async",
            }))
          : null
      ),
      h(
        "div",
        { class: "card__body" },
        h(
          "div",
          { class: "card__meta" },
          h("span", { class: "eyebrow", text: scene.story || "" }),
          badge(scene.status)
        ),
        h("h3", { class: "card__name" }, h("span", { text: scene.name })),
        scene.description ? h("p", { class: "card__desc", text: scene.description }) : null
      )
    );
  }

  function hero(site, scenes) {
    const want = site.hero || {};
    const scene = scenes.find((s) => s.slug === want.scene) || scenes.find((s) => s.images && s.images.length);
    if (!scene) return;
    const src = want.image || (scene.images && scene.images[0]);
    if (!src) return;
    const img = document.getElementById("hero-img");
    img.src = src;
    fadeIn(img);
    const cap = document.getElementById("hero-cap");
    cap.replaceChildren(
      "Pictured: ",
      h("a", { href: "scene.html?id=" + encodeURIComponent(scene.slug), text: scene.name })
    );
    cap.hidden = false;
  }

  async function main() {
    const box = document.getElementById("cards");
    try {
      const { site, scenes } = await loadData();
      hero(site, scenes);
      if (!scenes.length) {
        box.replaceChildren(h("p", { class: "muted", text: "No scenes are listed in data/scenes.json yet." }));
        return;
      }
      box.removeAttribute("aria-live");
      box.replaceChildren(...scenes.map((s, i) => card(s, i, scenes.length)));
    } catch (err) {
      console.error(err);
      box.replaceChildren(
        h("p", {
          class: "muted",
          text: "The scene list could not be read (data/scenes.json). Serve the site over http and reload.",
        })
      );
    }
  }

  /** The ten characters, each linking straight to its own preview. */
  async function cast() {
    const box = document.getElementById("cast-tiles");
    try {
      const res = await fetch("data/models.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("data/models.json: HTTP " + res.status);
      const { models } = await res.json();
      box.replaceChildren(...models.filter((m) => m.kind === "character").map((m) =>
        h("a", { class: "tile tile--character", href: "models.html?model=" + encodeURIComponent(m.slug) },
          h("div", { class: "tile__media" }, fadeIn(h("img", { class: "fade", src: m.thumb, alt: "", loading: "lazy", decoding: "async" }))),
          h("div", { class: "tile__body" },
            h("h3", { class: "tile__name", text: m.name }),
            h("p", { class: "tile__from", text: m.group })))));
    } catch (err) {
      console.error(err);
      box.closest("section").hidden = true;
    }
  }

  /** The three projects being refined, each linking to its own page. */
  async function projects() {
    const box = document.getElementById("project-cards");
    if (!box) return;
    try {
      const res = await fetch("data/projects.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("data/projects.json: HTTP " + res.status);
      const doc = await res.json();
      const list = doc.projects || [];
      box.replaceChildren(...list.map((p) => {
        const sc = p.scenes || [];
        const first = sc.find((s) => (s.pairs || []).length || (s.stills || []).length) || sc[0] || {};
        const img = (first.pairs && first.pairs[0] && first.pairs[0].after) || (first.stills && first.stills[0] && first.stills[0].src) || (first.sheets && first.sheets[0] && first.sheets[0].src);
        return h("a", { class: "card", href: "project.html?id=" + encodeURIComponent(p.slug) },
          h("div", { class: "card__media" }, img ? fadeIn(h("img", { class: "fade", src: img, alt: "", loading: "lazy", decoding: "async" })) : null),
          h("div", { class: "card__body" },
            h("div", { class: "card__meta" }, h("span", { class: "eyebrow", text: p.story || "" }), badge(sc.length + (sc.length === 1 ? " pilot scene" : " pilot scenes"))),
            h("h3", { class: "card__name" }, h("span", { text: p.name })),
            p.blurb ? h("p", { class: "card__desc", text: p.blurb }) : null));
      }));
    } catch (err) {
      console.error(err);
      box.closest("section").hidden = true;
    }
  }

  main();
  projects();
  cast();
})();
