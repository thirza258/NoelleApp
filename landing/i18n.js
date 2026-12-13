// Noelle landing-page localization (i18n) + SEO.
//
// Translations live in i18n/<code>.json and the language list in
// i18n/languages.json. Each language also has a statically generated page at
// /<code>/ (written by build.py), so search engines get translated <title>,
// description, canonical, Open Graph and hreflang tags without running JS.
// This script re-applies the catalog for ?lang= links and powers the picker.

(function () {
  "use strict";

  var root = document.documentElement;
  var script = document.currentScript || document.querySelector('script[src$="i18n.js"]');
  var base = script ? new URL(".", script.src) : new URL(".", location.href);
  var catalogUrl = function (code) { return new URL("i18n/" + code + ".json", base).href; };
  var languagesUrl = new URL("i18n/languages.json", base).href;

  var state = { languages: null, current: null, catalog: null };

  function canonicalUrl() {
    var link = document.querySelector('link[rel="canonical"]');
    if (!link) return location.origin;
    try { return new URL(link.href).origin; } catch (e) { return location.origin; }
  }

  function normalize(code, languages) {
    if (!code || !languages) return null;
    code = String(code).toLowerCase();
    for (var i = 0; i < languages.locales.length; i++) {
      var locale = languages.locales[i];
      if (locale.code.toLowerCase() === code ||
          locale.lang.toLowerCase() === code ||
          locale.hreflang.toLowerCase() === code) return locale;
    }
    var short = code.split("-")[0];
    for (var j = 0; j < languages.locales.length; j++) {
      if (languages.locales[j].code.toLowerCase() === short) return languages.locales[j];
    }
    return null;
  }

  function detectLocale(languages) {
    var params = new URLSearchParams(location.search);
    var chosen = normalize(params.get("lang"), languages);
    if (chosen) return chosen;

    for (var i = 0; i < languages.locales.length; i++) {
      var locale = languages.locales[i];
      if (locale.path !== "/" && location.pathname.indexOf(locale.path) === 0) return locale;
    }
    return normalize(root.getAttribute("lang"), languages) ||
      normalize(languages.default, languages) ||
      languages.locales[0];
  }

  function setText(el, value) { el.textContent = value; }
  function setHtml(el, value) { el.innerHTML = value; }

  function applyAttributes() {
    document.querySelectorAll("[data-i18n-attr]").forEach(function (el) {
      el.getAttribute("data-i18n-attr").split(";").forEach(function (item) {
        var parts = item.split(":");
        if (parts.length !== 2) return;
        var name = parts[0].trim();
        var value = state.catalog[parts[1].trim()];
        if (name && value !== undefined) el.setAttribute(name, value);
      });
    });
  }

  function applyCatalog(catalog) {
    state.catalog = catalog;
    document.querySelectorAll("[data-i18n]").forEach(function (el) {
      var value = catalog[el.getAttribute("data-i18n")];
      if (value !== undefined) setText(el, value);
    });
    document.querySelectorAll("[data-i18n-html]").forEach(function (el) {
      var value = catalog[el.getAttribute("data-i18n-html")];
      if (value !== undefined) setHtml(el, value);
    });
    applyAttributes();
    updateSeo();
  }

  function setMeta(selector, value) {
    document.querySelectorAll(selector).forEach(function (el) {
      el.setAttribute("content", value);
    });
  }

  function updateSeo() {
    var locale = state.current;
    var catalog = state.catalog;
    if (!locale || !catalog || !state.languages) return;

    var origin = canonicalUrl();
    var url = origin + locale.path;

    root.setAttribute("lang", locale.lang);
    root.setAttribute("dir", locale.dir || "ltr");
    document.title = catalog["seo.title"];
    setMeta('meta[name="description"]', catalog["seo.description"]);
    setMeta('meta[property="og:title"]', catalog["seo.ogTitle"]);
    setMeta('meta[property="og:description"]', catalog["seo.ogDescription"]);
    setMeta('meta[property="og:image:alt"]', catalog["seo.ogImageAlt"]);
    setMeta('meta[name="twitter:title"]', catalog["seo.ogTitle"]);
    setMeta('meta[name="twitter:description"]', catalog["seo.ogDescription"]);
    setMeta('meta[property="og:locale"]', locale.ogLocale);

    var canonical = document.querySelector('link[rel="canonical"]');
    if (canonical) canonical.setAttribute("href", url);
    var ogUrl = document.querySelector('meta[property="og:url"]');
    if (ogUrl) ogUrl.setAttribute("content", url);

    document.querySelectorAll('meta[property="og:locale:alternate"]').forEach(function (el) { el.remove(); });
    var ogAnchor = document.querySelector('meta[property="og:locale"]');
    if (ogAnchor) {
      state.languages.locales.forEach(function (other) {
        if (other.code === locale.code) return;
        var meta = document.createElement("meta");
        meta.setAttribute("property", "og:locale:alternate");
        meta.setAttribute("content", other.ogLocale);
        ogAnchor.parentNode.insertBefore(meta, ogAnchor.nextSibling);
      });
    }

    document.querySelectorAll('link[rel="alternate"][hreflang]').forEach(function (el) { el.remove(); });
    var description = document.querySelector('link[rel="describedby"]');
    var insertBefore = description && description.parentNode === document.head ? description : document.head.firstChild;
    state.languages.locales.forEach(function (other) {
      var link = document.createElement("link");
      link.setAttribute("rel", "alternate");
      link.setAttribute("hreflang", other.hreflang);
      link.setAttribute("href", origin + other.path);
      document.head.insertBefore(link, insertBefore);
    });
    var fallback = document.createElement("link");
    fallback.setAttribute("rel", "alternate");
    fallback.setAttribute("hreflang", "x-default");
    fallback.setAttribute("href", origin + "/");
    document.head.insertBefore(fallback, insertBefore);
  }

  function syncPicker() {
    var picker = document.querySelector("[data-language-switch]");
    if (picker && state.current) picker.value = state.current.code;
  }

  function navigateTo(code) {
    var locale = normalize(code, state.languages);
    if (!locale) return;
    try { localStorage.setItem("noelle-language", locale.code); } catch (e) { /* private mode */ }
    var link = document.querySelector('link[rel="alternate"][hreflang="' + locale.hreflang + '"]');
    if (link) {
      location.href = link.href;
      return;
    }
    location.href = (canonicalUrl() || location.origin) + locale.path;
  }

  function bindPicker() {
    var picker = document.querySelector("[data-language-switch]");
    if (!picker) return;
    picker.addEventListener("change", function () { navigateTo(picker.value); });
  }

  function init() {
    bindPicker();
    fetch(languagesUrl, { cache: "no-cache" })
      .then(function (response) {
        if (!response.ok) throw new Error("languages.json: " + response.status);
        return response.json();
      })
      .then(function (languages) {
        state.languages = languages;
        state.current = detectLocale(languages);
        syncPicker();
        return fetch(catalogUrl(state.current.code), { cache: "no-cache" });
      })
      .then(function (response) {
        if (!response.ok) throw new Error("translation catalog: " + response.status);
        return response.json();
      })
      .then(applyCatalog)
      .catch(function () {
        // Static pages already contain translated text (build.py). If fetch is
        // unavailable (for example file://), keep that content and SEO intact.
        syncPicker();
      });

    window.NoelleI18n = {
      setLanguage: navigateTo,
      get current() { return state.current ? state.current.code : null; },
      get locales() { return state.languages ? state.languages.locales : []; }
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
