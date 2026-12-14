// Noelle website localization (i18n) + SEO.
//
// Translations live in i18n/<code>.json and the language list in
// i18n/languages.json. build.py writes a static page for every language
// (/<code>/ and /<code>/docs/...), so search engines get translated content,
// <title>, description, canonical, Open Graph and hreflang tags without
// running JS. This script:
//   * powers the language picker (and remembers the choice),
//   * sends ?lang=<code> links and a remembered choice to the matching page,
//   * translates the 404 page, which is served at every path,
//   * re-applies a catalog at runtime when no static page exists (file:// preview).

(function () {
  "use strict";

  var root = document.documentElement;
  var page = (document.body && document.body.getAttribute("data-page")) || "landing";
  var STORAGE_KEY = "noelle-language";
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

  function savedLanguage() {
    try { return localStorage.getItem(STORAGE_KEY); } catch (e) { return null; }
  }

  function saveLanguage(code) {
    try { localStorage.setItem(STORAGE_KEY, code); } catch (e) { /* private mode: not remembered */ }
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

  function localeFromPath(languages) {
    for (var i = 0; i < languages.locales.length; i++) {
      var locale = languages.locales[i];
      if (locale.path !== "/" && location.pathname.indexOf(locale.path) === 0) return locale;
    }
    return null;
  }

  function pageLocale(languages) {
    return localeFromPath(languages) ||
      normalize(root.getAttribute("lang"), languages) ||
      normalize(languages.default, languages) ||
      languages.locales[0];
  }

  /** The URL of this page in another language, from the static hreflang links. */
  function alternateFor(locale) {
    var link = document.querySelector('link[rel="alternate"][hreflang="' + locale.hreflang + '"]');
    return link ? link.href : null;
  }

  function sameUrl(a, b) {
    try {
      var x = new URL(a, location.href), y = new URL(b, location.href);
      return x.origin === y.origin && x.pathname.replace(/index\.html$/, "") === y.pathname.replace(/index\.html$/, "");
    } catch (e) { return false; }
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
    root.setAttribute("lang", state.current.lang);
    root.setAttribute("dir", state.current.dir || "ltr");
    if (page === "landing") updateSeo();
    if (page === "404") localize404();
  }

  function setMeta(selector, value) {
    document.querySelectorAll(selector).forEach(function (el) {
      el.setAttribute("content", value);
    });
  }

  // Runtime SEO for the landing page when it was opened with ?lang= and no static page exists.
  function updateSeo() {
    var locale = state.current;
    var catalog = state.catalog;
    if (!locale || !catalog || !state.languages) return;

    var origin = canonicalUrl();
    var url = origin + locale.path;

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
  }

  // The 404 page is one file served at every path: point its links at the visitor's language.
  function localize404() {
    var locale = state.current;
    document.title = state.catalog["notfound.seoTitle"];
    setMeta('meta[name="description"]', state.catalog["notfound.seoDescription"]);
    if (!locale || locale.path === "/") return;
    document.querySelectorAll("a[href]").forEach(function (a) {
      var href = a.getAttribute("href");
      if (href === "/" || /^\/(#|docs\/)/.test(href)) a.setAttribute("href", locale.path + href.slice(1));
    });
  }

  function syncPicker() {
    var picker = document.querySelector("[data-language-switch]");
    if (picker && state.current) picker.value = state.current.code;
  }

  function navigateTo(code) {
    var locale = normalize(code, state.languages);
    if (!locale) return;
    saveLanguage(locale.code);
    var target = alternateFor(locale);
    if (page === "404" || !target) {
      state.current = locale;
      syncPicker();
      loadCatalog(locale);
      return;
    }
    location.href = target;
  }

  function bindPicker() {
    var picker = document.querySelector("[data-language-switch]");
    if (!picker) return;
    picker.addEventListener("change", function () { navigateTo(picker.value); });
  }

  function loadCatalog(locale) {
    return fetch(catalogUrl(locale.code), { cache: "no-cache" })
      .then(function (response) {
        if (!response.ok) throw new Error("translation catalog: " + response.status);
        return response.json();
      })
      .then(applyCatalog);
  }

  /** Decide which language to show; returns true when the browser is leaving for another page. */
  function route(languages) {
    var here = pageLocale(languages);
    var requested = normalize(new URLSearchParams(location.search).get("lang"), languages);
    if (requested) saveLanguage(requested.code);

    if (page === "404") {
      // Path prefix (/id/...) first, then a remembered choice; default English.
      state.current = localeFromPath(languages) || normalize(requested && requested.code, languages) ||
        normalize(savedLanguage(), languages) || normalize(languages.default, languages);
      return false;
    }

    // ?lang=<code>, or a remembered choice on a default-language page: go to the static page.
    var wanted = requested ||
      (here.code === languages.default ? normalize(savedLanguage(), languages) : null);
    if (wanted && wanted.code !== here.code) {
      var target = alternateFor(wanted);
      if (target && !sameUrl(target, location.href)) {
        location.replace(target + location.hash);
        return true;
      }
      if (requested) {  // no static page (e.g. a file:// preview): translate in place
        state.current = wanted;
        return false;
      }
    }
    state.current = here;
    return false;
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
        if (route(languages)) return null;
        syncPicker();
        var staticLocale = pageLocale(languages);
        // Static pages already contain their translation; only the 404 page and in-place
        // translations need the catalog.
        if (page === "404" || state.current.code !== staticLocale.code) return loadCatalog(state.current);
        return null;
      })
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
