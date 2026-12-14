# Noelle website — noelle.nevatal.id

A static site: the landing page, the documentation and a site map. No framework and no build step for
hosting — upload this folder as it is.

```
landing/
├── index.html          landing page (English)
├── config.js           ← paste your SourceForge links here
├── styles.css          light (white) and dark (neutral grey) themes, like the app
├── main.js             download links, theme toggle, copy buttons, mobile menu
├── i18n.js             language picker, runtime translations and SEO updates
├── i18n/               one JSON catalog per language + languages.json metadata
├── id/ ja/ es/ ru/ zh/ generated translated landing pages and docs (do not edit by hand)
├── assets/             icon, favicon, app screenshots (light + dark)
├── docs/               generated documentation pages (do not edit by hand)
├── docs-src/           documentation sources (Markdown) — edit these
│   └── id/ ja/ es/ ru/ zh/  translated documentation sources (same file names)
├── build.py            regenerates docs/, translated landing pages, sitemap.xml, robots.txt, 404.html and the footer site map
├── sitemap.xml, robots.txt, 404.html, CNAME
```

## 1. Add the SourceForge link

Open `config.js` and replace `YOUR-PROJECT` with your SourceForge project name:

```js
window.NOELLE_LINKS = {
  download: "https://sourceforge.net/projects/noelleapp/files/latest/download",
  files: "https://sourceforge.net/projects/noelleapp/files/",
  source: "https://github.com/thirza258/NoelleApp",
};
```

Every Download button on the landing page and in the docs uses these links. SourceForge's
`/files/latest/download` link picks the right installer for the visitor's operating system.

## 2. Edit the translations

The landing page, the documentation and the 404 page ship in English, Indonesian, Japanese, Spanish,
Russian and Simplified Chinese. Every visible string of the landing page and the shared site chrome
(header, docs sidebar, pager, footer, 404 page) and its SEO metadata live in `landing/i18n/<code>.json`:

| File | Language | URL |
| --- | --- | --- |
| `en.json` | English (default) | `/` |
| `id.json` | Bahasa Indonesia | `/id/` |
| `ja.json` | 日本語 | `/ja/` |
| `es.json` | Español | `/es/` |
| `ru.json` | Русский | `/ru/` |
| `zh.json` | 简体中文 | `/zh/` |

`landing/i18n/languages.json` holds the language list used by the picker, `hreflang` values,
Open Graph locales and output paths. Keep the same set of keys in every catalog — `build.py`
stops with an error if a translation is missing.

Mark text in `index.html` with one of these attributes:

```html
<h2 data-i18n="features.title">From “which model?” to “it’s running in my app”.</h2>
<h1 data-i18n-html="hero.titleHtml">Your local <span class="accent">AI model lab</span>.</h1>
<img alt="..." data-i18n-attr="alt:hero.screenshotAlt">
<button aria-label="Menu" data-i18n-attr="aria-label:nav.menu;title:nav.menu">
```

Use `data-i18n` for plain text, `data-i18n-html` when the translation contains markup, and
`data-i18n-attr` for attributes (`attribute:key`, separated by `;`). SEO strings are the
`seo.*` keys and are applied to `<title>`, `description`, Open Graph, Twitter and canonical tags.

Then regenerate everything:

```bash
python3 landing/build.py
```

This writes `/id/`, `/ja/`, `/es/`, `/ru/` and `/zh/` (landing page and `docs/`) as complete static
pages with translated content, `<html lang>`, translated `<title>`/meta tags, canonical URLs, Open Graph
locales, `hreflang` alternates and entries in `sitemap.xml`. Crawlers get the translations without
running JavaScript. `i18n.js` drives the language picker on every page, remembers the visitor's choice,
sends `?lang=id` links to the matching page and translates the 404 page (served at every path).

To add another language:

1. Add an object to `landing/i18n/languages.json` (`code`, `path`, `hreflang`, `ogLocale`, `lang`,
   `dir`, `name`, `nativeName`).
2. Copy `en.json` to `<code>.json`, translate every value, and keep the same keys.
3. Add an `<option value="<code>">` to the `[data-language-switch]` select in `index.html`
   (docs pages build their picker from `languages.json`).
4. Translate every `docs-src/*.md` into `docs-src/<code>/` (see below).
5. Run `python3 landing/build.py`.

## 3. Preview

```bash
python3 -m http.server 8000 --directory landing
# open http://localhost:8000
```

## 4. Edit the documentation

Docs pages are Markdown files in `docs-src/` with a short header:

```markdown
---
title: Evaluation Lab
nav: Evaluation Lab            # name in the sidebar (optional)
description: One sentence for search results and the page intro.
section: Using Noelle          # Get started · Using Noelle · Developers · Reference
order: 12                      # position inside the section
slug: evaluation               # URL: /docs/evaluation/
---
```

Translations go in `docs-src/<code>/<same file name>.md`. Translate `title`, `nav`, `description` and the
body; keep `section`, `order` and `slug` as in English, keep every `##`/`###` heading (same number, level and
order — anchors are taken from the English headings, so `docs:<slug>#anchor` works in every language) and
leave code, link targets and commands unchanged. `build.py` stops with an error when a translation is missing
or its headings or front matter don't match. Privacy and terms pages in other languages show a note that the
English version applies.

Link to other pages with `docs:<slug>` (`[the API](docs:api)`, `[trust](docs:models#repositories-that-run-their-own-code)`)
and to the download buttons with `download:`, `files:` or `source:`. Then regenerate:

```bash
pip install markdown-it-py
python3 landing/build.py
```

`build.py` rewrites `docs/`, `sitemap.xml`, `robots.txt`, `404.html`, `CNAME` and the site-map footer of
`index.html` (between the `sitemap:start` / `sitemap:end` markers). It stops with an error if a `docs:` link points to a
page that doesn't exist. The site address is `BASE_URL` at the top of `build.py`; if it ever changes, update it there
and in the `<head>` of `index.html` (canonical, `hreflang` and `og:` URLs).

## 5. Publish on noelle.nevatal.id

The pages use relative links, so any static host works. Two common options:

- **GitHub Pages:** publish the `landing/` folder (for example with the *Deploy static content to Pages* workflow,
  path `landing`). The `CNAME` file sets the custom domain. At your DNS provider for `nevatal.id`, add a
  `CNAME` record `noelle` → `<your-github-user>.github.io`, then enable **Enforce HTTPS** in the repository's Pages
  settings.
- **Any web server or CDN:** upload the folder's contents to the site root and point `noelle.nevatal.id` at it.
  Configure `404.html` as the not-found page.

After the site is live, submit `https://noelle.nevatal.id/sitemap.xml` in Google Search Console and Bing Webmaster
Tools (`robots.txt` already points crawlers to it).

## Screenshots

`assets/screens/*-light.png` and `*-dark.png` are real screenshots of the app at 1440×900. Replace them with
new captures of the same size and names; the page shows the dark version when the dark theme is active.
