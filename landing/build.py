#!/usr/bin/env python3
"""Build the Noelle website's documentation and site map.

    pip install markdown-it-py      # once
    python3 landing/build.py        # after editing landing/docs-src/*.md

Writes (all committed, so hosting needs no build step):

* ``docs/index.html`` and ``docs/<slug>/index.html`` from ``docs-src/*.md``
* ``<code>/docs/...`` for every other language from ``docs-src/<code>/*.md`` (same file names)
* ``<code>/index.html``: the landing page with ``i18n/<code>.json`` applied
* ``sitemap.xml`` and ``robots.txt`` for search engines
* ``404.html``
* the site-map footer inside ``index.html`` (between the ``sitemap:start`` / ``sitemap:end`` markers)

A translated docs page must keep the English page's ``##``/``###`` headings (same number, levels and
order): its anchors are the English ones, so ``docs:<slug>#anchor`` links work in every language.
``section``, ``order`` and ``slug`` in its front matter must match the English page.

Docs pages are Markdown with a small front-matter block (title, nav, description, section, order, slug).
Links between pages use ``docs:<slug>`` (optionally ``#anchor``); ``download:``, ``files:`` and ``source:``
become buttons that use the URLs from ``config.js``.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://noelle.nevatal.id"
SITE = Path(__file__).resolve().parent
SOURCES = SITE / "docs-src"
SECTIONS = ("Get started", "Using Noelle", "Developers", "Reference")
SECTION_KEYS = {"Get started": "docs.section.getStarted", "Using Noelle": "docs.section.using",
                "Developers": "docs.section.developers", "Reference": "docs.section.reference"}
LEGAL_SLUGS = ("privacy", "terms")


@dataclass
class Page:
    slug: str
    title: str
    nav: str
    description: str
    section: str
    order: int
    body: str
    source: Path
    prefix: str = ""  # "" for English, "id/" for /id/docs/...

    @property
    def path(self) -> str:
        """Site path, e.g. ``docs/install/`` or ``id/docs/install/``."""
        return self.prefix + ("docs/" if not self.slug else f"docs/{self.slug}/")

    @property
    def depth(self) -> int:
        return self.path.count("/")


def parse(path: Path, prefix: str = "") -> Page:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        raise SystemExit(f"{path.name}: missing front matter")
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"').strip("'")
    for key in ("title", "description", "section", "order"):
        if key not in meta:
            raise SystemExit(f"{path.name}: front matter needs '{key}'")
    if meta["section"] not in SECTIONS:
        raise SystemExit(f"{path.name}: unknown section {meta['section']!r} (use one of {SECTIONS})")
    return Page(slug=meta.get("slug", path.stem), title=meta["title"], nav=meta.get("nav") or meta["title"],
                description=meta["description"], section=meta["section"], order=int(meta["order"]),
                body=text[match.end():], source=path, prefix=prefix)


def slugify(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "section"


def relative(from_page: Page | None, target: str) -> str:
    """Relative URL from a page (None = site root) to a site path such as ``docs/install/``."""
    up = "../" * (from_page.depth if from_page else 0)
    return (up + target) or "./"


def render_markdown(page: Page, pages: dict[str, Page], catalog: dict[str, str],
                    anchors: list[str] | None = None) -> tuple[str, list[str]]:
    """Render a page's Markdown; returns the HTML and its heading anchors in order.

    ``anchors`` (the English page's) replaces the anchors of a translated page by position.
    """
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        raise SystemExit("markdown-it-py is required: pip install markdown-it-py") from None
    body = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough").render(page.body)

    def docs_link(match: re.Match[str]) -> str:
        slug, anchor = match.group(1), match.group(2) or ""
        if slug not in pages:
            raise SystemExit(f"{page.source.name}: link to unknown page docs:{slug}")
        return f'href="{relative(page, pages[slug].path)}{anchor}"'

    body = re.sub(r'href="docs:([a-z0-9-]*)(#[^"]*)?"', docs_link, body)
    body = re.sub(r'href="(download|files|source):"',
                  lambda m: f'href="{relative(page, page.prefix)}#download" data-link="{m.group(1)}"', body)
    body = re.sub(r'<a href="(https?://[^"]+)"', r'<a href="\1" rel="noopener"', body)

    seen: set[str] = set()
    found: list[str] = []
    label = html.escape(catalog["docs.anchor"], quote=True)

    def heading(match: re.Match[str]) -> str:
        level, inner = match.group(1), match.group(2)
        if anchors is not None and len(found) < len(anchors):
            anchor = anchors[len(found)]
        else:
            anchor = slugify(inner)
            base, n = anchor, 2
            while anchor in seen:
                anchor, n = f"{base}-{n}", n + 1
        seen.add(anchor)
        found.append(anchor)
        return (f'<h{level} id="{anchor}">{inner}<a class="heading-anchor" href="#{anchor}" '
                f'aria-label="{label}">#</a></h{level}>')

    body = re.sub(r"<h([23])>(.*?)</h\1>", heading, body)
    if anchors is not None and len(found) != len(anchors):
        raise SystemExit(f"{page.source.relative_to(SITE)}: {len(found)} headings, but the English page has "
                         f"{len(anchors)} — keep the same ## / ### headings in the same order")
    body = body.replace("<table>", '<table class="table">')
    return body, found


# ---------------------------------------------------------------------------
# shared layout
# ---------------------------------------------------------------------------

ICON_SPRITE = (SITE / "index.html").read_text(encoding="utf-8").split("<defs>", 1)[1].split("</defs>", 1)[0]


def t(catalog: dict[str, str], key: str, **values: str) -> str:
    """A catalog string, HTML-escaped, with ``{name}`` values filled in (values are escaped too)."""
    text = html.escape(catalog[key])
    for name, value in values.items():
        text = text.replace("{" + name + "}", html.escape(value))
    return text


def head(title: str, description: str, url: str, prefix: str, root_links: bool = False, *,
         locale: dict | None = None, alternates: list[tuple[str, str]] | None = None,
         page_kind: str = "docs") -> str:
    asset = "/" if root_links else prefix
    lang = (locale or {}).get("lang", "en")
    og_locale = (locale or {}).get("ogLocale", "en_US")
    links = "".join(f'  <link rel="alternate" hreflang="{code}" href="{href}">\n' for code, href in alternates or [])
    return f"""<!doctype html>
<html lang="{lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <meta name="description" content="{html.escape(description)}">
  <link rel="canonical" href="{url}">
{links}  <link rel="describedby" type="text/markdown" href="{asset}auth.md">
  <link rel="alternate" type="text/markdown" href="{asset}llms.txt" title="LLM Overview">
  <meta property="og:type" content="{'website' if page_kind == '404' else 'article'}">
  <meta property="og:title" content="{html.escape(title)}">
  <meta property="og:description" content="{html.escape(description)}">
  <meta property="og:url" content="{url}">
  <meta property="og:locale" content="{og_locale}">
  <meta property="og:image" content="{BASE_URL}/assets/screens/mission-light.png">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="theme-color" content="#FFC700" media="(prefers-color-scheme: light)">
  <meta name="theme-color" content="#0B0B0D" media="(prefers-color-scheme: dark)">
  <link rel="icon" type="image/png" href="{asset}assets/favicon.png">
  <link rel="stylesheet" href="{asset}styles.css">
  <script>(function () {{ var t = null; try {{ t = localStorage.getItem("noelle-theme"); }} catch (e) {{}}
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t); }})();</script>
  <script src="{asset}config.js"></script>
  <script src="{asset}i18n.js" defer></script>
  <script src="{asset}agent.js" defer></script>
  <script src="{asset}main.js" defer></script>
</head>
<body data-page="{page_kind}">
  <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>{ICON_SPRITE}</defs></svg>
"""


def language_picker(languages: dict, current: str, catalog: dict[str, str]) -> str:
    options = "".join(
        f'<option value="{loc["code"]}"{" selected" if loc["code"] == current else ""}>{html.escape(loc["nativeName"])}</option>'
        for loc in languages["locales"])
    label = t(catalog, "nav.language")
    return (f'<label class="lang-switch"><span class="visually-hidden" data-i18n="nav.language">{label}</span>'
            f'<select data-language-switch aria-label="{label}" data-i18n-attr="aria-label:nav.language">'
            f'{options}</select></label>')


def header(asset: str, home: str, current: str, catalog: dict[str, str], languages: dict, code: str) -> str:
    """Site header. ``asset``: prefix for root files; ``home``: URL of this language's landing page."""
    def nav(href: str, key: str, name: str) -> str:
        mark = ' aria-current="page"' if name == current else ""
        return f'<a href="{href}"{mark} data-i18n="{key}">{t(catalog, key)}</a>'

    return f"""  <header class="site-header">
    <div class="container nav">
      <a class="brand" href="{home}" aria-label="{t(catalog, 'nav.home')}" data-i18n-attr="aria-label:nav.home">
        <img src="{asset}assets/noelle.png" alt="" width="30" height="30"><span>Noelle</span>
      </a>
      <nav class="nav-links" aria-label="{t(catalog, 'nav.main')}" data-i18n-attr="aria-label:nav.main">
        {nav(home + "#features", "nav.features", "features")}
        {nav(home + "docs/", "nav.docs", "docs")}
        {nav(home + "docs/quickstart/", "footer.quickstart", "quickstart")}
        {nav(home + "docs/api/", "docs.api", "api")}
        {nav(home + "#faq", "nav.faq", "faq")}
      </nav>
      <div class="nav-actions">
        {language_picker(languages, code, catalog)}
        <button class="icon-btn menu-btn" type="button" data-menu aria-label="{t(catalog, 'nav.menu')}" aria-expanded="false" data-i18n-attr="aria-label:nav.menu">
          <svg class="icon"><use href="#i-menu"/></svg></button>
        <button class="icon-btn" type="button" data-theme-toggle aria-label="{t(catalog, 'nav.theme')}" data-i18n-attr="aria-label:nav.theme">
          <svg class="icon show-light"><use href="#i-moon"/></svg><svg class="icon show-dark"><use href="#i-sun"/></svg>
        </button>
        <a class="btn btn-primary btn-small" href="{home}#download" data-link="download">
          <svg class="icon"><use href="#i-download"/></svg><span data-i18n="nav.download">{t(catalog, 'nav.download')}</span></a>
      </div>
    </div>
  </header>
"""


FOOTER_DOC_KEYS = {
    "": "footer.docsOverview", "install": "footer.install", "quickstart": "footer.quickstart",
    "mission": "footer.mission", "models": "footer.models", "evaluation": "footer.evaluation",
    "knowledge": "footer.knowledge", "storage": "footer.storage", "api": "footer.api", "mcp": "footer.mcp",
    "cli": "footer.cli", "privacy": "footer.privacySecurity", "terms": "footer.terms",
    "troubleshooting": "footer.troubleshooting", "changelog": "footer.changelog",
}


def sitemap_footer(pages: list[Page], from_page: Page | None, prefix: str = "") -> str:
    """The footer site map: every page of the site, grouped like the docs sidebar.

    English text with ``data-i18n`` keys; :func:`localize_markup` translates it for other languages.
    ``prefix`` is the language folder (``""`` or ``"id/"``) the links should stay in.
    """
    def link(target: str, text: str, extra: str = "", key: str = "", attr: str = "data-i18n") -> str:
        translation = f' {attr}="{key}"' if key else ""
        return f'<li><a href="{relative(from_page, target)}{extra}"{translation}>{html.escape(text)}</a></li>'

    columns = {
        "Product": [link(prefix, "Features", "#features", "footer.features"),
                    link(prefix, "How it works", "#how", "footer.how"),
                    link(prefix, "Privacy", "#privacy", "footer.privacy"),
                    link(prefix, "Developers", "#developers", "footer.developers"),
                    link(prefix, "Download", "#download", "footer.download"),
                    link(prefix, "FAQ", "#faq", "footer.faq")],
        "Documentation": [link(p.path, p.nav, key=FOOTER_DOC_KEYS.get(p.slug, ""))
                          for p in pages if p.section in ("Get started", "Using Noelle")],
        "Developers & reference": [link(p.path, p.nav, key=FOOTER_DOC_KEYS.get(p.slug, ""))
                                   for p in pages if p.section in ("Developers", "Reference")],
    }
    cols = "\n".join(
        f'        <div><h4 data-i18n="{name}">{label}</h4><ul>{"".join(items)}</ul></div>'
        for name, label, items in (
            ("footer.product", "Product", columns["Product"]),
            ("footer.docs", "Documentation", columns["Documentation"]),
            ("footer.dev", "Developers & reference", columns["Developers & reference"]),
        ))
    home = relative(from_page, prefix)
    return f"""  <footer class="site-footer">
    <div class="container">
      <div class="footer-grid">
        <div class="footer-about">
          <a class="brand" href="{home}"><img src="{relative(from_page, 'assets/noelle.png')}" alt="" width="24" height="24"><span>Noelle</span></a>
          <p data-i18n="footer.about">Your local AI model lab — find, run, evaluate and serve open models on your own computer.</p>
        </div>
{cols}
      </div>
      <div class="footer-bottom">
        <span>© <span data-year></span> <span data-i18n="footer.license">Noelle · MIT License</span></span>
        <span><a href="{relative(from_page, prefix + 'docs/privacy/')}" data-i18n="footer.privacyPolicy">Privacy Policy</a> ·
          <a href="{relative(from_page, prefix + 'docs/terms/')}" data-i18n="footer.terms">Terms of Service</a> ·
          <a href="{relative(from_page, prefix + 'docs/changelog/')}" data-i18n="footer.changelog">Changelog</a> ·
          <a href="{relative(from_page, 'llms.txt')}">llms.txt</a> ·
          <a href="{relative(from_page, 'auth.md')}">auth.md</a> ·
          <a href="{home}#download" data-link="source" data-i18n="footer.source">Source code</a> ·
          <a href="{relative(from_page, 'sitemap.xml')}">sitemap.xml</a></span>
      </div>
    </div>
  </footer>
"""


def sidebar(pages: list[Page], current: Page, catalog: dict[str, str]) -> str:
    parts = [f'<aside class="docs-nav" aria-label="{t(catalog, "footer.docs")}">']
    for section in SECTIONS:
        items = [p for p in pages if p.section == section]
        if not items:
            continue
        parts.append(f'<h4 data-i18n="{SECTION_KEYS[section]}">{t(catalog, SECTION_KEYS[section])}</h4><ul>')
        for p in items:
            mark = ' aria-current="page"' if p is current else ""
            parts.append(f'<li><a href="{relative(current, p.path)}"{mark}>{html.escape(p.nav)}</a></li>')
        parts.append("</ul>")
    parts.append("</aside>")
    return "".join(parts)


def pager(pages: list[Page], current: Page, catalog: dict[str, str]) -> str:
    index = pages.index(current)
    prev_page = pages[index - 1] if index > 0 else None
    next_page = pages[index + 1] if index + 1 < len(pages) else None
    out = [f'<nav class="pager" aria-label="{t(catalog, "docs.pager")}">']
    if prev_page:
        out.append(f'<a class="prev" href="{relative(current, prev_page.path)}"><span>{t(catalog, "docs.previous")}</span>'
                   f"<b>{html.escape(prev_page.nav)}</b></a>")
    if next_page:
        out.append(f'<a class="next" href="{relative(current, next_page.path)}"><span>{t(catalog, "docs.next")}</span>'
                   f"<b>{html.escape(next_page.nav)}</b></a>")
    out.append("</nav>")
    return "".join(out)


def page_alternates(slug: str, languages: dict) -> list[tuple[str, str]]:
    path = "docs/" if not slug else f"docs/{slug}/"
    links = [(loc["hreflang"], f"{BASE_URL}{loc['path']}{path}") for loc in languages["locales"]]
    return links + [("x-default", f"{BASE_URL}/{path}")]


def render_page(page: Page, pages: list[Page], by_slug: dict[str, Page], *, locale: dict, catalog: dict[str, str],
                languages: dict, anchors: list[str] | None = None) -> tuple[str, list[str]]:
    asset = "../" * page.depth
    home = relative(page, page.prefix)
    title = catalog["docs.indexTitle"] if not page.slug else catalog["docs.pageTitle"].replace("{title}", page.title)
    current = "quickstart" if page.slug == "quickstart" else "api" if page.slug == "api" else "docs"
    body, found = render_markdown(page, by_slug, catalog, anchors)
    notice = ""
    if page.prefix and page.slug in LEGAL_SLUGS:
        english = f"{BASE_URL}/docs/{page.slug}/"
        notice = ('      <p class="page-lead translation-note">'
                  + catalog["docs.legalNoticeHtml"].replace("{url}", english) + "</p>\n")
    markup = (head(title, page.description, f"{BASE_URL}/{page.path}", asset, locale=locale,
                   alternates=page_alternates(page.slug, languages))
              + header(asset, home, current, catalog, languages, locale["code"])
              + f"""  <main class="container docs" id="top">
    {sidebar(pages, page, catalog)}
    <article class="prose">
      <h1>{html.escape(page.title)}</h1>
      <p class="page-lead">{html.escape(page.description)}</p>
{notice}{body}
      {pager(pages, page, catalog)}
    </article>
  </main>
""" + sitemap_footer(pages, page, page.prefix) + "</body>\n</html>\n")
    return localize_markup(markup, catalog), found


def render_404(pages: list[Page], catalog: dict[str, str], languages: dict) -> str:
    """One 404 page for every path; i18n.js translates it for /<code>/... paths."""
    body = f"""  <main class="container notfound">
    <h1 data-i18n="notfound.title">{t(catalog, "notfound.title")}</h1>
    <p class="lead" style="margin-inline:auto" data-i18n="notfound.lead">{t(catalog, "notfound.lead")}</p>
    <p><a class="btn btn-primary" href="/" data-i18n="notfound.home">{t(catalog, "notfound.home")}</a> <a class="btn btn-ghost" href="/docs/" data-i18n="notfound.docs">{t(catalog, "notfound.docs")}</a></p>
  </main>
"""
    # a 404 page is served at any path, so its links must be absolute
    footer = sitemap_footer(pages, None).replace('href="./', 'href="/').replace('href="docs/', 'href="/docs/')
    footer = footer.replace('href="sitemap.xml"', 'href="/sitemap.xml"').replace('src="assets/', 'src="/assets/')
    footer = footer.replace('href="llms.txt"', 'href="/llms.txt"').replace('href="auth.md"', 'href="/auth.md"')
    locale = next(loc for loc in languages["locales"] if loc["code"] == languages["default"])
    return head(catalog["notfound.seoTitle"], catalog["notfound.seoDescription"], f"{BASE_URL}/404.html", "/", True,
                locale=locale, page_kind="404") + \
        header("/", "/", "", catalog, languages, locale["code"]) + body + footer + "</body>\n</html>\n"


def load_translations() -> tuple[dict, dict[str, dict[str, str]]]:
    """Load language metadata and every translation catalog from ``i18n/``."""
    directory = SITE / "i18n"
    languages = json.loads((directory / "languages.json").read_text(encoding="utf-8"))
    catalogs: dict[str, dict[str, str]] = {}
    for locale in languages["locales"]:
        code = locale["code"]
        path = directory / f"{code}.json"
        if not path.exists():
            raise SystemExit(f"missing translation catalog: {path.relative_to(SITE)}")
        catalogs[code] = json.loads(path.read_text(encoding="utf-8"))
    default = languages["default"]
    keys = set(catalogs[default])
    for code, catalog in catalogs.items():
        missing = sorted(keys - set(catalog))
        if missing:
            raise SystemExit(f"i18n/{code}.json is missing keys: {', '.join(missing)}")
    return languages, catalogs


def _replace_translated_text(markup: str, attribute: str, catalog: dict[str, str], raw: bool = False) -> str:
    pattern = re.compile(
        rf'(?P<open><(?P<tag>[a-zA-Z][\w:-]*)\b(?P<attrs>[^>]*\s{attribute}="(?P<key>[^"]+)"[^>]*)>)'
        rf'(?P<body>.*?)(?P<close></(?P=tag)>)',
        re.DOTALL,
    )

    def replace(match: re.Match[str]) -> str:
        value = catalog.get(match.group("key"))
        if value is None:
            return match.group(0)
        body = value if raw else html.escape(value)
        return match.group("open") + body + match.group("close")

    return pattern.sub(replace, markup)


def _replace_translated_attrs(markup: str, catalog: dict[str, str]) -> str:
    tag_pattern = re.compile(r'<[a-zA-Z][^>]*\sdata-i18n-attr="[^"]*"[^>]*>', re.DOTALL)

    def replace_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        spec = re.search(r'\sdata-i18n-attr="([^"]*)"', tag)
        if not spec:
            return tag
        for item in spec.group(1).split(";"):
            if ":" not in item:
                continue
            name, key = item.split(":", 1)
            value = catalog.get(key.strip())
            if value is None:
                continue
            tag = re.sub(
                rf'\b{re.escape(name.strip())}="[^"]*"',
                lambda _: f'{name.strip()}="{html.escape(value, quote=True)}"',
                tag,
                count=1,
            )
        return tag

    return tag_pattern.sub(replace_tag, markup)


def localize_markup(markup: str, catalog: dict[str, str]) -> str:
    """Fill every ``data-i18n``, ``data-i18n-html`` and ``data-i18n-attr`` element from a catalog."""
    markup = _replace_translated_text(markup, "data-i18n", catalog)
    markup = _replace_translated_text(markup, "data-i18n-html", catalog, raw=True)
    return _replace_translated_attrs(markup, catalog)


def _replace_meta(markup: str, pattern: str, value: str) -> str:
    return re.sub(pattern, lambda _: value, markup, count=1, flags=re.DOTALL)


def _parent_relative_urls(markup: str) -> str:
    """Rewrite page-relative asset URLs for ``/<code>/`` pages; ``docs/`` links stay in the language folder."""
    pattern = re.compile(r'\b(src|href|data-light|data-dark)="(?P<url>[^"]+)"')

    def replace(match: re.Match[str]) -> str:
        attr, url = match.group(1), match.group(2)
        if (not url or url.startswith(("/", "#", "./", "../", "docs/")) or
                re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url)):
            return match.group(0)
        return f'{attr}="../{url}"'

    return pattern.sub(replace, markup)


def localize_landing(markup: str, locale: dict, catalog: dict[str, str], languages: dict) -> str:
    """Apply one catalog to the landing page and rewrite its SEO metadata."""
    lang = locale["lang"]
    url = BASE_URL + locale["path"]

    markup = localize_markup(markup, catalog)

    markup = re.sub(r'<html lang="[^"]*"', f'<html lang="{lang}"', markup, count=1)
    markup = _replace_meta(markup, r"<title>.*?</title>", f"<title>{html.escape(catalog['seo.title'])}</title>")
    markup = _replace_meta(
        markup,
        r'<meta name="description" content="[^"]*">',
        f'<meta name="description" content="{html.escape(catalog["seo.description"], quote=True)}">',
    )
    markup = _replace_meta(
        markup,
        r'<meta property="og:title" content="[^"]*">',
        f'<meta property="og:title" content="{html.escape(catalog["seo.ogTitle"], quote=True)}">',
    )
    markup = _replace_meta(
        markup,
        r'<meta property="og:description" content="[^"]*">',
        f'<meta property="og:description" content="{html.escape(catalog["seo.ogDescription"], quote=True)}">',
    )
    markup = _replace_meta(
        markup,
        r'<meta property="og:image:alt" content="[^"]*">',
        f'<meta property="og:image:alt" content="{html.escape(catalog["seo.ogImageAlt"], quote=True)}">',
    )
    markup = _replace_meta(
        markup,
        r'<meta name="twitter:title" content="[^"]*">',
        f'<meta name="twitter:title" content="{html.escape(catalog["seo.ogTitle"], quote=True)}">',
    )
    markup = _replace_meta(
        markup,
        r'<meta name="twitter:description" content="[^"]*">',
        f'<meta name="twitter:description" content="{html.escape(catalog["seo.ogDescription"], quote=True)}">',
    )
    markup = _replace_meta(markup, r'<link rel="canonical" href="[^"]*">',
                           f'<link rel="canonical" href="{url}">')
    markup = _replace_meta(markup, r'<meta property="og:url" content="[^"]*">',
                           f'<meta property="og:url" content="{url}">')
    markup = _replace_meta(markup, r'<meta property="og:locale" content="[^"]*">',
                           f'<meta property="og:locale" content="{locale["ogLocale"]}">')

    alternates = "\n".join(
        f'  <meta property="og:locale:alternate" content="{other["ogLocale"]}">'
        for other in languages["locales"] if other["code"] != locale["code"]
    )
    markup = re.sub(r'(?:[ \t]*<meta property="og:locale:alternate" content="[^"]*">\s*)+', alternates + "\n",
                    markup, count=1)

    hreflang = "\n".join(
        f'  <link rel="alternate" hreflang="{other["hreflang"]}" href="{BASE_URL}{other["path"]}">'
        for other in languages["locales"]
    )
    hreflang += f'\n  <link rel="alternate" hreflang="x-default" href="{BASE_URL}/">'
    markup = re.sub(r'(?:[ \t]*<link rel="alternate" hreflang="[^"]*" href="[^"]*">\s*)+', hreflang + "\n",
                    markup, count=1)

    markup = re.sub(r'(<option value="[^"]*") selected>', r"\1>", markup)
    markup = markup.replace(f'<option value="{locale["code"]}">', f'<option value="{locale["code"]}" selected>', 1)
    if locale["path"] != "/":
        markup = _parent_relative_urls(markup)
    return markup


def build_translations(languages: dict, catalogs: dict[str, dict[str, str]]) -> list[str]:
    """Write a static, crawlable landing page for every non-default language."""
    source = (SITE / "index.html").read_text(encoding="utf-8")
    default = languages["default"]
    paths: list[str] = []
    for locale in languages["locales"]:
        code = locale["code"]
        if code == default:
            continue
        markup = localize_landing(source, locale, catalogs[code], languages)
        write(SITE / code / "index.html", markup)
        paths.append(locale["path"])
    return paths


def load_pages(prefix: str = "", folder: Path = SOURCES) -> list[Page]:
    return sorted((parse(p, prefix) for p in folder.glob("*.md")),
                  key=lambda p: (SECTIONS.index(p.section), p.order, p.slug))


def build_docs(languages: dict, catalogs: dict[str, dict[str, str]]) -> dict[str, list[Page]]:
    """Render docs/ for English and <code>/docs/ for every translation; returns the pages per language."""
    default = languages["default"]
    english = load_pages()
    by_slug = {p.slug: p for p in english}
    if "" not in by_slug:
        raise SystemExit("docs-src needs an overview page with slug: \"\"")
    locales = {loc["code"]: loc for loc in languages["locales"]}
    anchors: dict[str, list[str]] = {}
    for page in english:
        markup, anchors[page.slug] = render_page(page, english, by_slug, locale=locales[default],
                                                 catalog=catalogs[default], languages=languages)
        write(SITE / page.path / "index.html", markup)
    result = {default: english}
    for code, locale in locales.items():
        if code == default:
            continue
        folder = SOURCES / code
        prefix = locale["path"].strip("/") + "/"
        translated = load_pages(prefix, folder) if folder.is_dir() else []
        names = {p.source.name for p in english}
        missing = sorted(names - {p.source.name for p in translated})
        if missing:
            raise SystemExit(f"docs-src/{code}/ is missing translations: {', '.join(missing)}")
        for page in translated:
            original = next(p for p in english if p.source.name == page.source.name)
            if (page.slug, page.section, page.order) != (original.slug, original.section, original.order):
                raise SystemExit(f"docs-src/{code}/{page.source.name}: slug, section and order must match the "
                                 f"English page ({original.slug!r}, {original.section!r}, {original.order})")
        local_by_slug = {p.slug: p for p in translated}
        for page in translated:
            markup, _ = render_page(page, translated, local_by_slug, locale=locale, catalog=catalogs[code],
                                    languages=languages, anchors=anchors[page.slug])
            write(SITE / page.path / "index.html", markup)
        result[code] = translated
    return result


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(SITE)}")


def main() -> int:
    languages, catalogs = load_translations()
    docs = build_docs(languages, catalogs)
    pages = docs[languages["default"]]

    landing = SITE / "index.html"
    text = landing.read_text(encoding="utf-8")
    start, end = "<!-- sitemap:start -->", "<!-- sitemap:end -->"
    if start not in text or end not in text:
        raise SystemExit("index.html needs the <!-- sitemap:start --> / <!-- sitemap:end --> markers")
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    write(landing, before + start + "\n" + sitemap_footer(pages, None) + "  " + end + after)
    write(SITE / "404.html", render_404(pages, catalogs[languages["default"]], languages))
    translated_paths = build_translations(languages, catalogs)

    today = _dt.date.today().isoformat()
    urls = [("", "1.0", today)] + [(path, "0.9", today) for path in translated_paths]
    for code, localized in docs.items():
        urls += [(p.path, "0.8" if p.slug else "0.9",
                  _dt.date.fromtimestamp(p.source.stat().st_mtime).isoformat()) for p in localized]
    entries = "\n".join(f"  <url>\n    <loc>{BASE_URL}/{path.lstrip('/')}</loc>\n    <lastmod>{mod}</lastmod>\n"
                        f"    <priority>{priority}</priority>\n  </url>" for path, priority, mod in urls)
    write(SITE / "sitemap.xml", '<?xml version="1.0" encoding="UTF-8"?>\n'
          '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + entries + "\n</urlset>\n")
    write(SITE / "robots.txt", f"User-agent: *\nContent-Signal: ai-train=yes, search=yes, ai-input=yes\nAllow: /\n\nSitemap: {BASE_URL}/sitemap.xml\nAgentmap: {BASE_URL}/.well-known/ai-catalog.json\n")
    write(SITE / "CNAME", BASE_URL.split("://", 1)[1] + "\n")
    print(f"{sum(len(v) for v in docs.values())} docs pages in {len(docs)} languages · {len(urls)} URLs in sitemap.xml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
