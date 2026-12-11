"""MkDocs hooks for klxuyfk.github.io.

What it does
1. <head> additions per page: hreflang alternates (front matter `translation:` = the URL path of
   the other-language version), Open Graph tags, JSON-LD (BlogPosting for posts, WebSite/Person
   for the home page).
2. Writes feed.xml (Atom, per language), llms.txt (per language; the root one links to /ja/llms.txt)
   and robots.txt (English build = site root only).
3. Front-matter checks for posts: `date`, `description` (50-200 chars) are required. A post dated
   after today must carry `draft: true` (the build stops otherwise), and `@VPMDK_RELEASE@` is
   replaced by `extra.vpmdk_release` (SITE_RELEASE=1 builds stop while it is empty).
5. KaTeX is loaded only on pages with formulas; posts and pages with `translation:` get a link to
   the other language under the title; Japanese text is joined across hard line breaks.
4. Deny-list check: if the environment variable SITE_DENYLIST_FILE points to a file of strings
   that must not be published (one per line, case-insensitive), the build FAILS when any built
   file contains one.
   The list is private: keep it outside the repository (local file or CI secret).

Only the standard library and MkDocs are used.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import logging
import os
import re
from xml.sax.saxutils import escape

from mkdocs.exceptions import PluginError

log = logging.getLogger("mkdocs.hooks.site")

_POSTS: list[dict] = []
_PAGES: list[dict] = []


def _abs(config, path: str) -> str:
    """Absolute URL for a site-root-relative path such as '/ja/blog/...'."""
    root = re.match(r"https?://[^/]+", config["site_url"]).group(0)
    return root + (path if path.startswith("/") else "/" + path)


def _date_of(meta) -> _dt.date | None:
    d = meta.get("date")
    if isinstance(d, dict):  # Material allows {created: ..., updated: ...}
        d = d.get("created")
    if isinstance(d, _dt.datetime):
        return d.date()
    if isinstance(d, _dt.date):
        return d
    if isinstance(d, str):
        try:
            return _dt.date.fromisoformat(d[:10])
        except ValueError:
            return None
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _is_post(page) -> bool:
    return page.file.src_uri.startswith("blog/posts/")


_CJK = r"[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]"


def _category_slug_factory(table):
    """Category URLs are ASCII: names listed in extra.category_slugs map to fixed slugs; other names are
    lower-cased and hyphenated. A non-ASCII result stops the build so that a new Japanese category
    gets an explicit English slug."""
    def slugify(name, separator="-"):
        if name in table:
            return table[name]
        slug = re.sub(r"[^a-z0-9]+", separator, name.lower()).strip(separator)
        if not slug or not slug.isascii():
            raise PluginError(f"category {name!r} needs an ASCII slug in extra.category_slugs")
        return slug
    return slugify


def on_config(config, **kwargs):
    table = config["extra"].get("category_slugs") or {}
    for name, plugin in config["plugins"].items():
        if name.endswith("blog") and "categories_slugify" in plugin.config:
            plugin.config["categories_slugify"] = _category_slug_factory(table)
    return config


def _join_cjk_lines(markdown):
    """Japanese pages: join hard-wrapped lines inside a paragraph when the break falls between two CJK
    characters, so browsers do not render a space there. Code blocks, tables, lists, headings and
    front matter are left alone."""
    out, fence = [], False
    for line in markdown.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            out.append(line)
            continue
        if (not fence and out and line.strip() and out[-1].strip()
                and re.search(_CJK + r"$", out[-1])
                and (re.match(r"\s*" + _CJK, line) or re.search(r"[、。，．）」』】！？：；]$", out[-1]))
                and not re.match(r"\s*([-*+|#>]|\d+\.|!\[)", line)
                and not re.match(r"\s*([|#]|!\[)", out[-1])
                and not out[-1].startswith("    ")):
            out[-1] = out[-1].rstrip() + line.strip()
            continue
        out.append(line)
    return "\n".join(out)


def on_pre_build(config, **kwargs):
    _POSTS.clear()
    _PAGES.clear()
    blog = next((p for n, p in config["plugins"].items() if n.endswith("blog")), None)
    if not (blog and blog.config.get("draft")):  # a drafts preview build may contain future posts
        _check_future_posts(config)


def _check_future_posts(config):
    """Stop the build if a post dated after today is not marked `draft: true`."""
    import yaml
    today = _dt.date.fromisoformat(os.environ["SITE_TODAY"]) if os.environ.get("SITE_TODAY") else _dt.date.today()
    posts_dir = os.path.join(config["docs_dir"], "blog", "posts")
    for fn in sorted(os.listdir(posts_dir)) if os.path.isdir(posts_dir) else []:
        if not fn.endswith(".md"):
            continue
        text = open(os.path.join(posts_dir, fn), encoding="utf-8").read()
        m = re.match(r"---\n(.*?)\n---", text, re.S)
        meta = yaml.safe_load(m.group(1)) if m else {}
        d = _date_of(meta or {})
        if d and d > today and not (meta or {}).get("draft"):
            raise PluginError(f"blog/posts/{fn}: dated {d} (after {today}) but not marked draft: true")


def _release_text(config):
    v = str(config["extra"].get("vpmdk_release") or "").strip()
    if v:
        return v
    if os.environ.get("SITE_RELEASE") == "1":
        raise PluginError("extra.vpmdk_release is empty: set the released VPMDK version before publishing")
    # visible marker until the version is fixed
    return "[next release after 0.5.1]" if config["extra"].get("site_lang") == "en" else "［0.5.1 の次の版］"


def on_page_markdown(markdown, page, config, files, **kwargs):
    lang = config["extra"].get("site_lang")
    if "@VPMDK_RELEASE@" in markdown:
        markdown = markdown.replace("@VPMDK_RELEASE@", _release_text(config))
    if lang == "ja":
        markdown = _join_cjk_lines(markdown)
        if page.meta.get("description"):
            page.meta["description"] = re.sub(r"(?<=[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef])\s+(?=[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef])",
                                              "", page.meta["description"])
    tr = page.meta.get("translation")
    if tr and (_is_post(page) or page.file.src_uri == "about.md"):
        label = "日本語版" if lang == "en" else "English version"
        markdown = re.sub(r"^(# .+)$", lambda m: m.group(1) + f"\n\n*[{label}]({tr})*", markdown, count=1, flags=re.M)
    img = page.meta.get("image")
    if img:
        f = files.get_file_from_path(img)
        if f is None:
            raise PluginError(f"{page.file.src_uri}: image {img!r} not found")
        page.meta["_image_url"] = _abs(config, "/" + config["site_url"].split("/", 3)[3] + f.url)
    if _is_post(page):
        desc = page.meta.get("description", "")
        if _date_of(page.meta) is None:
            raise PluginError(f"{page.file.src_uri}: front matter 'date' is required")
        if not (50 <= len(desc) <= 200):
            log.warning("%s: description should be 50-200 characters (now %d)", page.file.src_uri, len(desc))
    return markdown


def on_post_page(output, page, config, **kwargs):
    lang = config["extra"].get("site_lang", "en")
    other = "ja" if lang == "en" else "en"
    url = page.canonical_url
    title = page.meta.get("title") or page.title or config["site_name"]
    desc = page.meta.get("description") or config.get("site_description") or ""
    desc = " ".join(desc.split())
    head = []

    # hreflang
    alts = {lang: url}
    tr = page.meta.get("translation")
    if tr:
        alts[other] = _abs(config, tr)
    elif page.is_homepage:
        alts[other] = _abs(config, "/ja/" if lang == "en" else "/")
    if len(alts) > 1:
        for code, href in sorted(alts.items()):
            head.append(f'<link rel="alternate" hreflang="{code}" href="{html.escape(href)}">')
        head.append(f'<link rel="alternate" hreflang="x-default" href="{html.escape(alts["en"])}">')

    # Open Graph
    og_type = "article" if _is_post(page) else "website"
    head += [
        f'<meta property="og:type" content="{og_type}">',
        f'<meta property="og:title" content="{html.escape(str(title))}">',
        f'<meta property="og:description" content="{html.escape(desc)}">',
        f'<meta property="og:url" content="{html.escape(url)}">',
        f'<meta property="og:locale" content="{"ja_JP" if lang == "ja" else "en_US"}">',
        '<meta name="twitter:card" content="summary">',
    ]
    if page.meta.get("_image_url"):
        head.append(f'<meta property="og:image" content="{html.escape(page.meta["_image_url"])}">')
    if page.url.startswith(("blog/category/", "blog/archive/", "blog/page/")):
        head.append('<meta name="robots" content="noindex,follow">')
    if 'class="arithmatex"' in output:
        k = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/"
        rel = "../" * page.url.count("/")
        head += [f'<link rel="stylesheet" href="{k}katex.min.css">',
                 f'<script defer src="{k}katex.min.js"></script>',
                 f'<script defer src="{k}contrib/auto-render.min.js"></script>',
                 f'<script defer src="{rel}javascripts/katex-init.js"></script>']
    if 'class="contact-mail"' in output:
        rel = "../" * page.url.count("/")
        head.append(f'<script defer src="{rel}javascripts/contact.js"></script>')

    author = config["extra"].get("author", {})
    person = {"@type": "Person", "name": author.get("name", ""),
              "url": _abs(config, "/about/" if lang == "en" else "/ja/about/"),
              "sameAs": [v for k, v in author.items() if k in ("github", "orcid") and v]}
    if _is_post(page):
        d = _date_of(page.meta)
        ld = {"@context": "https://schema.org", "@type": "BlogPosting", "headline": str(title),
              "description": desc, "inLanguage": lang, "datePublished": d.isoformat(),
              "mainEntityOfPage": url, "author": person}
        if config["extra"].get("ai_note_plain"):
            ld["creditText"] = config["extra"]["ai_note_plain"]
        if page.meta.get("_image_url"):
            ld["image"] = page.meta["_image_url"]
        upd = page.meta.get("date", {}).get("updated") if isinstance(page.meta.get("date"), dict) else None
        if upd:
            ld["dateModified"] = str(upd)[:10]
        about = page.meta.get("about_software")
        if about:
            items = []
            for a in about:
                it = {"@type": "SoftwareSourceCode", "name": a["name"], "codeRepository": a["repo"]}
                for k in ("programmingLanguage", "license", "softwareVersion", "url"):
                    if a.get(k):
                        it[k] = a[k]
                items.append(it)
            ld["about"] = items
        head.append('<script type="application/ld+json">' + json.dumps(ld, ensure_ascii=False) + "</script>")
        faq = page.meta.get("faq")
        if faq:
            # FAQPage markup must describe text that is visible on the page: check it is there verbatim.
            shown = _norm(html.unescape(re.sub(r"<[^>]+>", "", output)))
            for item in faq:
                for part in ("q", "a"):
                    if _norm(item[part]) not in shown:
                        raise PluginError(f"{page.file.src_uri}: FAQ {part!r} not shown verbatim: {item[part][:60]}")
            ld_faq = {"@context": "https://schema.org", "@type": "FAQPage", "inLanguage": lang,
                      "mainEntity": [{"@type": "Question", "name": i["q"],
                                      "acceptedAnswer": {"@type": "Answer", "text": i["a"]}} for i in faq]}
            head.append('<script type="application/ld+json">' + json.dumps(ld_faq, ensure_ascii=False) + "</script>")
        _POSTS.append({"title": str(title), "url": url, "date": d, "desc": desc,
                       "updated": str(upd)[:10] if upd else None, "faq": faq or []})
    elif page.is_homepage:
        ld = {"@context": "https://schema.org", "@type": "WebSite", "name": config["site_name"],
              "url": url, "inLanguage": lang, "author": person}
        if config["extra"].get("ai_note_plain"):
            ld["creditText"] = config["extra"]["ai_note_plain"]
        head.append('<script type="application/ld+json">' + json.dumps(ld, ensure_ascii=False) + "</script>")
    if not page.file.src_uri.startswith("blog/") or page.file.src_uri == "blog/index.md":
        _PAGES.append({"title": str(title), "url": url, "desc": desc})

    return output.replace("</head>", "\n".join(head) + "\n</head>", 1)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def on_post_build(config, **kwargs):
    lang = config["extra"].get("site_lang", "en")
    site_dir = config["site_dir"]
    base = config["site_url"]
    posts = sorted(_POSTS, key=lambda p: p["date"], reverse=True)

    # Atom feed
    now = (posts[0]["date"] if posts else _dt.date.today()).isoformat() + "T00:00:00Z"
    ent = []
    for p in posts:
        ent.append(
            "<entry>"
            f"<title>{escape(p['title'])}</title><link href=\"{escape(p['url'])}\"/>"
            f"<id>{escape(p['url'])}</id><updated>{(p['updated'] or p['date'].isoformat())}T00:00:00Z</updated>"
            f"<published>{p['date'].isoformat()}T00:00:00Z</published><summary>{escape(p['desc'])}</summary>"
            "</entry>")
    _write(os.path.join(site_dir, "feed.xml"),
           '<?xml version="1.0" encoding="utf-8"?>\n<feed xmlns="http://www.w3.org/2005/Atom" '
           f'xml:lang="{lang}"><title>{escape(config["site_name"])}</title><link href="{escape(base)}"/>'
           f'<link rel="self" href="{escape(base)}feed.xml"/><id>{escape(base)}</id><updated>{now}</updated>'
           f'<author><name>{escape(config["extra"]["author"]["name"])}</name></author>' + "".join(ent) + "</feed>\n")

    # llms.txt (https://llmstxt.org/ format: H1, blockquote, sections of links)
    lines = [f"# {config['site_name']}", "", f"> {' '.join(config['site_description'].split())}", ""]
    if config["extra"].get("ai_note_plain"):
        lines += [config["extra"]["ai_note_plain"], ""]
    lines += ["## Pages" if lang == "en" else "## ページ", ""]
    lines += [f"- [{p['title']}]({p['url']}): {p['desc']}" for p in _PAGES]
    lines += ["", "## Posts" if lang == "en" else "## 記事", ""]
    for p in posts:
        lines.append(f"- [{p['title']}]({p['url']}) ({p['date'].isoformat()}"
                     + (f", updated {p['updated']}" if p["updated"] and p["updated"] != p["date"].isoformat() else "")
                     + f"): {p['desc']}")
        lines += [f"  - Q: {i['q']} A: {i['a']}" for i in p["faq"]]
    docs = config["extra"].get("docs_sites", {})
    live = bool(config["extra"].get("docs_live"))
    if docs:
        lines += ["", "## Project documentation" if lang == "en" else "## 各プロジェクトの文書", ""]
        for k, v in docs.items():
            if live:
                label = f"{k} documentation" if lang == "en" else f"{k} の文書"
                extra_llms = f": llms.txt at {v}llms.txt" if config["extra"].get("docs_llms") else ""
                lines.append(f"- [{label}]({v}){extra_llms}")
            else:  # the docs site is not published yet: point to the repository README
                label = f"{k} documentation" if lang == "en" else f"{k} の文書"
                lines.append(f"- [{label}](https://github.com/klxuyfk/{k}#readme)")
    if lang == "en":
        lines += ["", "## Optional", "", f"- [日本語版]({base}ja/llms.txt)"]
    else:
        root = re.match(r"https?://[^/]+/", base).group(0)
        lines += ["", "## Optional", "", f"- [English version]({root}llms.txt)"]
    _write(os.path.join(site_dir, "llms.txt"), "\n".join(lines) + "\n")

    if lang == "en":
        extra_maps = "".join(f"Sitemap: {v}sitemap.xml\n" for v in docs.values()) if live else ""
        _write(os.path.join(site_dir, "robots.txt"),
               f"User-agent: *\nAllow: /\nSitemap: {base}sitemap.xml\nSitemap: {base}ja/sitemap.xml\n" + extra_maps)

    _denylist_check(site_dir)


def _denylist_check(site_dir):
    gf = os.environ.get("SITE_DENYLIST_FILE")
    if not gf:
        log.warning("deny-list not configured (set SITE_DENYLIST_FILE); skipped")
        return
    pats = [l.strip().lower() for l in open(gf, encoding="utf-8") if l.strip() and not l.startswith("#")]
    hits = []
    for root, _, fs in os.walk(site_dir):
        for fn in fs:
            if not fn.endswith((".html", ".xml", ".txt", ".json", ".js", ".css")):
                continue
            p = os.path.join(root, fn)
            try:
                s = open(p, encoding="utf-8", errors="ignore").read().lower()
            except OSError:
                continue
            for i, pat in enumerate(pats):
                if pat in s:
                    hits.append((os.path.relpath(p, site_dir), i + 1))
    if hits:
        # Do not print the string itself (CI logs are public); print its line number only.
        raise PluginError("deny-list: string found: " +
                          ", ".join(f"{f} (pattern #{n})" for f, n in hits[:20]))
    log.info("deny-list: no hits")
