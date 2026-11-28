#!/usr/bin/env python3
"""postgres-full.xml (resolved DocBook) -> Markdown units (units.jsonl + md/*.md)."""
import argparse, json, re
from collections import Counter
from pathlib import Path
from lxml import etree

CODE = {"literal", "command", "function", "type", "varname", "option", "parameter",
        "structfield", "structname", "filename", "application", "envar", "token",
        "symbol", "classname", "returnvalue", "systemitem", "userinput",
        "computeroutput", "prompt", "constant", "sgmltag"}
PASS = {"acronym", "productname", "phrase", "abbrev", "citetitle", "glossterm", "firstname",
        "surname", "email", "date", "year", "holder", "publishername", "pubdate", "isbn",
        "edition", "address", "author", "corpauthor", "title", "secondary", "tertiary",
        "lineannotation", "trademark", "symbol", "pagenums", "volumenum", "pubsnumber",
        "confgroup", "conftitle", "confdates", "biblioset", "seealso", "see", "attribution"}
DROP = {"indexterm", "anchor", "co"}
BLOCKS = {"para", "simpara", "itemizedlist", "orderedlist", "variablelist", "programlisting",
          "screen", "synopsis", "cmdsynopsis", "literallayout", "table", "informaltable",
          "note", "tip", "warning", "caution", "important", "example", "informalexample",
          "figure", "mediaobject", "procedure", "substeps", "formalpara", "blockquote",
          "calloutlist", "glosslist", "glossentry", "refnamediv"}
ADMON = {"note", "tip", "warning", "caution", "important"}
SECT = {"sect1", "sect2", "sect3", "sect4", "sect5", "section", "simplesect",
        "refsect1", "refsect2", "refsect3", "refsynopsisdiv"}
SKIP = {"title", "titleabbrev", "subtitle", "indexterm", "refmeta", "bookinfo", "anchor"}
MARK = {"varlistentry", "table", "informaltable", "example", "glossentry", "figure"} | SECT
UNIT = {"sect1", "refentry"}
CONTAINER = {"part", "chapter", "appendix", "preface", "reference", "bibliography"}
TITLED = UNIT | CONTAINER | {"sect2", "sect3"}
PAGE = UNIT | CONTAINER
LABEL = {"chapter": "Chapter", "appendix": "Appendix", "part": "Part", "table": "Table",
         "example": "Example", "figure": "Figure", "sect1": "Section", "sect2": "Section",
         "sect3": "Section", "sect4": "Section", "refsect1": "Section", "refsect2": "Section"}

IDS, REFS, UNHANDLED, UNRESOLVED = {}, [], Counter(), Counter()

def norm(s): return re.sub(r"\s+", " ", s).strip()

def plain(el):
    parts = []
    def rec(e):
        parts.append(e.text or "")
        for c in e:
            if isinstance(c.tag, str) and c.tag != "indexterm":
                rec(c)
            parts.append(c.tail or "")
    rec(el)
    return norm("".join(parts))

def title_of(el):
    t = el.tag
    if t == "refentry":
        n = el.find("refmeta/refentrytitle")
        if n is None: n = el.find("refnamediv/refname")
    elif t == "refsynopsisdiv":
        n = el.find("title")
        return plain(n) if n is not None else "Synopsis"
    else:
        n = el.find("title")
    return plain(n) if n is not None else (el.get("id") or t)

def xref_text(lid):
    e = IDS.get(lid)
    if e is None:
        UNRESOLVED[lid] += 1
        return lid or ""
    if e.get("xreflabel"): return e.get("xreflabel")
    if e.tag == "varlistentry":
        v = e.find("term/varname")
        if v is None: v = e.find("term")
        return plain(v) if v is not None else lid
    ttl = title_of(e)
    return ttl if e.tag == "refentry" else f"{LABEL.get(e.tag, '')} “{ttl}”".strip()

def code_span(s):
    s = norm(s)
    if not s: return ""
    if "`" in s: return f"`` {s} ``"
    return f"`{s}`"

def fence(text, lang=""):
    text = text.strip("\n")
    f = "```"
    while f in text: f += "`"
    return f"{f}{lang}\n{text}\n{f}"

# ---------- inline ----------
def inline(el, code=False):
    out = [el.text or ""]
    for c in el:
        if isinstance(c.tag, str): out.append(inline_el(c, code))
        elif c.tag is etree.Entity: out.append(f"&{c.name};")
        out.append(c.tail or "")
    return "".join(out)

def gloss_see(c):
    ot = c.get("otherterm")
    label = "See also" if c.tag == "glossseealso" else "See"
    return f"{label}: {xref_text(ot)}" if ot else label

def inline_el(c, code=False):
    t = c.tag
    if t in DROP: return ""
    if t == "xref":
        lid = c.get("linkend"); REFS.append(lid)
        txt = xref_text(lid)
        tgt = IDS.get(lid)
        if not code and tgt is not None and tgt.tag == "varlistentry" and tgt.find("term/varname") is not None:
            return code_span(txt)
        return txt
    if t == "optional":
        return "[" + norm(inline(c, code)) + "]"
    if t == "footnoteref":
        fn = IDS.get(c.get("linkend"))
        return f" (footnote: {norm(' '.join(mixed(fn)))})" if fn is not None else ""
    if code: return inline(c, True)
    if t == "returnvalue" and c.xpath("ancestor::entry"):
        return "→ " + code_span(inline(c, True))
    if t in CODE: return code_span(inline(c, True))
    if t == "replaceable": return "*" + norm(inline(c, True)) + "*"
    if t == "emphasis":
        m = "**" if c.get("role") in ("strong", "bold") else "*"
        s = norm(inline(c)); return f"{m}{s}{m}" if s else ""
    if t == "firstterm":
        s = norm(inline(c)); return f"*{s}*" if s else ""
    if t == "quote": return "“" + norm(inline(c)) + "”"
    if t == "ulink":
        txt = norm(inline(c)); url = c.get("url", "")
        return f"[{txt}]({url})" if txt else url
    if t == "link":
        if c.get("linkend"): REFS.append(c.get("linkend"))
        return norm(inline(c)) or xref_text(c.get("linkend"))
    if t == "footnote": return f" (footnote: {norm(' '.join(mixed(c)))})"
    if t == "citerefentry":
        a, b = c.find("refentrytitle"), c.find("manvolnum")
        return code_span(f"{plain(a) if a is not None else ''}({plain(b) if b is not None else ''})")
    if t == "superscript": return "^" + norm(inline(c))
    if t == "keycombo": return code_span("+".join(plain(k) for k in c if isinstance(k.tag, str)))
    if t == "keycap": return code_span(plain(c))
    if t in ("glosssee", "glossseealso"): return gloss_see(c)
    if t == "simplelist": return ", ".join(norm(inline(m)) for m in c.findall("member"))
    if t not in PASS: UNHANDLED[t] += 1
    return inline(c)

# ---------- block ----------
def is_block(c):
    t = c.tag
    if not isinstance(t, str): return False
    if t == "simplelist": return c.get("type") != "inline"
    return t in BLOCKS

def mixed(el):
    out, buf = [], []
    def flush():
        s = norm("".join(buf))
        if s: out.append(s)
        buf.clear()
    buf.append(el.text or "")
    for c in el:
        if isinstance(c.tag, str) and c.tag in ("title", "titleabbrev"):
            pass
        elif is_block(c):
            flush(); out.extend(block(c))
        elif isinstance(c.tag, str):
            buf.append(inline_el(c))
        elif c.tag is etree.Entity:
            buf.append(f"&{c.name};")
        buf.append(c.tail or "")
    flush()
    return out

def bullets(items, ordered):
    lines = []
    for i, it in enumerate(items, 1):
        m = f"{i}. " if ordered else "- "
        first, *rest = it.split("\n")
        lines.append(m + first)
        lines += [(" " * len(m) + l if l else "") for l in rest]
    return "\n".join(lines)

def cmdsyn(el):
    def body(e):
        s = e.text or ""
        for c in e: s += rec(c) + (c.tail or "")
        return s
    def rec(e):
        t = e.tag
        if not isinstance(t, str): return ""
        if t == "sbr": return "\x00"
        if t in ("arg", "group"):
            if t == "group":
                inner = " | ".join(x for x in (norm(rec(c)) for c in e) if x)
            else:
                inner = norm(body(e))
            ch = e.get("choice", "opt")
            if ch == "opt": inner = f"[{inner}]"
            elif ch == "req": inner = "{" + inner + "}"
            if e.get("rep") == "repeat": inner += "..."
            return f" {inner} "
        return body(e)
    return re.sub(r" ?\x00 ?", "\n", norm(body(el)))

def table_md(el):
    t = el.find("title")
    cap = [f"**Table: {plain(t)}**"] if t is not None else []
    tg = el.find("tgroup")
    if tg is None: return cap
    cols = int(tg.get("cols", "1"))
    if cols == 1:  # function tables: one cell per entry, several paragraphs
        items = ["\n\n".join(mixed(e)) for r in (tg.find("tbody") if tg.find("tbody") is not None else [])
                 for e in r.findall("entry")]
        items = [i for i in items if i.strip()]
        return cap + ([bullets(items, False)] if items else [])
    colnames = {cs.get("colname"): i for i, cs in enumerate(tg.findall("colspec")) if cs.get("colname")}
    spans = {s.get("spanname"): (s.get("namest"), s.get("nameend")) for s in tg.findall("spanspec")}

    def cell(e):
        txt = "<br>".join(b.replace("\n", " ") for b in mixed(e))
        return norm(txt).replace("|", "\\|")

    def grid(sec):
        rows, pend = [], {}
        if sec is None: return rows
        for row in sec.findall("row"):
            r = [None] * cols
            for c, (n, txt) in list(pend.items()):
                r[c] = txt
                if n <= 1: del pend[c]
                else: pend[c] = (n - 1, txt)
            col = 0
            for e in row.findall("entry"):
                while col < cols and r[col] is not None: col += 1
                ns, ne = e.get("namest"), e.get("nameend")
                sp = spans.get(e.get("spanname"))
                if sp: ns, ne = sp
                start = colnames.get(ns, col) if ns else col
                end = colnames.get(ne, start) if ne else start
                if start >= cols: break
                txt = cell(e)
                m = int(e.get("morerows", "0"))
                for c in range(start, min(end, cols - 1) + 1):
                    r[c] = txt if c == start else ""
                    if m: pend[c] = (m, txt if c == start else "")
                col = end + 1
            rows.append([x or "" for x in r])
        return rows

    head, body = grid(tg.find("thead")), grid(tg.find("tbody"))
    header = head[0] if head else [""] * cols
    rows = head[1:] + body
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * cols]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return cap + ["\n".join(lines)]

def block(el):
    t = el.tag
    if not isinstance(t, str) or t in SKIP: return []
    mk = [f"<!-- id:{el.get('id')} -->"] if el.get("id") and t in MARK else []
    return mk + _block(el, t)

def _block(el, t):
    if t in ("para", "simpara"): return mixed(el)
    if t in ("programlisting", "screen", "synopsis", "literallayout"):
        lang = (el.get("language") or "").lower() if t == "programlisting" else ""
        return [fence(inline(el, True), lang)]
    if t == "cmdsynopsis": return [fence(cmdsyn(el))]
    if t in ("itemizedlist", "orderedlist", "procedure", "substeps"):
        items = ["\n\n".join(mixed(li)) for li in el if isinstance(li.tag, str) and li.tag in ("listitem", "step")]
        return [bullets(items, t != "itemizedlist")] if items else []
    if t == "variablelist":
        items = []
        for ve in el.findall("varlistentry"):
            mk = f"<!-- id:{ve.get('id')} -->" if ve.get("id") else ""
            terms = ", ".join(f"**{norm(inline(tm))}**" for tm in ve.findall("term"))
            li = ve.find("listitem")
            body = "\n\n".join(mixed(li)) if li is not None else ""
            items.append(mk + terms + ("\n\n" + body if body else ""))
        return [bullets(items, False)] if items else []
    if t in ADMON:
        ti = el.find("title")
        label = plain(ti) if ti is not None else t.capitalize()
        text = f"**{label}:** " + "\n\n".join(mixed(el))
        return ["\n".join("> " + l if l else ">" for l in text.split("\n"))]
    if t in ("example", "informalexample"):
        ti = el.find("title")
        return ([f"**Example: {plain(ti)}**"] if ti is not None else []) + mixed(el)
    if t == "figure":
        ti = el.find("title"); return [f"*[Figure: {plain(ti) if ti is not None else ''}]*"]
    if t == "mediaobject": return []
    if t == "formalpara":
        ti = el.find("title"); bl = mixed(el)
        if ti is not None and bl: bl[0] = f"**{plain(ti)}.** " + bl[0]
        return bl
    if t == "blockquote":
        text = "\n\n".join(mixed(el))
        return ["\n".join("> " + l if l else ">" for l in text.split("\n"))]
    if t == "simplelist":
        return [bullets([norm(inline(m)) for m in el.findall("member")], False)]
    if t in ("table", "informaltable"): return table_md(el)
    if t == "refnamediv":
        names = ", ".join(plain(n) for n in el.findall("refname"))
        p = el.find("refpurpose")
        return [f"**{names}** — {plain(p)}" if p is not None else f"**{names}**"]
    if t == "glossentry":
        gt, ac, gd = el.find("glossterm"), el.find("acronym"), el.find("glossdef")
        head = f"**{norm(inline(gt)) if gt is not None else ''}**" + (f" ({plain(ac)})" if ac is not None else "")
        body = "\n\n".join(mixed(gd)) if gd is not None else ""
        see = " ".join(gloss_see(c) for c in el if isinstance(c.tag, str) and c.tag in ("glosssee", "glossseealso"))
        return ["\n\n".join(x for x in (head, body, see) if x)]
    UNHANDLED[t] += 1
    return mixed(el)

def sect(el, level):
    out = [f"<!-- id:{el.get('id')} -->"] if el.get("id") else []
    out.append("#" * min(level, 6) + " " + title_of(el))
    return out + section_blocks(el, level + 1)

def refentry_pointer(c):
    n = c.find("refnamediv/refname")
    p = c.find("refnamediv/refpurpose")
    name = plain(n) if n is not None else (c.get("id") or "")
    return f"- **{name}**" + (f" — {plain(p)}" if p is not None else "")

def section_blocks(el, level):
    out, children = [], []
    for c in el:
        if not isinstance(c.tag, str) or c.tag in SKIP: continue
        if c.tag == "refentry":
            children.append(refentry_pointer(c))
            continue
        out += sect(c, level) if c.tag in SECT else block(c)
    if children:
        out.append("\n".join(children))
    return out

def intro_blocks(el):
    out = []
    for c in el:
        if not isinstance(c.tag, str) or c.tag in SKIP or c.tag in UNIT or c.tag in CONTAINER: continue
        out += section_blocks(c, 2) if c.tag == "partintro" else (sect(c, 2) if c.tag in SECT else block(c))
    return out

APPX = {"contrib": "contrib", "contrib-prog": "contrib", "features": "sql_conformance",
        "datetime-appendix": "datetime", "appendix-obsolete": "obsolete"}
PARTS = {"tutorial": "tutorial", "sql": "sql_language", "admin": "admin",
         "client-interfaces": "client_interface", "server-programming": "server_programming",
         "internals": "internals", "preface": "intro"}

def classify(uid, anc_ids):
    chain = anc_ids + [uid]
    top, sub = chain[0], (chain[1] if len(chain) > 1 else None)
    if any(i == "release" or i.startswith("release-") for i in chain): return "release_notes"
    if top == "biblio": return "bibliography"
    if top == "reference":
        if sub is None: return "intro"
        return {"sql-commands": "sql_command", "reference-client": "client_app",
                "reference-server": "server_app"}.get(sub, "reference_other")
    if top == "appendixes": return APPX.get(sub, "appendix_misc")
    return PARTS.get(top, "guide")

# ---------- units ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml"); ap.add_argument("outdir")
    ap.add_argument("--major", default="18"); ap.add_argument("--version", default="18.6")
    a = ap.parse_args()
    parser = etree.XMLParser(load_dtd=False, no_network=True, resolve_entities=False, huge_tree=True)
    root = etree.parse(a.xml, parser).getroot()
    IDS.update({e.get("id"): e for e in root.iter(etree.Element) if e.get("id")})
    base = f"https://www.postgresql.org/docs/{a.major}"
    out = Path(a.outdir); (out / "md").mkdir(parents=True, exist_ok=True)
    stats, n_chars, seen = Counter(), 0, set()

    with open(out / "units.jsonl", "w", encoding="utf-8") as fh:
        for el in root.iter(*(UNIT | CONTAINER)):
            uid = el.get("id")
            if not uid or uid in seen: continue
            REFS.clear()
            body = intro_blocks(el) if el.tag in CONTAINER else section_blocks(el, 2)
            if not any(b.strip() and not b.startswith("<!--") for b in body): continue
            seen.add(uid)
            md = "\n\n".join([f"<!-- id:{uid} -->", f"# {title_of(el)}"] + body) + "\n"
            anc = [x for x in el.iterancestors() if isinstance(x.tag, str) and x.tag in TITLED]
            anc.reverse()
            etype = el.tag if el.tag in UNIT else f"{el.tag}_intro"
            is_rel = any(i == "release" or i.startswith("release-") for i in [uid] + [x.get("id", "") for x in anc])
            rec = {
                "id": uid, "page_id": uid, "url": f"{base}/{uid}.html", "doc_version": a.version,
                "element_type": etype, "title": title_of(el),
                "breadcrumb": " > ".join([title_of(x) for x in anc] + [title_of(el)]),
                "parent_id": anc[-1].get("id") if anc else None,
                "ancestor_ids": [x.get("id") for x in anc],
                "doc_type": classify(uid, [x.get("id") or "" for x in anc]),
                "command_names": [plain(n) for n in el.findall("refnamediv/refname")] if el.tag == "refentry" else [],
                "xrefs": sorted({r for r in REFS if r}), "n_chars": len(md), "markdown": md,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (out / "md" / f"{uid}.md").write_text(md, encoding="utf-8")
            stats[etype] += 1; n_chars += len(md)

    print("units by type:", dict(stats), "| total chars:", n_chars)
    print("unhandled tags (fell back to passthrough):", dict(UNHANDLED.most_common(30)))
    print("unresolved linkends:", len(UNRESOLVED), list(UNRESOLVED)[:10])

if __name__ == "__main__":
    main()