"""Download the battery papers (CC BY, full text from Europe PMC) as markdown into data/battery/."""
import os
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"
OUT = Path(os.getenv("DATA_DIR", "data")) / "battery"
PAPERS = ["PMC8611023", "PMC10337899", "PMC11410937", "PMC8050090", "PMC10516836", "PMC7547674",
          "PMC10462619", "PMC5503358", "PMC8789978", "PMC6060179", "PMC10853073", "PMC5595856"]
SKIP = {"xref-group", "tex-math", "object-id", "graphic", "media", "supplementary-material"}


def text(el) -> str:
    """All text of an element, without citation numbers and LaTeX copies of formulas."""
    if el.tag in SKIP or (el.tag == "xref" and el.get("ref-type") == "bibr"):
        return ""
    return (el.text or "") + "".join(text(c) + (c.tail or "") for c in el)


def clean(el) -> str:
    t = re.sub(r"\s*[(\[][\s,;–-]*[)\]]", "", text(el))   # brackets left empty by removed citations
    return re.sub(r"\s+", " ", t).strip()


def walk(el, out: list[str]):
    for child in el:
        if child.tag == "title":
            out.append("## " + clean(child))
        elif child.tag == "p":
            out.append(clean(child))
        elif child.tag == "tr":
            out.append(" | ".join(clean(c) for c in child))
        elif child.tag not in SKIP:
            walk(child, out)


def to_markdown(xml: bytes) -> str:
    root = ET.fromstring(xml)
    meta = root.find(".//article-meta")
    out = ["# " + clean(meta.find(".//article-title"))]
    for part in (meta.find("abstract"), root.find("body")):
        if part is not None:
            walk(part, out)
    return "\n\n".join(p for p in out if p.strip("# "))


def download(pmcid: str) -> bytes:
    for wait in (5, 15, 30, None):
        try:
            with urllib.request.urlopen(URL.format(pmcid), timeout=60) as r:
                return r.read()
        except urllib.error.URLError:   # the server sometimes answers 500
            if wait is None:
                raise
            time.sleep(wait)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for pmcid in PAPERS:
        path = OUT / f"{pmcid}.md"
        if not path.exists():
            path.write_text(to_markdown(download(pmcid)), encoding="utf-8")
            time.sleep(1)
        body = path.read_text(encoding="utf-8")
        print(f"{pmcid}  {len(body.split()):>6} words  {body.splitlines()[0][2:90]}")


if __name__ == "__main__":
    main()
