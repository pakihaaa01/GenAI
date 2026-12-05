"""Bangun PDF laporan dari Markdown memakai markdown + headless Chrome (CDP).

Jalankan dari root repo:
    python tools/build_pdf.py
Luaran: deliverable/LAPORAN-PROYEK1.pdf

Chrome dijalankan dengan remote debugging lalu dicetak lewat Page.printToPDF
supaya footer (judul laporan + nomor halaman) bisa disisipkan.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "deliverable", "LAPORAN-PROYEK1.md")
HTML_OUT = os.path.join(ROOT, "deliverable", "_laporan_render.html")
PDF_OUT = os.path.join(ROOT, "deliverable", "LAPORAN-PROYEK1.pdf")

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]

FOOTER = (
    '<div style="width:100%;font-family:Segoe UI,Arial,sans-serif;font-size:8pt;'
    'color:#666;padding:0 18mm;display:flex;justify-content:space-between;">'
    "<span>Laporan Proyek 1 &mdash; Mini DDPM Fashion-MNIST &mdash; Kelompok 2</span>"
    '<span class="pageNumber"></span></div>'
)

CSS = """
body {
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 10.5pt; line-height: 1.55; color: #1a1a1a;
  text-align: justify; hyphens: auto; margin: 0;
}
h1 { font-family: "Segoe UI", Arial, sans-serif; font-size: 19pt; line-height: 1.25;
     margin: 0 0 2mm 0; text-align: left; page-break-after: avoid; }
h2 { font-family: "Segoe UI", Arial, sans-serif; font-size: 14pt; margin: 9mm 0 3mm 0;
     border-bottom: 1.2pt solid #333; padding-bottom: 1.5mm; text-align: left;
     page-break-after: avoid; }
h3 { font-family: "Segoe UI", Arial, sans-serif; font-size: 12pt; margin: 7mm 0 2mm 0;
     text-align: left; page-break-after: avoid; }
h4 { font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; margin: 5mm 0 2mm 0;
     text-align: left; page-break-after: avoid; }
h5, h6 { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt;
     margin: 4mm 0 1.5mm 0; text-align: left; page-break-after: avoid; }
p { margin: 0 0 2.6mm 0; orphans: 2; widows: 2; }
ul, ol { margin: 0 0 2.8mm 0; padding-left: 6mm; }
li { margin-bottom: 1.2mm; }
code { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 9pt;
       background: #f2f2f2; padding: 0.3mm 1mm; border-radius: 1.2mm;
       overflow-wrap: anywhere; word-break: break-word; }
pre { background: #f7f7f7; border: 0.4pt solid #d8d8d8; border-radius: 1.5mm;
      padding: 2.5mm 3mm; overflow-x: auto; white-space: pre-wrap;
      word-break: break-word; }
pre code { background: none; padding: 0; font-size: 8.2pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0 4mm 0;
        font-size: 9.2pt; page-break-inside: avoid; }
th, td { border: 0.4pt solid #bbb; padding: 1.4mm 2mm; vertical-align: top;
         text-align: left; }
th { background: #ececec; font-family: "Segoe UI", Arial, sans-serif; font-size: 9pt; }
td code, th code { font-size: 8.3pt; padding: 0; background: #f2f2f2; }
table code { overflow-wrap: break-word; word-break: normal; }
blockquote { margin: 3mm 0 3mm 4mm; padding-left: 3mm; border-left: 2pt solid #bbb;
             color: #333; font-size: 10pt; }
img { max-width: 100%; height: auto; display: block; margin: 3mm auto 1.5mm auto;
      border: 0.4pt solid #ccc; page-break-inside: avoid; }
hr { border: none; border-top: 0.4pt solid #ccc; margin: 5mm 0; }
strong { font-weight: 600; }
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if os.path.exists(c):
            return c
    raise SystemExit("Chrome tidak ditemukan")


def build_html(md_text: str) -> str:
    base = "file:///" + os.path.join(ROOT, "deliverable").replace("\\", "/") + "/"

    def fix(m):
        alt, src = m.group(1), m.group(2)
        if src.startswith(("http://", "https://", "data:", "file://")):
            return m.group(0)
        return f"![{alt}]({base}{src})"

    md_text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", fix, md_text)
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
        output_format="html",
    )
    return (
        "<!DOCTYPE html><html lang='id'><head><meta charset='utf-8'>"
        "<title>LAPORAN PROYEK 1 - Mini DDPM Fashion-MNIST</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


def cdp_print(html_path: str, pdf_path: str, port: int = 9333) -> None:
    import websocket  # websocket-client

    chrome = find_chrome()
    profile = tempfile.mkdtemp(prefix="chrome-pdf-")
    proc = subprocess.Popen(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={profile}",
            f"--remote-debugging-port={port}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/json/version", timeout=2
                ) as r:
                    ws_url = json.load(r)["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.5)
        if not ws_url:
            raise SystemExit("Chrome remote debugging tidak siap")

        ws = websocket.create_connection(ws_url, timeout=180)
        counter = {"i": 0}

        def send(method, params=None, session=None):
            counter["i"] += 1
            msg = {"id": counter["i"], "method": method, "params": params or {}}
            if session:
                msg["sessionId"] = session
            ws.send(json.dumps(msg))
            while True:
                data = json.loads(ws.recv())
                if data.get("id") == counter["i"]:
                    if "error" in data:
                        raise SystemExit(f"{method}: {data['error']}")
                    return data.get("result", {})

        target = send("Target.createTarget", {"url": "about:blank"})["targetId"]
        session = send(
            "Target.attachToTarget", {"targetId": target, "flatten": True}
        )["sessionId"]
        send("Page.enable", session=session)
        url = "file:///" + html_path.replace("\\", "/")
        send("Page.navigate", {"url": url}, session=session)
        time.sleep(3)

        res = send(
            "Page.printToPDF",
            {
                "printBackground": True,
                "paperWidth": 8.27,
                "paperHeight": 11.69,
                "marginTop": 0.79,
                "marginBottom": 0.79,
                "marginLeft": 0.71,
                "marginRight": 0.71,
                "displayHeaderFooter": True,
                "headerTemplate": "<div></div>",
                "footerTemplate": FOOTER,
                "preferCSSPageSize": False,
            },
            session=session,
        )
        open(pdf_path, "wb").write(base64.b64decode(res["data"]))
        ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> int:
    md_text = open(SRC, encoding="utf-8").read()
    html = build_html(md_text)
    open(HTML_OUT, "w", encoding="utf-8").write(html)
    print(f"HTML  : {HTML_OUT} ({len(html):,} byte)")

    cdp_print(HTML_OUT, PDF_OUT)
    if not os.path.exists(PDF_OUT):
        return 1
    data = open(PDF_OUT, "rb").read()
    pages = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    print(f"PDF   : {PDF_OUT} ({len(data):,} byte, {pages} halaman)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
