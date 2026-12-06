"""Pindai semua halaman PDF: cari piksel gelap yang melewati batas margin.

Dipakai sebagai QA tata letak setelah dokumen dibangun.

    python tools/scan_margins.py deliverable/LAPORAN-MIDTERN-UTS.pdf
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

DPI = 100
# margin A4: kiri 3,0 cm, kanan 2,5 cm -> 11,8 inci? tidak; lebar 21 cm = 8,27 in
LEFT_CM, RIGHT_CM = 3.0, 2.5
PAGE_W_CM = 21.0


def main(pdf: Path) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="scan-"))
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", str(pdf),
                    str(tmp / "p")], check=True)
    pages = sorted(tmp.glob("p-*.png"))
    bad = []
    for pg in pages:
        img = Image.open(pg).convert("L")
        w, h = img.size
        px_per_cm = w / PAGE_W_CM
        left = int(LEFT_CM * px_per_cm) - 6
        right = w - int(RIGHT_CM * px_per_cm) + 6
        px = img.load()
        hit = 0
        for y in range(int(0.05 * h), int(0.95 * h)):
            for x in list(range(0, max(left, 0))) + list(range(min(right, w), w)):
                if px[x, y] < 90:
                    hit += 1
                    break
        if hit > 2:
            bad.append((pg.name, hit))
    print(f"pages {len(pages)} bad {bad}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1
              else "deliverable/LAPORAN-MIDTERN-UTS.pdf"))
