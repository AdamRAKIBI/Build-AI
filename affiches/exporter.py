"""
Régénère les PDF A3 à partir des fichiers HTML de ce dossier (Edge requis).

    python affiches/exporter.py

Si PyMuPDF est installé, un aperçu PNG est aussi produit.
"""

import subprocess
import tempfile
import time
from pathlib import Path

ICI = Path(__file__).resolve().parent
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

for nom in ("architecture", "marketing"):
    source = ICI / f"{nom}.html"
    pdf = ICI / f"affiche_{nom}_A3.pdf"
    pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profil:
        subprocess.run(
            [str(EDGE), "--headless=new", "--disable-gpu", f"--user-data-dir={profil}",
             "--no-pdf-header-footer", f"--print-to-pdf={pdf}", source.as_uri()],
            check=True, timeout=90, capture_output=True,
        )
        # Sous Windows, Edge peut rendre la main avant d'avoir fini d'écrire.
        taille = -1
        for _ in range(120):
            time.sleep(0.5)
            if pdf.exists() and pdf.stat().st_size == taille and taille > 0:
                break
            taille = pdf.stat().st_size if pdf.exists() else -1
        else:
            raise SystemExit(f"Edge n'a pas produit {pdf.name}")
    print("PDF :", pdf.name)

    try:
        import fitz
    except ImportError:
        continue
    with fitz.open(pdf) as doc:
        page = doc[0]
        mm = 25.4 / 72
        print(f"  pages : {doc.page_count}, format : {page.rect.width * mm:.0f} x {page.rect.height * mm:.0f} mm")
        page.get_pixmap(dpi=130).save(ICI / f"apercu_{nom}.png")
