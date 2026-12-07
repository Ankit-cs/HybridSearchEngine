"""
Adaptive Native + Multi-Engine OCR PDF Extractor (inspired by PixelRead & Scholar-RAG).
Extracts native text via pypdf (or pymupdf4llm when installed), detects low-text/scanned pages
(< MIN_NATIVE_CHARS_FOR_SKIP_OCR), and runs a graceful OCR fallback chain:
  rapidocr_onnxruntime -> pytesseract -> none
Supports single-page on-demand re-OCR.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MIN_NATIVE_CHARS_FOR_SKIP_OCR = 40


def check_available_ocr_engines() -> List[str]:
    engines: List[str] = []
    try:
        import rapidocr_onnxruntime  # type: ignore  # noqa: F401

        engines.append("rapidocr")
    except Exception:
        pass
    try:
        import pytesseract  # type: ignore  # noqa: F401

        engines.append("tesseract")
    except Exception:
        pass
    return engines


def _run_ocr_on_pil_image(img: Any, preferred: Optional[str] = None) -> Tuple[str, str]:
    order = ["rapidocr", "tesseract"]
    if preferred and preferred in order:
        order = [preferred] + [e for e in order if e != preferred]

    for engine in order:
        if engine == "rapidocr":
            try:
                import numpy as np
                from rapidocr_onnxruntime import RapidOCR  # type: ignore

                ocr = RapidOCR()
                res, _ = ocr(np.asarray(img))
                if res:
                    text = "\n".join(item[1] for item in res if len(item) >= 2).strip()
                    if text:
                        return text, "rapidocr"
            except Exception:
                continue
        elif engine == "tesseract":
            try:
                import pytesseract  # type: ignore

                text = (pytesseract.image_to_string(img) or "").strip()
                if text:
                    return text, "tesseract"
            except Exception:
                continue
    return "", "none"


def _render_pdf_page_image(path: Path, page_num_1based: int) -> Optional[Any]:
    # Try PyMuPDF (fitz) first for crisp 2x rasterization
    try:
        import fitz  # type: ignore
        from PIL import Image
        import io

        doc = fitz.open(str(path))
        if 1 <= page_num_1based <= len(doc):
            page = doc[page_num_1based - 1]
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            return Image.open(io.BytesIO(pix.tobytes("png")))
    except Exception:
        pass

    # Fallback: extract embedded image from pypdf page if present
    try:
        from pypdf import PdfReader
        from PIL import Image
        import io

        reader = PdfReader(str(path))
        if 1 <= page_num_1based <= len(reader.pages):
            page = reader.pages[page_num_1based - 1]
            for img_obj in getattr(page, "images", []):
                return Image.open(io.BytesIO(img_obj.data))
    except Exception:
        pass
    return None


def extract_pdf_pages_adaptive(
    path: Path,
    deep_ocr: bool = False,
    preferred_ocr: Optional[str] = None,
) -> List[Tuple[int, str, str]]:
    """
    Returns list of (page_num, text, extraction_method) where extraction_method
    is 'native', 'ocr', or 'hybrid'.
    """
    pages: List[Tuple[int, str, str]] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        for idx, page in enumerate(reader.pages, start=1):
            native_text = (page.extract_text() or "").strip()
            has_images = bool(getattr(page, "images", []))
            needs_ocr = len(native_text) < MIN_NATIVE_CHARS_FOR_SKIP_OCR or (deep_ocr and has_images)

            if needs_ocr:
                img = _render_pdf_page_image(path, idx)
                if img is not None:
                    ocr_text, engine_used = _run_ocr_on_pil_image(img, preferred=preferred_ocr)
                    if ocr_text:
                        if native_text:
                            combined = f"{native_text}\n\n[OCR:{engine_used}]\n{ocr_text}"
                            pages.append((idx, combined, "hybrid"))
                        else:
                            pages.append((idx, ocr_text, f"ocr:{engine_used}"))
                        continue

            if native_text:
                pages.append((idx, native_text, "native"))
    except Exception:
        pass
    return pages


def reocr_single_pdf_page(
    path: Path,
    page_num: int,
    preferred_ocr: Optional[str] = None,
) -> Dict[str, Any]:
    """On-demand re-OCR for a single PDF page (PixelRead)."""
    img = _render_pdf_page_image(path, page_num)
    if img is None:
        return {"ok": False, "text": "", "engine": "none", "reason": "Could not rasterize page"}
    ocr_text, engine_used = _run_ocr_on_pil_image(img, preferred=preferred_ocr)
    if not ocr_text:
        return {"ok": False, "text": "", "engine": engine_used, "reason": "No OCR text extracted"}
    return {"ok": True, "text": ocr_text, "engine": engine_used}
