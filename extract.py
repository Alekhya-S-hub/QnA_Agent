# src/extraction/extract.py
import fitz #pymupdf
import json
import re
from pathlib import Path


def clean_page_text(text: str) -> str: #regex
    text = re.sub(r'-\n(\w)', r'\1', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'^\s*\d{1,4}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def extract_pdf(pdf_path: str, output_dir: str) -> dict:
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        # sort=True is the fix — forces reading-order text assembly
        raw_text = page.get_text("text", sort=True)
        char_count = len(raw_text.strip())
        image_area = sum(img[2] * img[3] for img in page.get_images())
        page_area = page.rect.width * page.rect.height
        is_image_page = char_count < 100 and image_area > (page_area * 0.5)

        pages.append({
            "page_number": page_num,
            "raw_text": raw_text,
            "cleaned_text": clean_page_text(raw_text) if not is_image_page else "",
            "char_count": char_count,
            "flagged_as_image": is_image_page
        })

    doc.close()

    result = {
        "source_file": Path(pdf_path).name,
        "total_pages": len(pages),
        "flagged_pages": sum(1 for p in pages if p["flagged_as_image"]),
        "pages": pages
    }

    out_path = Path(output_dir)/ (Path(pdf_path).stem + ".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


if __name__ == "__main__":
    import sys
    pdf_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "../../data/extracted"
    result = extract_pdf(pdf_path, output_dir)
    print(f"Pages total    : {result['total_pages']}")
    print(f"Pages flagged  : {result['flagged_pages']}")
    non_empty = sum(1 for p in result['pages'] if p['char_count'] > 0)
    print(f"Pages with text: {non_empty}")
    print(f"Saved to       : {output_dir}/{result['source_file'].replace('.pdf', '.json')}")