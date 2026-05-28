"""
Step 2 — Section detection and JSON schema builder
Supports three document types detected automatically:

  CSI   — Construction Specifications Institute (MasterFormat)
  FDOT  — Florida DOT Standard Specifications
  JEA   — JEA Water & Wastewater Standards

New in this version:
  - Cross-reference extraction per clause (Option B)
  - Cross-references resolved against the built index after parsing
  - Resolved reference text included in clause for LLM context

Install:
    pip install spacy nltk
    python -m spacy download en_core_web_sm
    python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
"""

import json
import re
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from collections import Counter
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz

# ── NLP setup ─────────────────────────────────────────────────────────────────

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except (ImportError, OSError):
    SPACY_AVAILABLE = False

try:
    import nltk
    from nltk.tokenize import sent_tokenize
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
    try:
        STOPWORDS = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt',     quiet=True)
        nltk.download('punkt_tab', quiet=True)
        STOPWORDS = set(stopwords.words('english'))
except ImportError:
    NLTK_AVAILABLE = False
    STOPWORDS      = set()


# ── Shared patterns ───────────────────────────────────────────────────────────

SUBMITTAL_KEYWORDS = re.compile(
    r'\b(ACTION SUBMITTALS|INFORMATIONAL SUBMITTALS|CLOSEOUT SUBMITTALS|'
    r'SHOP DRAWING SUBMITTALS|AS-BUILT SUBMITTALS|QUALITY ASSURANCE SUBMITTALS|'
    r'SUBMITTAL REQUIREMENTS|SUBMITTAL SCHEDULE|FORM OF SUBMITTALS|'
    r'RECORD DOCUMENT SUBMITTALS|SUBMITTALS|SUBMITTAL)\b',
    re.IGNORECASE
)

OBLIGATION_PATTERNS = {
    "shall":       re.compile(r'\bshall\b',        re.IGNORECASE),
    "must":        re.compile(r'\bmust\b',          re.IGNORECASE),
    "may":         re.compile(r'\bmay\b',           re.IGNORECASE),
    "if_required": re.compile(r'\bif\s+required\b', re.IGNORECASE),
    "will":        re.compile(r'\bwill\b',          re.IGNORECASE),
}

SUBMITTAL_TYPE_PATTERNS = [
    ("shop_drawing",      re.compile(r'\bshop\s+drawing',                        re.IGNORECASE)),
    ("product_data",      re.compile(r'\bproduct\s+data',                        re.IGNORECASE)),
    ("samples",           re.compile(r'\bsamples?\b',                            re.IGNORECASE)),
    ("test_report",       re.compile(r'\btest\s+report',                         re.IGNORECASE)),
    ("certificate",       re.compile(r'\bcertificat',                            re.IGNORECASE)),
    ("warranty",          re.compile(r'\bwarrant',                               re.IGNORECASE)),
    ("schedule",          re.compile(r'\bschedule\b',                            re.IGNORECASE)),
    ("photographs",       re.compile(r'\bphotograph',                            re.IGNORECASE)),
    ("closeout",          re.compile(r'\bcloseout\b',                            re.IGNORECASE)),
    ("as_built",          re.compile(r'\bas.built',                              re.IGNORECASE)),
    ("operations_manual", re.compile(r'\boperation.*manual|maintenance.*manual', re.IGNORECASE)),
    ("inspection_report", re.compile(r'\binspection\s+report',                   re.IGNORECASE)),
]

ROLE_PATTERNS = {
    "contractor":    re.compile(r'\bcontractor\b',    re.IGNORECASE),
    "engineer":      re.compile(r'\bengineer\b',      re.IGNORECASE),
    "owner":         re.compile(r'\bowner\b',         re.IGNORECASE),
    "architect":     re.compile(r'\barchitect\b',     re.IGNORECASE),
    "subcontractor": re.compile(r'\bsubcontractor\b', re.IGNORECASE),
}

CONDITION_TRIGGERS = re.compile(
    r'\b(if|when|where|unless|prior to|before|after|upon|in the event|'
    r'as required|as directed|as needed|where applicable)\b',
    re.IGNORECASE
)

TIME_PATTERN = re.compile(
    r'(\d+)\s*(days?|weeks?|months?|hours?|calendar days?|working days?)',
    re.IGNORECASE
)

DOTTED_LEADER = re.compile(r'\.{4,}')

FOOTER_PATTERN = re.compile(
    r'(Page\s+\d+\s+of\s+\d+|Return to Table|Updated-|Approved by:|'
    r'END\s+OF\s+SECTION|^\s*\d{5,}-\d+\s*$)',
    re.MULTILINE | re.IGNORECASE
)


# ── Cross-reference patterns ──────────────────────────────────────────────────

# Trigger phrases that precede a reference number
_REF_TRIGGERS = re.compile(
    r'\b(in accordance with|per|as specified in|see|refer to|reference|'
    r'provisions of|per requirements of|described in|specified in|'
    r'per Section|see Section|per Article|outlined in|defined in)\b',
    re.IGNORECASE
)

# Skip range expressions — "Sections X through Y" are not useful refs
_REF_RANGE = re.compile(r'\bthrough\b', re.IGNORECASE)

# Per doc type — each pattern captures the reference number
_REF_PATTERNS: Dict[str, List[re.Pattern]] = {
    "CSI": [
        re.compile(r'Section\s+(\d{2}\s+\d{2}\s+\d{2})', re.IGNORECASE),
        re.compile(r'Section\s+(\d{5,6})',                re.IGNORECASE),
    ],
    "FDOT": [
        re.compile(r'Section\s+(\d{1,5})',                re.IGNORECASE),
        re.compile(r'\b(\d+-\d+(?:\.\d+)*)\b'),
    ],
    "JEA": [
        re.compile(r'Section\s+([IVX]+)',                 re.IGNORECASE),
        re.compile(r'\b(?:Section\s+)?(\d{3})(?!\d)',     re.IGNORECASE),
        re.compile(r'\b([IVX]+\.\d+(?:\.\d+)*)\b'),
    ],
    "GENERIC": [
        re.compile(r'Section\s+(\d{2}\s+\d{2}\s+\d{2})', re.IGNORECASE),
        re.compile(r'Section\s+(\d{1,6})',                re.IGNORECASE),
    ],
}


# ═══════════════════════════════════════════════════════════════════════════════
# DOCUMENT TYPE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

_CSI_DETECT  = re.compile(r'SECTION\s+(?:\d{2}\s+\d{2}\s+\d{2}|\d{6})',re.IGNORECASE)
_JEA_DETECT  = re.compile(r'^\s*SECTION\s+[IVX]+\s*[–\-]', re.MULTILINE)
_FDOT_DETECT = re.compile(r'^\s*SECTION\s+\d+\s*$', re.MULTILINE)
_FDOT_DIV    = re.compile(r'^DIVISION\s+[IVX]+', re.IGNORECASE)


def detect_doc_type(pdf_path: str, check_pages: int = 50) -> str:
    """
    Auto-detect document type: 'CSI', 'FDOT', 'JEA', or 'GENERIC'
    Uses text patterns and font signals.
    """
    doc  = fitz.open(pdf_path)
    text = ''
    fdot_font_hits = 0

    for i in range(min(check_pages, len(doc))):
        page      = doc[i]
        page_text = page.get_text('text', sort=True)
        text     += page_text

        blocks = page.get_text('dict', sort=True)['blocks']
        for block in blocks:
            for line in block.get('lines', []):
                for span in line.get('spans', []):
                    t    = span['text'].strip()
                    size = round(span['size'], 1)
                    bold = 'bold' in span.get('font', '').lower()
                    if size == 14.0 and not bold and _FDOT_DIV.match(t):
                        fdot_font_hits += 1

    doc.close()

    csi_hits  = len(_CSI_DETECT.findall(text))
    jea_hits  = len(_JEA_DETECT.findall(text))
    fdot_hits = len(_FDOT_DETECT.findall(text))

    if csi_hits >= 3:
        return 'CSI'
    if jea_hits >= 2:
        return 'JEA'
    if fdot_font_hits >= 1 or fdot_hits >= 2:
        return 'FDOT'
    return 'GENERIC'


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED NLP METADATA HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _body_size(pdf_path: str, check_pages: int = 30) -> float:
    """Detect body text font size excluding footers."""
    doc   = fitz.open(pdf_path)
    sizes = []
    for i in range(min(check_pages, len(doc))):
        blocks = doc[i].get_text('dict', sort=True)['blocks']
        for block in blocks:
            for line in block.get('lines', []):
                for span in line.get('spans', []):
                    t = span['text'].strip()
                    if t and not FOOTER_PATTERN.search(t):
                        sizes.append(round(span['size'], 1))
    doc.close()
    if not sizes:
        return 12.0
    return Counter(sizes).most_common(1)[0][0]


def detect_obligation(text: str) -> Optional[str]:
    for key in ["shall", "must", "if_required", "will", "may"]:
        if OBLIGATION_PATTERNS[key].search(text):
            return key
    return None


def detect_submittal_types(text: str) -> List[str]:
    return [name for name, p in SUBMITTAL_TYPE_PATTERNS if p.search(text)]


def detect_roles(text: str) -> List[str]:
    return [role for role, p in ROLE_PATTERNS.items() if p.search(text)]


def detect_conditions(text: str) -> List[str]:
    if NLTK_AVAILABLE:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
    else:
        sentences = [s.strip() for s in text.split('.') if s.strip()]
    out = []
    for s in sentences:
        if CONDITION_TRIGGERS.search(s) and len(s.strip()) > 20:
            out.append(s.strip()[:150])
    return out[:3]


def detect_timeframes(text: str) -> List[str]:
    return [f"{n} {u}" for n, u in TIME_PATTERN.findall(text)]


def extract_key_phrases(text: str) -> List[str]:
    if SPACY_AVAILABLE and text.strip():
        doc  = nlp(text[:1000])
        seen = set()
        out  = []
        for chunk in doc.noun_chunks:
            t = chunk.text.lower().strip()
            if t not in seen and len(t) > 3 and any(
                w not in STOPWORDS and len(w) > 2 for w in t.split()
            ):
                seen.add(t)
                out.append(t)
        return out[:10]
    pattern = re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b')
    seen, out = set(), []
    for m in pattern.findall(text[:1000]):
        ml = m.lower()
        if ml not in seen and ml not in STOPWORDS:
            seen.add(ml)
            out.append(ml)
    return out[:10]


def extract_action_verbs(text: str) -> List[str]:
    if SPACY_AVAILABLE and text.strip():
        doc  = nlp(text[:500])
        seen = set()
        out  = []
        for token in doc:
            if (token.pos_ == "VERB" and token.lemma_ not in STOPWORDS
                    and len(token.lemma_) > 2 and token.lemma_.isalpha()
                    and token.lemma_ not in seen):
                seen.add(token.lemma_)
                out.append(token.lemma_)
        return out[:5]
    verbs = ["submit","provide","install","furnish","prepare","deliver",
             "review","approve","inspect","verify","coordinate","obtain",
             "maintain","complete","notify","document","record","test",
             "ensure","comply","perform","execute","schedule","report"]
    tl = text.lower()
    return [v for v in verbs if re.search(rf'\b{v}\b', tl)]


def summarize_clause(text: str, max_sentences: int = 2) -> str:
    if not text.strip():
        return ""
    if NLTK_AVAILABLE:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
    else:
        sentences = [s.strip() for s in text.split('.') if s.strip()]
    if len(sentences) <= max_sentences:
        return text.strip()

    def score(s):
        words = re.findall(r'\b[a-zA-Z]{3,}\b', s.lower())
        return len([w for w in words if w not in STOPWORDS])

    scored      = sorted(enumerate(sentences), key=lambda x: score(x[1]), reverse=True)
    top_indices = sorted(i for i, _ in scored[:max_sentences])
    return ' '.join(sentences[i] for i in top_indices).strip()


def extract_cross_references(text: str, doc_type: str) -> List[str]:
    """
    Extract cross-references from clause body text.
    Only extracts references that appear near a trigger phrase
    ('in accordance with', 'see', 'refer to', etc.) to reduce
    false positives from numbers in body text.

    Returns deduplicated list of reference strings.
    e.g. ["2-8.1", "01 33 23", "334"]
    """
    refs     = []
    patterns = _REF_PATTERNS.get(doc_type, _REF_PATTERNS["GENERIC"])
    sentences = re.split(r'[.;]\s+', text)

    for sentence in sentences:
        # Skip range expressions — "Sections X through Y"
        if _REF_RANGE.search(sentence):
            continue
        # Only extract from sentences with a trigger phrase
        if not _REF_TRIGGERS.search(sentence):
            continue

        for pattern in patterns:
            for m in pattern.finditer(sentence):
                ref = m.group(1).strip().rstrip('.')
                # Normalize CSI spaced format
                digits = ref.replace(' ', '')
                if digits.isdigit() and len(digits) == 6:
                    ref = f"{digits[0:2]} {digits[2:4]} {digits[4:6]}"
                if ref and ref not in refs:
                    refs.append(ref)

    return refs


def resolve_references(refs: List[str],
                       all_sections: List[Dict],
                       doc_type: str) -> List[Dict]:
    """
    For each extracted reference, look it up in the section index
    and return the matching section/clause summary.

    Returns list of resolution dicts:
      {
        "ref":            "2-8.1",
        "found":          True,
        "section_number": "SECTION 2",
        "section_name":   "PROPOSAL REQUIREMENTS",
        "clause_heading": "2-8.1 Proposal Guaranty:",
        "clause_summary": "The Proposal Guaranty shall be..."
      }
    """
    if not refs:
        return []

    # Build fast lookup: section number → section
    section_by_num = {s["section_number"]: s for s in all_sections}

    # Flatten all clauses with parent section reference
    all_clauses: List[Tuple[Dict, Dict]] = []
    for sec in all_sections:
        for clause in sec.get("clauses", []):
            all_clauses.append((sec, clause))
        for spec in sec.get("specs", []):
            for clause in spec.get("clauses", []):
                all_clauses.append((sec, clause))

    resolved = []

    for ref in refs:
        result = {"ref": ref, "found": False,
                  "section_number": None, "section_name": None,
                  "clause_heading": None, "clause_summary": None}

        # Normalize for lookup
        digits     = ref.replace(' ', '')
        normalized = ref
        if digits.isdigit() and len(digits) == 6:
            normalized = f"{digits[0:2]} {digits[2:4]} {digits[4:6]}"

        # Try section-level match
        target_sec = (
            section_by_num.get(normalized) or
            section_by_num.get(f"SECTION {ref}") or
            section_by_num.get(ref.upper())
        )

        if target_sec:
            result.update({
                "found":          True,
                "section_number": target_sec["section_number"],
                "section_name":   target_sec["section_name"],
                "clause_heading": None,
                "clause_summary": target_sec.get("text", "")[:300],
            })
            resolved.append(result)
            continue

        # Try clause-level match — heading starts with the ref number
        for sec, clause in all_clauses:
            heading = clause.get("heading", "")
            if re.match(rf'^{re.escape(ref)}\b', heading):
                result.update({
                    "found":          True,
                    "section_number": sec["section_number"],
                    "section_name":   sec["section_name"],
                    "clause_heading": heading,
                    "clause_summary": (
                        clause.get("summary") or
                        clause.get("text", "")[:200]
                    ),
                })
                break

        resolved.append(result)

    return resolved


def build_clause_metadata(heading: str, body: str,
                          start_page: int,
                          doc_type: str = "CSI") -> Dict:
    """
    Build NLP-enriched metadata for a single clause.
    All extraction is deterministic — no LLM.

    cross_references: extracted at index time from trigger phrases
    resolved_references: populated in a post-processing pass after
                         all sections are indexed
    """
    return {
        "heading":              heading,
        "text":                 body,
        "summary":              summarize_clause(body),
        "obligation":           detect_obligation(body),
        "submittal_types":      detect_submittal_types(body),
        "roles":                detect_roles(body),
        "conditions":           detect_conditions(body),
        "timeframes":           detect_timeframes(body),
        "key_phrases":          extract_key_phrases(body),
        "action_verbs":         extract_action_verbs(body),
        "cross_references":     extract_cross_references(body, doc_type),
        "resolved_references":  [],   # filled in post-processing pass
        "start_page":           start_page,
    }


def aggregate_metadata(clauses: List[Dict]) -> Dict:
    """Aggregate clause-level metadata to section level."""
    return {
        "submittal_types": list({t for c in clauses for t in c.get("submittal_types", [])}),
        "roles":           list({r for c in clauses for r in c.get("roles", [])}),
        "obligations":     list({c["obligation"] for c in clauses if c.get("obligation")}),
        "action_verbs":    list({v for c in clauses for v in c.get("action_verbs", [])}),
        "has_conditions":  any(c.get("conditions") for c in clauses),
        "timeframes":      [t for c in clauses for t in c.get("timeframes", [])],
    }


def clean_text(text: str) -> str:
    """Remove dotted leaders and footer artifacts."""
    lines = []
    for line in text.split('\n'):
        if DOTTED_LEADER.search(line):
            continue
        if FOOTER_PATTERN.search(line):
            continue
        lines.append(line)
    return '\n'.join(lines)


def extract_parts(section_text: str) -> List[str]:
    """Extract PART headings (CSI)."""
    _PART = re.compile(r'^(PART\s+\d+\s*[-–—]?\s*.*)$', re.MULTILINE | re.IGNORECASE)
    return [m.group(1).strip() for m in _PART.finditer(section_text)]


# ═══════════════════════════════════════════════════════════════════════════════
# CSI PARSER
# ═══════════════════════════════════════════════════════════════════════════════

_CSI_HEADER     = re.compile(
    r'^\s*SECTION\s+(\d{2}\s+\d{2}\s+\d{2}|\d{5,6}(?:\.\d+)?)\s*$',
    re.MULTILINE | re.IGNORECASE
)
_CSI_SUBSECTION = re.compile(r'^(\d+\.\d+)\s*[-–]?\s*(.+?)$', re.MULTILINE)


def _normalize_csi_number(raw: str) -> str:
    digits = raw.replace(" ", "").strip()
    if len(digits) == 6:
        return f"{digits[0:2]} {digits[2:4]} {digits[4:6]}"
    return raw.strip()


def _csi_extract_clauses(section_text: str, start_page: int) -> List[Dict]:
    clauses         = []
    current_heading = None
    current_lines   = []
    for line in section_text.split('\n'):
        ls = line.strip()
        if not ls:
            continue
        m = _CSI_SUBSECTION.match(ls)
        if m:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                clauses.append(build_clause_metadata(
                    current_heading, body, start_page, "CSI"
                ))
            current_heading = f"{m.group(1)} {m.group(2).strip()}"
            current_lines   = []
        else:
            current_lines.append(ls)
    if current_heading and current_lines:
        body = ' '.join(current_lines).strip()
        clauses.append(build_clause_metadata(
            current_heading, body, start_page, "CSI"
        ))
    return clauses


def parse_csi(pages: List[Dict], source_file: str) -> Tuple[List[Dict], List[int]]:
    """Parse CSI MasterFormat document."""
    page_lookup = {p["page_number"]: p["cleaned_text"] for p in pages}
    all_pages   = sorted(page_lookup.keys())

    boundaries: List[Tuple[int, str, str]] = []
    for page in pages:
        for m in _CSI_HEADER.finditer(page["cleaned_text"]):
            raw_num  = m.group(1).strip()
            norm_num = _normalize_csi_number(raw_num)
            after    = page["cleaned_text"][m.end():].strip()
            name     = ""
            for line in after.split('\n'):
                line = line.strip()
                if line and not _CSI_HEADER.match(line):
                    name = line.upper()
                    break
            if not any(b[1] == norm_num for b in boundaries):
                boundaries.append((page["page_number"], norm_num, name))

    sections, assigned_pages = [], set()

    for i, (start_page, sec_num, sec_name) in enumerate(boundaries):
        end_page = boundaries[i+1][0]-1 if i+1 < len(boundaries) else all_pages[-1]
        span     = [p for p in all_pages if start_page <= p <= end_page]
        assigned_pages.update(span)

        raw_text = '\n'.join(page_lookup[p] for p in span if page_lookup.get(p)).strip()
        sec_text = clean_text(raw_text)

        has_sub = bool(SUBMITTAL_KEYWORDS.search(sec_text))
        parts   = extract_parts(sec_text)
        clauses = _csi_extract_clauses(sec_text, start_page)

        sections.append({
            "section_number":  sec_num,
            "section_name":    sec_name,
            "doc_type":        "CSI",
            "parent_division": None,
            "start_page":      start_page,
            "end_page":        end_page,
            "page_span":       span,
            "text":            sec_text,
            "has_submittals":  has_sub,
            "parts":           parts,
            "metadata":        aggregate_metadata(clauses),
            "specs":           [],
            "clauses":         clauses,
        })

    unassigned = [p for p in all_pages if p not in assigned_pages]
    return sections, unassigned


# ═══════════════════════════════════════════════════════════════════════════════
# FDOT PARSER
# ═══════════════════════════════════════════════════════════════════════════════

_FDOT_SECTION    = re.compile(r'^\s*SECTION\s+(\d+)\s*$',    re.MULTILINE)
_FDOT_ARTICLE    = re.compile(r'^(\d+-\d+)\s+(.+?)$',        re.MULTILINE)
_FDOT_SUBARTICLE = re.compile(r'^(\d+-\d+\.\d+)\s+(.+?)$',   re.MULTILINE)
_FDOT_DEFINITION = re.compile(r'^([A-Z][a-zA-Z\s\(\)\']+)\.\s*$')
_FDOT_ABBREV     = re.compile(r'^[A-Z]{2,6}$')


def _fdot_get_font_spans(pdf_path: str) -> Dict[int, List[Dict]]:
    doc    = fitz.open(pdf_path)
    result = {}
    for page_num in range(len(doc)):
        page   = doc[page_num]
        blocks = page.get_text('dict', sort=True)['blocks']
        spans  = []
        for block in blocks:
            for line in block.get('lines', []):
                for span in line.get('spans', []):
                    t = span['text'].strip()
                    if t and not FOOTER_PATTERN.search(t):
                        spans.append({
                            "text": t,
                            "size": round(span['size'], 1),
                            "bold": 'bold' in span.get('font', '').lower(),
                        })
        result[page_num + 1] = spans
    doc.close()
    return result


def _fdot_find_toc_pages(font_spans: Dict) -> set:
    toc_pages = set()
    for pg, spans in font_spans.items():
        for span in spans:
            if re.match(r'TABLE\s+OF\s+CONTENTS', span['text'], re.IGNORECASE):
                for p in range(pg, pg + 10):
                    toc_pages.add(p)
    return toc_pages


def _fdot_extract_clauses(section_text: str, start_page: int,
                           font_spans: Dict, page_span: List[int]) -> List[Dict]:
    """
    Extract FDOT clauses as articles and subarticles.
    Parent assignment derived from number prefix — no assumptions.
    Subarticle headings split at colon to separate heading from inline body.
    """
    clauses         = []
    current_heading = None
    current_lines   = []
    current_level   = None

    for line in section_text.split('\n'):
        ls = line.strip()
        if not ls:
            continue

        if _FDOT_ABBREV.match(ls):
            continue

        # Subarticle: X-X.Y (check before article)
        sub_m = _FDOT_SUBARTICLE.match(ls)
        if sub_m:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                c    = build_clause_metadata(current_heading, body, start_page, "FDOT")
                c["level"]          = current_level
                c["parent_heading"] = None
                clauses.append(c)

            heading_text = sub_m.group(2).strip()
            inline_body  = ""
            if ':' in heading_text:
                parts        = heading_text.split(':', 1)
                heading_text = parts[0].strip() + ':'
                inline_body  = parts[1].strip()

            current_heading = f"{sub_m.group(1)} {heading_text}"
            current_lines   = [inline_body] if inline_body else []
            current_level   = "subarticle"
            continue

        # Article: X-Y
        art_m = _FDOT_ARTICLE.match(ls)
        if art_m:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                c    = build_clause_metadata(current_heading, body, start_page, "FDOT")
                c["level"]          = current_level
                c["parent_heading"] = None
                clauses.append(c)
            current_heading = f"{art_m.group(1)} {art_m.group(2).strip()}"
            current_lines   = []
            current_level   = "article"
            continue

        # Definition term (Section 1)
        def_m = _FDOT_DEFINITION.match(ls)
        if def_m and len(ls) < 80:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                c    = build_clause_metadata(current_heading, body, start_page, "FDOT")
                c["level"]          = current_level
                c["parent_heading"] = None
                clauses.append(c)
            current_heading = def_m.group(1).strip()
            current_lines   = []
            current_level   = "definition"
            continue

        current_lines.append(ls)

    if current_heading and current_lines:
        body = ' '.join(current_lines).strip()
        c    = build_clause_metadata(current_heading, body, start_page, "FDOT")
        c["level"]          = current_level
        c["parent_heading"] = None
        clauses.append(c)

    # Parent assignment — derive from number prefix
    article_lookup = {}
    for c in clauses:
        if c.get("level") == "article":
            m = re.match(r'^(\d+-\d+)', c["heading"])
            if m:
                article_lookup[m.group(1)] = c["heading"]

    for c in clauses:
        if c.get("level") == "subarticle":
            m = re.match(r'^(\d+-\d+)\.\d+', c["heading"])
            if m:
                c["parent_heading"] = article_lookup.get(m.group(1))

    return clauses


def parse_fdot(pages: List[Dict], source_file: str,
               pdf_path: str) -> Tuple[List[Dict], List[int]]:
    """Parse FDOT Standard Specifications document."""
    page_lookup  = {p["page_number"]: p["cleaned_text"] for p in pages}
    all_pages    = sorted(page_lookup.keys())
    font_spans   = _fdot_get_font_spans(pdf_path)
    toc_pages    = _fdot_find_toc_pages(font_spans)

    # Find division labels from 14pt NOT bold spans
    divisions: Dict[int, str] = {}
    for pg, spans in font_spans.items():
        if pg in toc_pages:
            continue
        for span in spans:
            if span['size'] == 14.0 and not span['bold']:
                t = span['text'].strip()
                if re.match(r'^DIVISION\s+[IVX]+', t, re.IGNORECASE):
                    divisions[pg] = t

    # Find section boundaries
    boundaries: List[Tuple[int, str, str, str]] = []
    current_division = "UNASSIGNED"

    for page in sorted(pages, key=lambda p: p["page_number"]):
        pg   = page["page_number"]
        text = page["cleaned_text"]

        if pg in toc_pages:
            continue
        if pg in divisions:
            current_division = divisions[pg]

        for m in _FDOT_SECTION.finditer(text):
            sec_num = f"SECTION {m.group(1)}"
            after   = text[m.end():].strip()
            name    = ""
            for line in after.split('\n'):
                line = line.strip()
                if line and not _FDOT_SECTION.match(line):
                    name = line.upper()
                    break
            if not any(b[1] == sec_num for b in boundaries):
                boundaries.append((pg, sec_num, name, current_division))

    sections, assigned_pages = [], set()

    for i, (start_page, sec_num, sec_name, division) in enumerate(boundaries):
        end_page = boundaries[i+1][0]-1 if i+1 < len(boundaries) else all_pages[-1]
        span     = [p for p in all_pages if start_page <= p <= end_page]
        assigned_pages.update(span)

        raw_text = '\n'.join(page_lookup[p] for p in span if page_lookup.get(p)).strip()
        sec_text = clean_text(raw_text)

        has_sub = bool(SUBMITTAL_KEYWORDS.search(sec_text))
        clauses = _fdot_extract_clauses(sec_text, start_page, font_spans, span)

        sections.append({
            "section_number":  sec_num,
            "section_name":    sec_name,
            "doc_type":        "FDOT",
            "parent_division": division,
            "start_page":      start_page,
            "end_page":        end_page,
            "page_span":       span,
            "text":            sec_text,
            "has_submittals":  has_sub,
            "parts":           [],
            "metadata":        aggregate_metadata(clauses),
            "specs":           [],
            "clauses":         clauses,
        })

    unassigned = [p for p in all_pages if p not in assigned_pages]
    return sections, unassigned


# ═══════════════════════════════════════════════════════════════════════════════
# JEA PARSER
# ═══════════════════════════════════════════════════════════════════════════════

_JEA_SECTION  = re.compile(
    r'^\s*(SECTION\s+[IVX]+\s*[–\-]\s*.+?)$',
    re.MULTILINE | re.IGNORECASE
)
_JEA_SPEC     = re.compile(r'^\s*(\d{3})\s*[-–]?\s+(.+?)$', re.MULTILINE)
_JEA_CHAPTER  = re.compile(
    r'^Chapter\s+([IVX]+\.\d+)\s*[–\-]\s*(.+?)$',
    re.MULTILINE | re.IGNORECASE
)
_JEA_ROMAN    = re.compile(r'^([IVX]+)\.\s*$', re.MULTILINE)
_JEA_CAPS     = re.compile(r'^[A-Z][A-Z\s]{3,}$')


def _jea_get_font_spans(pdf_path: str) -> Dict[int, List[Dict]]:
    doc    = fitz.open(pdf_path)
    result = {}
    for page_num in range(len(doc)):
        page   = doc[page_num]
        blocks = page.get_text('dict', sort=True)['blocks']
        spans  = []
        for block in blocks:
            for line in block.get('lines', []):
                for span in line.get('spans', []):
                    t = span['text'].strip()
                    if t and not FOOTER_PATTERN.search(t):
                        spans.append({
                            "text": t,
                            "size": round(span['size'], 1),
                            "bold": 'bold' in span.get('font', '').lower(),
                        })
        result[page_num + 1] = spans
    doc.close()
    return result


def _jea_extract_spec_clauses(spec_text: str, start_page: int,
                               body_size: float) -> List[Dict]:
    """Extract clauses within a JEA spec."""
    clauses         = []
    current_heading = None
    current_lines   = []
    lines           = spec_text.split('\n')
    i               = 0

    while i < len(lines):
        ls = lines[i].strip()
        if not ls:
            i += 1
            continue

        ch_m = _JEA_CHAPTER.match(ls)
        if ch_m:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                clauses.append(build_clause_metadata(
                    current_heading, body, start_page, "JEA"
                ))
            current_heading = f"Chapter {ch_m.group(1)} {ch_m.group(2).strip()}"
            current_lines   = []
            i += 1
            continue

        rom_m = _JEA_ROMAN.match(ls)
        if rom_m and i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if next_line and len(next_line) < 80:
                if current_heading and current_lines:
                    body = ' '.join(current_lines).strip()
                    clauses.append(build_clause_metadata(
                        current_heading, body, start_page, "JEA"
                    ))
                current_heading = f"{ls} {next_line}"
                current_lines   = []
                i += 2
                continue

        if _JEA_CAPS.match(ls) and len(ls) < 60:
            if current_heading and current_lines:
                body = ' '.join(current_lines).strip()
                clauses.append(build_clause_metadata(
                    current_heading, body, start_page, "JEA"
                ))
            current_heading = ls
            current_lines   = []
            i += 1
            continue

        current_lines.append(ls)
        i += 1

    if current_heading and current_lines:
        body = ' '.join(current_lines).strip()
        clauses.append(build_clause_metadata(
            current_heading, body, start_page, "JEA"
        ))

    return clauses


def _jea_build_specs(section_text: str, start_page: int,
                     body_size: float, font_spans: Dict,
                     page_span: List[int]) -> List[Dict]:
    """Extract specs (406, 407...) and their clauses within a JEA section."""
    spec_boundaries = []

    for m in _JEA_SPEC.finditer(section_text):
        spec_num  = m.group(1)
        spec_name = m.group(2).strip().upper()
        if spec_name and not spec_name[0].islower():
            pos = m.start()
            if not any(s[0] == spec_num for s in spec_boundaries):
                spec_boundaries.append((pos, spec_num, spec_name))

    if not spec_boundaries:
        clauses = _jea_extract_spec_clauses(section_text, start_page, body_size)
        return [{
            "spec_number":   "GENERAL",
            "spec_name":     "GENERAL",
            "start_page":    start_page,
            "text":          section_text,
            "has_submittals": bool(SUBMITTAL_KEYWORDS.search(section_text)),
            "metadata":      aggregate_metadata(clauses),
            "clauses":       clauses,
        }]

    spec_boundaries.append((len(section_text), None, None))
    specs = []

    for j in range(len(spec_boundaries) - 1):
        pos, spec_num, spec_name = spec_boundaries[j]
        end_pos                  = spec_boundaries[j+1][0]
        spec_text                = clean_text(section_text[pos:end_pos].strip())

        has_sub = bool(SUBMITTAL_KEYWORDS.search(spec_text))
        clauses = _jea_extract_spec_clauses(spec_text, start_page, body_size)

        specs.append({
            "spec_number":   spec_num,
            "spec_name":     spec_name,
            "start_page":    start_page,
            "text":          spec_text,
            "has_submittals": has_sub,
            "metadata":      aggregate_metadata(clauses),
            "clauses":       clauses,
        })

    return specs


def parse_jea(pages: List[Dict], source_file: str,
              pdf_path: str) -> Tuple[List[Dict], List[int]]:
    """Parse JEA Water & Wastewater Standards document."""
    page_lookup = {p["page_number"]: p["cleaned_text"] for p in pages}
    all_pages   = sorted(page_lookup.keys())
    body_size   = _body_size(pdf_path)
    font_spans  = _jea_get_font_spans(pdf_path)

    boundaries: List[Tuple[int, str]] = []
    for page in sorted(pages, key=lambda p: p["page_number"]):
        pg   = page["page_number"]
        text = page["cleaned_text"]
        for m in _JEA_SECTION.finditer(text):
            sec_label = m.group(1).strip().upper()
            if not any(b[1] == sec_label for b in boundaries):
                boundaries.append((pg, sec_label))

    sections, assigned_pages = [], set()

    for i, (start_page, sec_label) in enumerate(boundaries):
        end_page = boundaries[i+1][0]-1 if i+1 < len(boundaries) else all_pages[-1]
        span     = [p for p in all_pages if start_page <= p <= end_page]
        assigned_pages.update(span)

        raw_text = '\n'.join(page_lookup[p] for p in span if page_lookup.get(p)).strip()
        sec_text = clean_text(raw_text)

        sec_parts = re.split(r'\s*[–\-]\s*', sec_label, maxsplit=1)
        sec_num   = sec_parts[0].strip()
        sec_name  = sec_parts[1].strip() if len(sec_parts) > 1 else sec_label

        has_sub = bool(SUBMITTAL_KEYWORDS.search(sec_text))
        specs   = _jea_build_specs(sec_text, start_page, body_size, font_spans, span)

        all_clauses = [c for s in specs for c in s.get("clauses", [])]

        sections.append({
            "section_number":  sec_num,
            "section_name":    sec_name,
            "doc_type":        "JEA",
            "parent_division": None,
            "start_page":      start_page,
            "end_page":        end_page,
            "page_span":       span,
            "text":            sec_text,
            "has_submittals":  has_sub,
            "parts":           [],
            "metadata":        aggregate_metadata(all_clauses),
            "specs":           specs,
            "clauses":         [],
        })

    unassigned = [p for p in all_pages if p not in assigned_pages]
    return sections, unassigned


# ═══════════════════════════════════════════════════════════════════════════════
# CROSS-REFERENCE RESOLUTION PASS
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_all_references(sections: List[Dict], doc_type: str) -> int:
    """
    Post-processing pass — runs after all sections are indexed.
    Resolves cross_references on every clause against the built index.
    Returns total count of successfully resolved references.
    """
    resolved_count = 0

    for section in sections:
        # CSI / FDOT: clauses directly on section
        for clause in section.get("clauses", []):
            if clause.get("cross_references"):
                clause["resolved_references"] = resolve_references(
                    clause["cross_references"], sections, doc_type
                )
                resolved_count += sum(
                    1 for r in clause["resolved_references"] if r["found"]
                )
        # JEA: clauses inside specs
        for spec in section.get("specs", []):
            for clause in spec.get("clauses", []):
                if clause.get("cross_references"):
                    clause["resolved_references"] = resolve_references(
                        clause["cross_references"], sections, doc_type
                    )
                    resolved_count += sum(
                        1 for r in clause["resolved_references"] if r["found"]
                    )

    return resolved_count


# ═══════════════════════════════════════════════════════════════════════════════
# GENERIC PARSER — paragraph-based, for any document without a known format
# ═══════════════════════════════════════════════════════════════════════════════

# Heading heuristics — lines that look like headings in free-form documents
_GENERIC_HEADING = re.compile(
    r'^('
    r'\d+(\.\d+)*\s+[A-Z]'          # 1.0 TITLE or 1.2.3 Title
    r'|[A-Z][A-Z\s]{4,}$'           # ALL CAPS line (min 5 chars)
    r'|ARTICLE\s+\d+'                # ARTICLE 1
    r'|SECTION\s+\d+'                # SECTION 1 (non-CSI)
    r'|PART\s+[IVX\d]+'             # PART I, PART 1
    r')',
    re.MULTILINE
)

MIN_PARAGRAPH_WORDS = 50    # merge paragraphs shorter than this with neighbor
MAX_PARAGRAPH_WORDS = 400   # split paragraphs longer than this at sentence boundary


def _split_long_paragraph(text: str, max_words: int) -> List[str]:
    """
    Split a paragraph that exceeds max_words at sentence boundaries.
    Prevents single paragraphs from consuming the entire token budget.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    if NLTK_AVAILABLE:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = re.split(r'(?<=[.!?])\s+', text)
    else:
        sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks, current, current_words = [], [], 0
    for sent in sentences:
        sw = len(sent.split())
        if current_words + sw > max_words and current:
            chunks.append(' '.join(current))
            current, current_words = [], 0
        current.append(sent)
        current_words += sw
    if current:
        chunks.append(' '.join(current))
    return chunks


def parse_generic(pages: List[Dict], source_file: str) -> Tuple[List[Dict], List[int]]:
    """
    Generic paragraph-based parser for construction documents without a
    recognized format (not CSI, FDOT, or JEA).

    Strategy:
      1. Split each page's text on blank lines to get raw paragraphs
      2. Detect heading-like lines using heuristics (ALL CAPS, numbered, etc.)
      3. Group paragraphs under their nearest heading
      4. Merge short paragraphs (< MIN_PARAGRAPH_WORDS words) with neighbors
      5. Split long paragraphs (> MAX_PARAGRAPH_WORDS words) at sentence boundaries
      6. Each resulting paragraph becomes one "clause" in the index
      7. Every ~10 clauses become one "section" (page-anchored groups)

    This produces a flat, navigable index for any free-form document
    without requiring format-specific regex or font detection.
    """
    page_lookup = {p["page_number"]: p["cleaned_text"] for p in pages}
    all_pages   = sorted(page_lookup.keys())

    # ── Step 1: collect all paragraphs with page provenance ──────────────────
    raw_paragraphs: List[Dict] = []  # {text, page_number, is_heading}

    for page_num in all_pages:
        text = page_lookup.get(page_num, "")
        if not text.strip():
            continue

        # Split on one or more blank lines
        blocks = re.split(r'\n\s*\n', text)
        for block in blocks:
            block = block.strip()
            if not block or len(block) < 20:
                continue
            if FOOTER_PATTERN.search(block):
                continue
            if DOTTED_LEADER.search(block):
                continue

            # Detect if this block looks like a heading
            lines      = [l.strip() for l in block.split('\n') if l.strip()]
            first_line = lines[0] if lines else ""
            is_heading = bool(_GENERIC_HEADING.match(first_line)) and len(first_line) < 120

            raw_paragraphs.append({
                "text":        block,
                "page_number": page_num,
                "is_heading":  is_heading,
            })

    # ── Step 2: split long paragraphs at sentence boundaries ─────────────────
    split_paras: List[Dict] = []
    for para in raw_paragraphs:
        if para["is_heading"]:
            split_paras.append(para)
            continue
        chunks = _split_long_paragraph(para["text"], MAX_PARAGRAPH_WORDS)
        for chunk in chunks:
            split_paras.append({
                "text":        chunk,
                "page_number": para["page_number"],
                "is_heading":  False,
            })

    # ── Step 4: group paragraphs into sections under headings ─────────────────
    # Each detected heading starts a new section.
    # If no heading is found for a group, use "PAGE N" as the section name.
    CLAUSES_PER_SECTION = 10

    sections       = []
    assigned_pages = set()
    current_heading    = None
    current_heading_pg = None
    current_clauses: List[Dict] = []
    section_counter = 0

    def _flush_section(heading, heading_pg, clauses):
        nonlocal section_counter
        if not clauses:
            return
        section_counter += 1
        sec_num  = f"GEN-{section_counter:03d}"
        sec_name = heading or f"PAGE {heading_pg or '?'}"
        pages_in_sec = sorted({c["page_number"] for c in clauses})
        raw_text = "\n\n".join(c["text"] for c in clauses)

        built_clauses = [
            build_clause_metadata(
                heading or f"Paragraph {j+1}",
                c["text"],
                c["page_number"],
                "GENERIC"
            )
            for j, c in enumerate(clauses)
        ]

        sections.append({
            "section_number":  sec_num,
            "section_name":    sec_name,
            "doc_type":        "GENERIC",
            "parent_division": None,
            "start_page":      pages_in_sec[0] if pages_in_sec else 1,
            "end_page":        pages_in_sec[-1] if pages_in_sec else 1,
            "page_span":       pages_in_sec,
            "text":            raw_text,
            "has_submittals":  bool(SUBMITTAL_KEYWORDS.search(raw_text)),
            "parts":           [],
            "metadata":        aggregate_metadata(built_clauses),
            "specs":           [],
            "clauses":         built_clauses,
        })
        assigned_pages.update(pages_in_sec)

    for para in split_paras:
        if para["is_heading"]:
            # Flush previous group when we hit a new heading
            if current_clauses:
                _flush_section(current_heading, current_heading_pg, current_clauses)
                current_clauses = []
            # Extract heading text (first line of the block)
            first_line       = para["text"].split('\n')[0].strip()
            current_heading  = first_line[:80]
            current_heading_pg = para["page_number"]
        else:
            current_clauses.append(para)
            # Flush every CLAUSES_PER_SECTION paragraphs to keep sections manageable
            if len(current_clauses) >= CLAUSES_PER_SECTION:
                _flush_section(current_heading, current_heading_pg, current_clauses)
                current_clauses = []
                current_heading = None   # next group has no heading

    # Flush remainder
    if current_clauses:
        _flush_section(current_heading, current_heading_pg, current_clauses)

    unassigned = [p for p in all_pages if p not in assigned_pages]
    return sections, unassigned


# ─────────────────────────────────────────────────────────────────────────────
# Updated routing block — replaces the old GENERIC fallback
# ─────────────────────────────────────────────────────────────────────────────

def _route_to_parser(doc_type: str, pages: List[Dict],
                     source_file: str, pdf_path: str):
    """
    Route to the correct parser based on detected document type.
    GENERIC now routes to parse_generic() (paragraph-based) instead of
    falling back to CSI which found nothing and then FDOT.
    """
    if doc_type == "CSI":
        return parse_csi(pages, source_file)
    if doc_type == "FDOT":
        return parse_fdot(pages, source_file, pdf_path)
    if doc_type == "JEA":
        return parse_jea(pages, source_file, pdf_path)
    # GENERIC — paragraph-based for any other construction document
    print("GENERIC format — using paragraph-based parser")
    return parse_generic(pages, source_file)

def build_section_index(page_json_path: str,
                        pdf_path: str,
                        output_path: str = None) -> Dict:
    """
    Build a section-keyed index from page-level JSON (Step 1 output).

    Args:
        page_json_path : path to JSON from extract.py
        pdf_path       : path to the original PDF (needed for font detection)
        output_path    : optional path to save the index JSON

    Returns:
        Complete section index dict
    """
    with open(page_json_path, "r", encoding="utf-8") as f:
        page_data = json.load(f)

    pages       = page_data["pages"]
    source_file = page_data["source_file"]

    # ── Detect document type ──────────────────────────────────────────────────
    print(f"Detecting document type for: {source_file}")
    doc_type = detect_doc_type(pdf_path)
    print(f"Document type: {doc_type}")

    # ── Route to correct parser ───────────────────────────────────────────────
    sections, unassigned = _route_to_parser(doc_type, pages, source_file, pdf_path)

    # ── Cross-reference resolution (post-processing) ──────────────────────────
    print("Resolving cross-references...")
    resolved_count = _resolve_all_references(sections, doc_type)
    print(f"Resolved {resolved_count} cross-references across {len(sections)} sections")

    # ── Assemble index ────────────────────────────────────────────────────────
    index = {
        "source_file":      source_file,
        "doc_type":         doc_type,
        "extracted_at":     datetime.utcnow().isoformat(),
        "total_pages":      len(pages),
        "total_sections":   len(sections),
        "nlp_backend":      "spacy" if SPACY_AVAILABLE else "regex",
        "unassigned_pages": unassigned,
        "sections":         sections,
    }

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        print(f"Index saved to: {output_path}")

    return index


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python section_index.py <page_json> <pdf_path> [output_path]")
        print("Example: python section_index.py bid.json bid.pdf section_index.json")
        sys.exit(1)

    page_json = sys.argv[1]
    pdf_path  = sys.argv[2]
    out       = sys.argv[3] if len(sys.argv) > 3 else "section_index.json"

    index = build_section_index(page_json, pdf_path, output_path=out)

    print(f"\n=== INDEX SUMMARY ===")
    print(f"Source     : {index['source_file']}")
    print(f"Doc type   : {index['doc_type']}")
    print(f"NLP backend: {index['nlp_backend']}")
    print(f"Pages      : {index['total_pages']}")
    print(f"Sections   : {index['total_sections']}")
    print(f"Unassigned : {len(index['unassigned_pages'])}")

    with_sub = [s for s in index['sections'] if s['has_submittals']]
    print(f"Has submittals: {len(with_sub)}")

    print(f"\n=== ALL SECTIONS ===")
    for s in index['sections']:
        div   = f" [{s['parent_division']}]" if s.get('parent_division') else ""
        specs = f" specs={len(s['specs'])}" if s.get('specs') else ""
        print(f"  {s['section_number']:<20} | {s['section_name'][:40]:<40} | "
              f"p.{s['start_page']}-{s['end_page']} | "
              f"clauses={len(s['clauses'])}{specs}{div}")

    # Show cross-reference sample
    print(f"\n=== SAMPLE CROSS-REFERENCES ===")
    shown = 0
    for s in index['sections']:
        clauses = s.get('clauses', [])
        if not clauses:
            clauses = [c for sp in s.get('specs', []) for c in sp.get('clauses', [])]
        for c in clauses:
            if c.get('cross_references') and shown < 5:
                print(f"  Clause  : {c['heading'][:60]}")
                print(f"  Refs    : {c['cross_references']}")
                resolved = [r for r in c.get('resolved_references', []) if r['found']]
                if resolved:
                    for r in resolved[:2]:
                        print(f"  Resolved: {r['ref']} → "
                              f"{r.get('clause_heading') or r.get('section_name','')} "
                              f"| {(r.get('clause_summary') or '')[:80]}")
                print()
                shown += 1
        if shown >= 5:
            break