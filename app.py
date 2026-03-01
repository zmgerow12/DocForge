"""
DocForge — Streamlit Web App
AI-Powered Document Analyzer with demo mode and live analysis.
"""

import streamlit as st
import os
import base64
import io
import tempfile
import pdfplumber
import openai
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from PIL import Image


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "gpt-4o"
MAX_CHARS_PER_CHUNK = 80_000

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".docx"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/png",
    ".webp": "image/webp",
}

MAX_IMAGE_DIMENSION = 2048

ALLOWED_TYPES = [
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "image/png", "image/jpeg", "image/gif", "image/bmp", "image/webp",
]

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ANALYSIS_PROMPT = """\
You are an expert document analyst. Analyze the following document text and produce a structured report.

Your analysis MUST include every section below. If a section is not applicable, write "N/A" with a brief reason.

## Document Type
Identify what kind of document this is (contract, financial statement, lease, report, letter, etc.)

## Executive Summary
2-3 sentence overview of what this document is about and its significance.

## Key Parties
List all people, companies, or organizations mentioned and their roles.

## Key Dates
List all significant dates (effective dates, deadlines, expiration dates, etc.)

## Financial Figures
List all monetary amounts, fees, rates, or financial terms mentioned.

## Key Terms & Obligations
Summarize the main obligations, requirements, or commitments described.

## Notable Clauses
Highlight any clauses that are unusual, particularly favorable, or particularly unfavorable.

## Potential Concerns
Flag anything that could be a risk, a red flag, or that warrants further review.

## Summary of Action Items
List any actions that need to be taken, decisions required, or deadlines to track.

---

DOCUMENT TEXT:
{text}
"""

CHUNK_ANALYSIS_PROMPT = """\
You are an expert document analyst. This is PART {part_num} of {total_parts} of a larger document.
Analyze this section and extract all key information. Be thorough — another pass will synthesize all parts.

Extract: document type clues, parties mentioned, dates, financial figures, obligations, notable clauses, concerns.

DOCUMENT TEXT (Part {part_num}/{total_parts}):
{text}
"""

SYNTHESIS_PROMPT = """\
You are an expert document analyst. Below are analyses of individual sections of a single document.
Synthesize them into one cohesive, structured report.

Your report MUST include every section below. If a section is not applicable, write "N/A" with a brief reason.

## Document Type
## Executive Summary
## Key Parties
## Key Dates
## Financial Figures
## Key Terms & Obligations
## Notable Clauses
## Potential Concerns
## Summary of Action Items

Remove duplicates. Resolve any contradictions by using the most complete information.
Present everything as if you analyzed the full document at once.

---

SECTION ANALYSES:
{analyses}
"""

IMAGE_ANALYSIS_PROMPT = """\
You are an expert document analyst. Analyze this image and produce a structured report.

Your analysis MUST include every section below. If a section is not applicable, write "N/A" with a brief reason.

## Document Type
Identify what kind of document or image this is (receipt, invoice, photo, screenshot, diagram, ID, form, etc.)

## Executive Summary
2-3 sentence overview of what this image contains and its significance.

## Text Content
Transcribe all visible text in the image, preserving layout where possible.

## Key Parties
List all people, companies, or organizations visible or mentioned.

## Key Dates
List all dates visible in the image.

## Financial Figures
List all monetary amounts, prices, totals, or financial information visible.

## Key Terms & Obligations
Summarize any obligations, requirements, or commitments shown.

## Notable Details
Highlight anything unusual, important, or noteworthy about the image content.

## Potential Concerns
Flag anything that could be a risk, a red flag, or that warrants further review.

## Summary of Action Items
List any actions that need to be taken, decisions required, or deadlines to track.
"""


# ---------------------------------------------------------------------------
# Demo Data — pre-cached analyses for zero-cost demonstration
# ---------------------------------------------------------------------------

DEMO_SAMPLES = {
    "Commercial Lease (PDF)": {
        "filename": "Commercial_Lease_Agreement.pdf",
        "file_type": "pdf",
        "stats": "8 pages, 12,480 characters",
        "analysis": """\
## Document Type
Commercial Real Estate Lease Agreement.

## Executive Summary
This is a 36-month commercial office lease for Suite 410 at 2200 Meridian Corporate Park in Austin, TX. The agreement is between Meridian Property Holdings LLC (landlord) and Apex Consulting Group, Inc. (tenant), with an effective date of October 1, 2024. The lease includes annual rent escalations, a tenant improvement allowance, and one five-year renewal option.

## Key Parties
- **Meridian Property Holdings LLC** — Landlord. Represented by Patricia Holloway, Managing Partner. Address: 888 Commerce Blvd, Suite 200, Austin, TX 78701.
- **Apex Consulting Group, Inc.** — Tenant (Texas corporation). Represented by Daniel Reyes, CEO.

## Key Dates
- **September 12, 2024** — Lease execution date.
- **October 1, 2024** — Lease effective date / commencement.
- **September 30, 2027** — Lease expiration (end of 36-month term).
- **180 days before expiration** — Deadline to exercise renewal option.
- **90-day written notice** — Required for early termination.

## Financial Figures
- **Base Rent (Year 1):** $4,850/month
- **Base Rent (Year 2):** $5,000/month
- **Base Rent (Year 3):** $5,150/month
- **Security Deposit:** $14,550 (3 months' rent)
- **Operating Expenses (NNN):** ~$620/month (8.2% pro-rata share of building)
- **Tenant Improvement Allowance:** $18,500 (applied in Year 1)
- **Late Fee:** 5% of monthly rent if not received within 5 days of the 1st
- **Early Termination Penalty:** 2 months' rent
- **Insurance Required:** $1,000,000 general liability + $500,000 property coverage

## Key Terms & Obligations
- Tenant pays base rent plus pro-rata share of operating expenses (triple-net structure).
- Permitted use is limited to general office and business consulting services.
- Tenant must maintain general liability and property insurance at specified minimums.
- No structural alterations without prior written landlord consent.
- Assignment and subletting require landlord written consent (not to be unreasonably withheld).

## Notable Clauses
- **Early Termination (Section 11):** Tenant may terminate early with 90-day written notice, but must pay a penalty equal to 2 months' rent. This is relatively favorable for the tenant.
- **Renewal Option (Section 14):** One five-year renewal at market rate, exercisable 180 days before expiration. Market rate (rather than fixed) introduces uncertainty for the tenant.
- **Assignment & Subletting (Section 6):** Requires landlord consent but "not to be unreasonably withheld" — standard protective language.
- **Tenant Improvement Allowance:** $18,500 is modest for a commercial build-out; tenant should confirm scope of work this covers.

## Potential Concerns
- **NNN Expenses:** Operating expense estimates ($620/month) are subject to change — tenant should request a cap or historical actuals.
- **Renewal at Market Rate:** No ceiling on renewal rent could result in significant cost increases in a rising market.
- **Insurance Burden:** $1M liability + $500K property coverage is a notable ongoing cost for a small consulting firm.
- **Late Fee Trigger:** 5-day grace period is short; industry standard is typically 10 days.
- **Governing Law:** Texas law, Travis County jurisdiction (Section 19).

## Summary of Action Items
- Review and sign lease by execution date.
- Secure required insurance coverage ($1M liability + $500K property) before October 1, 2024.
- Submit security deposit of $14,550 prior to commencement.
- Calendar the renewal option deadline (approximately April 3, 2027 — 180 days before expiration).
- Request historical operating expense data to validate the $620/month NNN estimate.
- Coordinate tenant improvement build-out within the $18,500 allowance.""",
    },
    "Restaurant Receipt (Image)": {
        "filename": "Restaurant_Receipt.jpg",
        "file_type": "image",
        "stats": "1080x1920 JPEG",
        "analysis": """\
## Document Type
Point-of-sale itemized receipt — upscale casual restaurant.

## Executive Summary
This is an itemized dinner receipt from The Harbor Grille in Charleston, SC, dated February 14, 2025 (Valentine's Day). The receipt shows a two-person dinner totaling $294.27, paid by Visa. The meal included premium entrees, a bottle of wine, and dessert.

## Text Content
```
THE HARBOR GRILLE
1145 Waterfront Drive
Charleston, SC 29403
(843) 555-0192
www.theharborgrille.com

Date: 02/14/2025  Time: 7:42 PM
Receipt #: 2025-02140847
Server: MARCUS T.  |  Table: 12  |  Guests: 2

Pan-Seared Halibut                $34.00
Filet Mignon (8oz, med-rare)      $52.00
Caesar Salad                      $14.00
Roasted Beet Salad                $13.00
Truffle Fries (x2)                $18.00
Sparkling Water, San Pellegrino    $8.00
Bottle - Chateau Ste. Michelle    $68.00
  Cabernet Sauvignon 2021
Espresso (x2)                     $10.00
Creme Brulee                      $12.00
-------------------------------------------
Subtotal:                        $229.00
Tax (8.5% SC):                    $19.47
Gratuity (auto, party of 2):     $45.80
-------------------------------------------
TOTAL:                           $294.27

Payment: VISA ...4421
Authorization: 887234
```

## Key Parties
- **The Harbor Grille** — Restaurant, 1145 Waterfront Drive, Charleston, SC 29403.
- **Server:** Marcus T.

## Key Dates
- **February 14, 2025** — Date of transaction (Valentine's Day).
- **7:42 PM** — Time of transaction.

## Financial Figures
- **Subtotal:** $229.00 (9 line items)
- **Sales Tax:** $19.47 (8.5% — correctly applied to subtotal)
- **Automatic Gratuity:** $45.80 (20% of subtotal)
- **Total Charged:** $294.27
- **Alcohol:** $68.00 (29.7% of pre-tax subtotal — bottle of wine)
- **Food:** $143.00 | **Beverage:** $86.00 | **Dessert:** $12.00

## Key Terms & Obligations
- Payment completed via Visa ending in 4421.
- Authorization code 887234 confirms the transaction was processed.

## Notable Details
- **Automatic gratuity applied to a 2-person party.** This is unusual — auto-gratuity is typically reserved for parties of 6 or more. This may be a Valentine's Day special policy or could warrant verification.
- **High-value wine purchase:** The $68 bottle represents 29.7% of the pre-tax total.
- **Tax rate verified:** 8.5% South Carolina sales tax correctly calculated ($229.00 x 0.085 = $19.47).
- **Potential business expense:** If used for client entertainment, the receipt contains all required IRS documentation fields (date, amount, vendor, itemization).

## Potential Concerns
- **Auto-gratuity on 2 guests:** Unusual policy — verify this was intentional and not an error.
- **No tip line visible:** With auto-gratuity applied, confirm no additional tip was charged.

## Summary of Action Items
- If claiming as a business expense, note the business purpose and attendees on the receipt.
- Verify the auto-gratuity policy if disputing the charge.
- Retain for tax records if applicable.""",
    },
    "Quarterly Report (Word .docx)": {
        "filename": "Q2_2025_Performance_Review.docx",
        "file_type": "docx",
        "stats": "48 paragraphs, 9,210 characters",
        "analysis": """\
## Document Type
Internal corporate financial report — Quarterly Business Performance Review.

## Executive Summary
This is the Q2 FY2025 Mid-Year Performance Review for Vantage Distribution Co., a regional wholesale distributor of industrial hardware and safety equipment based in Columbus, Ohio. The report covers the six months ended June 30, 2025 and shows strong financial performance: net revenue grew 10.6% YoY to $8.42M, EBITDA surged 72.7% to $570K, and the company raised its full-year revenue guidance to $33.5M–$34.0M. The report is marked confidential for internal use only.

## Key Parties
- **Vantage Distribution Co.** — The reporting company. Regional wholesale distributor, founded 2011, 214 employees, headquartered in Columbus, OH.
- **Sandra Okafor** — Chief Financial Officer (report reviewer).
- **Tom Breckenridge** — Chief Executive Officer (report reviewer).
- **KeyBank** — Lender providing a $6M revolving credit facility.

## Key Dates
- **June 30, 2025** — End of reporting period (Q2 FY2025).
- **July 28, 2025** — Report issue date.
- **Q4 2025** — Target date for Louisville warehouse expansion.

## Financial Figures
| Metric | Q2 2025 | Q2 2024 | Change |
|---|---|---|---|
| Net Revenue | $8.42M | $7.61M | +10.6% |
| Gross Profit | $2.31M | $1.98M | +16.7% |
| Gross Margin | 27.4% | 26.0% | +1.4 pts |
| Operating Expenses | $1.74M | $1.65M | +5.5% |
| EBITDA | $570K | $330K | +72.7% |
| Net Income | $381K | $202K | +88.6% |

- **H1 2025 Total Revenue:** $16.1M (vs. $14.2M H1 2024, +13.4%)
- **Revised Full-Year Guidance:** $33.5M–$34.0M (up from $31.8M initial forecast)
- **Cash on Hand:** $1.2M
- **Accounts Receivable:** $3.8M (avg DSO: 47 days)
- **Total Debt:** $4.1M (revolving line, KeyBank, $6M facility)
- **Capital Expenditures YTD:** $680K (forklift fleet $280K, WMS software $400K)
- **Tariff Exposure:** $310K annualized impact on steel imports

**Revenue by Segment (Q2 2025):**
- Industrial Hardware: $4.88M (58%)
- Safety Equipment: $2.53M (30%)
- Specialty Fasteners: $1.01M (12%)

## Key Terms & Obligations
- Revolving credit facility with KeyBank ($6M limit, $4.1M drawn) — terms and covenants should be monitored.
- Q3 revenue target set at $8.8M.
- Louisville warehouse expansion planned for Q4 2025.
- Net headcount increase of 12 employees YTD.

## Notable Clauses
- **Revised Guidance:** Full-year revenue guidance raised from $31.8M to $33.5M–$34.0M, reflecting management confidence in H2 performance.
- **Confidential — Internal Use Only:** This report is restricted; distribution outside the company would be a policy violation.

## Potential Concerns
- **Supply Chain Risk:** Southeast Asian vendors experiencing an average 18-day increase in lead times, which could impact inventory availability.
- **Tariff Exposure:** $310K annualized impact on steel imports represents a meaningful cost headwind.
- **Inventory Carrying Costs:** Up 22% YoY — flagged as a watch item by management.
- **Debt Utilization:** $4.1M drawn on a $6M facility (68% utilized) with only $1.2M cash on hand — limited financial cushion.
- **Accounts Receivable DSO:** 47 days is on the higher end for distribution; collection efficiency should be monitored.

## Summary of Action Items
- Monitor Q3 revenue performance against the $8.8M target.
- Track supply chain lead time improvements from Southeast Asian vendors.
- Evaluate tariff mitigation strategies for steel imports ($310K exposure).
- Review inventory management practices to address the 22% YoY increase in carrying costs.
- Oversee Louisville warehouse expansion timeline (Q4 2025 target).
- Assess revolving credit utilization and cash position heading into H2.""",
    },
}


# ---------------------------------------------------------------------------
# Text Extraction (same logic as docforge.py)
# ---------------------------------------------------------------------------

def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:
    """Extract text from PDF bytes. Returns (text, page_count)."""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        if len(pdf.pages) == 0:
            raise ValueError("PDF has no pages.")
        pages_text = []
        for page in pdf.pages:
            text = page.extract_text()
            if text and text.strip():
                pages_text.append(text)
        full_text = "\n\n".join(pages_text)
        if not full_text.strip():
            raise ValueError(
                "No extractable text found. This may be a scanned/image-based PDF."
            )
        return full_text, len(pdf.pages)


def extract_docx_text(file_bytes: bytes) -> tuple[str, int]:
    """Extract text from DOCX bytes. Returns (text, paragraph_count)."""
    doc = Document(io.BytesIO(file_bytes))
    parts = []
    for element in doc.iter_inner_content():
        if isinstance(element, Paragraph):
            text = element.text.strip()
            if text:
                parts.append(text)
        elif isinstance(element, Table):
            for row in element.rows:
                cells = [cell.text.strip() for cell in row.cells]
                parts.append(" | ".join(cells))
    full_text = "\n\n".join(parts)
    if not full_text.strip():
        raise ValueError("No extractable text found in the Word document.")
    para_count = full_text.count("\n\n") + 1
    return full_text, para_count


def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 > max_chars:
            if current_chunk:
                chunks.append(current_chunk.strip())
            if len(para) > max_chars:
                for i in range(0, len(para), max_chars):
                    chunks.append(para[i:i + max_chars])
                current_chunk = ""
            else:
                current_chunk = para
        else:
            current_chunk = current_chunk + "\n\n" + para if current_chunk else para
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


# ---------------------------------------------------------------------------
# Image Pipeline
# ---------------------------------------------------------------------------

def prepare_image(file_bytes: bytes, ext: str) -> tuple[str, str]:
    media_type = IMAGE_MEDIA_TYPES[ext]
    img = Image.open(io.BytesIO(file_bytes))

    if img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
        ratio = min(MAX_IMAGE_DIMENSION / img.width, MAX_IMAGE_DIMENSION / img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    if ext == ".bmp":
        output_format = "PNG"
        media_type = "image/png"
    elif ext in (".jpg", ".jpeg"):
        output_format = "JPEG"
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
    else:
        format_map = {".png": "PNG", ".gif": "GIF", ".webp": "WEBP"}
        output_format = format_map.get(ext, "PNG")

    buf = io.BytesIO()
    img.save(buf, format=output_format)
    b64_data = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    return b64_data, media_type


# ---------------------------------------------------------------------------
# OpenAI API Calls
# ---------------------------------------------------------------------------

def analyze_text_api(text: str, client: openai.OpenAI, progress_callback=None) -> str:
    chunks = chunk_text(text)
    if len(chunks) == 1:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=4096,
            messages=[{"role": "user", "content": ANALYSIS_PROMPT.format(text=text)}],
        )
        return response.choices[0].message.content
    else:
        total = len(chunks)
        chunk_analyses = []
        for i, chunk in enumerate(chunks, 1):
            if progress_callback:
                progress_callback(i, total)
            prompt = CHUNK_ANALYSIS_PROMPT.format(
                part_num=i, total_parts=total, text=chunk
            )
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
            )
            chunk_analyses.append(f"--- Part {i} ---\n{response.choices[0].message.content}")

        if progress_callback:
            progress_callback(total, total, synthesizing=True)
        synthesis_prompt = SYNTHESIS_PROMPT.format(analyses="\n\n".join(chunk_analyses))
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=4096,
            messages=[{"role": "user", "content": synthesis_prompt}],
        )
        return response.choices[0].message.content


def analyze_image_api(file_bytes: bytes, ext: str, client: openai.OpenAI) -> str:
    b64_data, media_type = prepare_image(file_bytes, ext)
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{b64_data}"},
                },
                {"type": "text", "text": IMAGE_ANALYSIS_PROMPT},
            ],
        }],
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="DocForge",
        page_icon="&#128204;",
        layout="wide",
    )

    # --- Custom CSS ---
    st.markdown("""
    <style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 1.15rem;
        color: #888;
        margin-top: -10px;
        margin-bottom: 30px;
    }
    .stat-box {
        background: #1e1e2e;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #999;
        margin-top: 2px;
    }
    .demo-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 3px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .file-info {
        background: #1a1a2e;
        border-left: 4px solid #667eea;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 16px;
    }
    </style>
    """, unsafe_allow_html=True)

    # --- Header ---
    st.markdown('<div class="main-title">DocForge</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-Powered Document Analyzer &mdash; PDFs, Word docs, and images</div>', unsafe_allow_html=True)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("### Settings")

        mode = st.radio(
            "Mode",
            ["Demo (No API key needed)", "Live Analysis"],
            help="Demo mode uses pre-cached results. Live mode calls GPT-4o.",
        )

        api_key = None
        if mode == "Live Analysis":
            api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-proj-...",
                help="Your key is never stored. It's only used for this session.",
            )
            if not api_key:
                st.warning("Enter your API key to analyze files.")

        st.markdown("---")
        st.markdown("### Supported Formats")
        st.markdown("""
        - **PDF** — contracts, reports, forms
        - **Word (.docx)** — documents, resumes
        - **Images** — receipts, screenshots, photos
          - PNG, JPG, GIF, BMP, WEBP
        """)
        st.markdown("---")
        st.markdown(
            "<div style='color: #666; font-size: 0.8rem;'>"
            "Built with Python + Streamlit<br>"
            "Powered by GPT-4o"
            "</div>",
            unsafe_allow_html=True,
        )

    # --- Main content area ---
    if mode == "Demo (No API key needed)":
        show_demo_mode()
    else:
        show_live_mode(api_key)


def show_demo_mode():
    """Display pre-cached demo results."""
    st.markdown(
        '<span class="demo-badge">DEMO MODE</span> '
        "&nbsp; Explore sample analyses — no API key required.",
        unsafe_allow_html=True,
    )
    st.markdown("")

    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="stat-box"><div class="stat-number">3</div>'
            '<div class="stat-label">File Types Supported</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="stat-box"><div class="stat-number">10</div>'
            '<div class="stat-label">Analysis Sections</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="stat-box"><div class="stat-number">&lt;30s</div>'
            '<div class="stat-label">Avg Analysis Time</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.markdown("### Sample Analyses")

    tabs = st.tabs(list(DEMO_SAMPLES.keys()))

    for tab, (label, sample) in zip(tabs, DEMO_SAMPLES.items()):
        with tab:
            st.markdown(
                f'<div class="file-info">'
                f'<strong>{sample["filename"]}</strong> &nbsp;|&nbsp; '
                f'{sample["file_type"].upper()} &nbsp;|&nbsp; '
                f'{sample["stats"]}'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(sample["analysis"])

            st.download_button(
                label="Download Analysis (.md)",
                data=f"# DocForge Analysis: {sample['filename']}\n\n{sample['analysis']}\n",
                file_name=f"{os.path.splitext(sample['filename'])[0]}_analysis.md",
                mime="text/markdown",
                key=f"download_{label}",
            )

    st.markdown("---")
    st.info("Switch to **Live Analysis** in the sidebar to analyze your own files.")


def show_live_mode(api_key: str | None):
    """File upload and live analysis."""
    uploaded = st.file_uploader(
        "Drop a file here or click to browse",
        type=["pdf", "docx", "png", "jpg", "jpeg", "gif", "bmp", "webp"],
        help="Max 200MB. Supported: PDF, Word, PNG, JPG, GIF, BMP, WEBP.",
    )

    if not uploaded:
        st.markdown("")
        st.markdown(
            "<div style='text-align:center; color:#666; padding:60px 0;'>"
            "<div style='font-size:3rem;'>&#128196;</div>"
            "<div style='font-size:1.1rem; margin-top:8px;'>Upload a document to get started</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
        return

    # Determine file type
    filename = uploaded.name
    ext = os.path.splitext(filename)[1].lower()
    file_bytes = uploaded.read()
    is_image = ext in SUPPORTED_IMAGE_EXTENSIONS

    # Show file info
    if is_image:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(file_bytes, caption=filename, use_container_width=True)
        with col2:
            img = Image.open(io.BytesIO(file_bytes))
            st.markdown(
                f'<div class="file-info">'
                f'<strong>{filename}</strong><br>'
                f'Image: {img.width}x{img.height} {img.format}'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f'<div class="file-info"><strong>{filename}</strong></div>',
            unsafe_allow_html=True,
        )

    # Analyze button
    if st.button("Analyze Document", type="primary", use_container_width=True):
        client = openai.OpenAI(api_key=api_key)

        try:
            if is_image:
                with st.spinner("Sending image to GPT-4o for visual analysis..."):
                    analysis = analyze_image_api(file_bytes, ext, client)
            else:
                # Extract text
                with st.spinner("Extracting text..."):
                    if ext == ".pdf":
                        text, count = extract_pdf_text(file_bytes)
                        st.info(f"Extracted {count} pages, {len(text):,} characters")
                    elif ext == ".docx":
                        text, count = extract_docx_text(file_bytes)
                        st.info(f"Extracted {count} paragraphs, {len(text):,} characters")

                with st.spinner("Sending to GPT-4o for analysis..."):
                    analysis = analyze_text_api(text, client)

            # Display results
            st.markdown("---")
            st.markdown(f"### Analysis: {filename}")
            st.markdown(analysis)

            # Download button
            md_content = f"# DocForge Analysis: {filename}\n\n{analysis}\n"
            base_name = os.path.splitext(filename)[0]
            st.download_button(
                label="Download Analysis (.md)",
                data=md_content,
                file_name=f"{base_name}_analysis.md",
                mime="text/markdown",
            )

        except openai.AuthenticationError:
            st.error("Invalid API key. Please check your OpenAI API key.")
        except openai.RateLimitError:
            st.error("Rate limit hit. Please wait a moment and try again.")
        except openai.APIError as e:
            st.error(f"API error: {e}")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()
