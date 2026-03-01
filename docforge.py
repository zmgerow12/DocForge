"""
DocForge — AI-Powered Document Analyzer

Feed it any document (PDF, Word, or image) and get a structured,
intelligent summary with key findings.

Usage:
    python docforge.py                      # Interactive mode
    python docforge.py document.pdf         # Analyze a PDF
    python docforge.py report.docx          # Analyze a Word document
    python docforge.py receipt.png          # Analyze an image
    python docforge.py a.pdf b.docx c.jpg   # Batch analyze multiple files
"""

import sys
import os
import base64
import io
import textwrap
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
MAX_CHARS_PER_CHUNK = 80_000  # ~20k tokens — safe margin for context

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".docx"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/png",   # BMP gets converted to PNG before sending
    ".webp": "image/webp",
}

MAX_IMAGE_DIMENSION = 2048  # OpenAI vision max recommended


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
# Text Extraction
# ---------------------------------------------------------------------------

def extract_pdf_text(file_path: str) -> str:
    """Extract all text from a PDF file."""
    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        if len(pdf.pages) == 0:
            raise ValueError("PDF has no pages.")

        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                pages_text.append(text)

    full_text = "\n\n".join(pages_text)

    if not full_text.strip():
        raise ValueError(
            "No extractable text found. This may be a scanned/image-based PDF. "
            "DocForge currently supports text-based PDFs only."
        )

    return full_text


def extract_docx_text(file_path: str) -> str:
    """Extract all text from a Word document, preserving paragraph/table order."""
    doc = Document(file_path)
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

    return full_text


def extract_text(file_path: str) -> str:
    """Extract text from a supported text document (PDF or DOCX)."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return extract_pdf_text(file_path)
    elif ext == ".docx":
        return extract_docx_text(file_path)
    else:
        raise ValueError(f"Unsupported text format: '{ext}'")


# ---------------------------------------------------------------------------
# Image Pipeline
# ---------------------------------------------------------------------------

def prepare_image(file_path: str) -> tuple[str, str]:
    """Load an image, resize if needed, and return (base64_data, media_type)."""
    ext = os.path.splitext(file_path)[1].lower()
    media_type = IMAGE_MEDIA_TYPES[ext]

    img = Image.open(file_path)

    # Resize if either dimension exceeds the max
    if img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
        ratio = min(MAX_IMAGE_DIMENSION / img.width, MAX_IMAGE_DIMENSION / img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    # Determine output format
    if ext == ".bmp":
        output_format = "PNG"
        media_type = "image/png"
    elif ext in (".jpg", ".jpeg"):
        output_format = "JPEG"
        # Convert RGBA to RGB for JPEG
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


def analyze_image(file_path: str, client: openai.OpenAI) -> str:
    """Send an image to OpenAI's vision API and return the analysis."""
    b64_data, media_type = prepare_image(file_path)

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{b64_data}",
                    },
                },
                {
                    "type": "text",
                    "text": IMAGE_ANALYSIS_PROMPT,
                },
            ],
        }],
    )

    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Text Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Split text into chunks that fit within the API context window."""
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 > max_chars:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # Handle single paragraphs longer than max_chars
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
# OpenAI API Analysis
# ---------------------------------------------------------------------------

def get_client(api_key: str | None = None) -> openai.OpenAI:
    """Create an OpenAI client, prompting for key if needed."""
    key = api_key or os.environ.get("OPENAI_API_KEY")

    if not key:
        print("\n[!] OPENAI_API_KEY not found in environment variables.")
        print("    You can set it permanently in PowerShell with:")
        print('    [System.Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "your-key", "User")')
        print()
        key = input("Enter your OpenAI API key to continue: ").strip()
        if not key:
            print("No API key provided. Exiting.")
            sys.exit(1)

    return openai.OpenAI(api_key=key)


def analyze_single(text: str, client: openai.OpenAI) -> str:
    """Analyze a document that fits in a single API call."""
    prompt = ANALYSIS_PROMPT.format(text=text)

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


def analyze_chunked(chunks: list[str], client: openai.OpenAI) -> str:
    """Analyze a large document by processing chunks then synthesizing."""
    total = len(chunks)
    print(f"    Document is large — processing in {total} parts...")

    chunk_analyses = []
    for i, chunk in enumerate(chunks, 1):
        print(f"    Analyzing part {i}/{total}...", end=" ", flush=True)
        prompt = CHUNK_ANALYSIS_PROMPT.format(
            part_num=i, total_parts=total, text=chunk
        )
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        chunk_analyses.append(f"--- Part {i} ---\n{response.choices[0].message.content}")
        print("done.")

    print("    Synthesizing full analysis...", end=" ", flush=True)
    synthesis_prompt = SYNTHESIS_PROMPT.format(analyses="\n\n".join(chunk_analyses))
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": synthesis_prompt}],
    )
    print("done.")

    return response.choices[0].message.content


def analyze_document(text: str, client: openai.OpenAI) -> str:
    """Route to single or chunked analysis based on text length."""
    chunks = chunk_text(text)
    if len(chunks) == 1:
        return analyze_single(text, client)
    else:
        return analyze_chunked(chunks, client)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_analysis(analysis: str, file_path: str) -> str:
    """Save the analysis as a .md file next to the original document."""
    base = os.path.splitext(file_path)[0]
    output_path = base + "_analysis.md"

    file_name = os.path.basename(file_path)
    header = f"# DocForge Analysis: {file_name}\n\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(analysis)
        f.write("\n")

    return output_path


def print_analysis(analysis: str, file_path: str) -> None:
    """Print the analysis to console with formatting."""
    file_name = os.path.basename(file_path)
    try:
        width = min(os.get_terminal_size().columns, 100)
    except OSError:
        width = 80
    separator = "=" * width

    print(f"\n{separator}")
    print(f"  DOCFORGE ANALYSIS: {file_name}")
    print(f"{separator}\n")
    print(analysis)
    print(f"\n{separator}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def analyze_file(file_path: str, client: openai.OpenAI) -> None:
    """Full pipeline: extract/load, analyze, display, save."""
    file_path = file_path.strip().strip('"').strip("'")

    if not os.path.isfile(file_path):
        print(f"\n[!] Error: File not found: {file_path}")
        return

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        print(f"\n[!] Unsupported file type: '{ext}'")
        print(f"    Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return

    print(f"\n[*] Analyzing: {os.path.basename(file_path)}")

    # --- Image path ---
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        try:
            img = Image.open(file_path)
            print(f"    Image: {img.width}x{img.height} {img.format}")
            img.close()
        except Exception as e:
            print(f"\n[!] Failed to read image: {e}")
            return

        print("    Sending to GPT-4o for visual analysis...", end=" ", flush=True)
        try:
            analysis = analyze_image(file_path, client)
            print("done.")
        except openai.AuthenticationError:
            print("\n[!] API key is invalid. Check your OPENAI_API_KEY.")
            return
        except openai.RateLimitError:
            print("\n[!] Rate limit hit. Wait a moment and try again.")
            return
        except openai.APIError as e:
            print(f"\n[!] API error: {e}")
            return

    # --- Text document path (PDF / DOCX) ---
    else:
        print("    Extracting text...", end=" ", flush=True)

        try:
            text = extract_text(file_path)
        except (FileNotFoundError, ValueError) as e:
            print(f"\n[!] Error: {e}")
            return
        except Exception as e:
            print(f"\n[!] Failed to read document: {e}")
            return

        # Show stats
        char_count = len(text)
        if ext == ".pdf":
            with pdfplumber.open(file_path) as pdf:
                print(f"done. ({len(pdf.pages)} pages, {char_count:,} characters)")
        elif ext == ".docx":
            para_count = text.count("\n\n") + 1
            print(f"done. ({para_count} paragraphs, {char_count:,} characters)")

        print("    Sending to GPT-4o for analysis...", end=" ", flush=True)
        try:
            analysis = analyze_document(text, client)
            if len(chunk_text(text)) == 1:
                print("done.")
        except openai.AuthenticationError:
            print("\n[!] API key is invalid. Check your OPENAI_API_KEY.")
            return
        except openai.RateLimitError:
            print("\n[!] Rate limit hit. Wait a moment and try again.")
            return
        except openai.APIError as e:
            print(f"\n[!] API error: {e}")
            return

    # --- Common output ---
    print_analysis(analysis, file_path)

    try:
        output_path = save_analysis(analysis, file_path)
        print(f"[+] Saved to: {output_path}")
    except OSError as e:
        print(f"[!] Could not save file: {e}")


def interactive_mode(client: openai.OpenAI) -> None:
    """Run an interactive session for analyzing multiple documents."""
    print("\n" + "=" * 60)
    print("  DOCFORGE — AI-Powered Document Analyzer")
    print("=" * 60)
    exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    print(f"\nSupported formats: {exts}")
    print("Enter a file path to analyze it.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            file_path = input("File path> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not file_path:
            continue
        if file_path.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        analyze_file(file_path, client)
        print()


def main() -> None:
    client = get_client()

    if len(sys.argv) > 1:
        for file_path in sys.argv[1:]:
            analyze_file(file_path, client)
    else:
        interactive_mode(client)


if __name__ == "__main__":
    main()
