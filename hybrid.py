import gradio as gr
from transformers import pipeline
from bert_score import score as bert_score
import re
import nltk
import fitz  # pymupdf for PDF
import docx  # python-docx for DOC
import requests
import yake
from fpdf import FPDF
import os
from bs4 import BeautifulSoup
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import sent_tokenize
from functools import lru_cache
import hashlib

# ─── Summary Cache ─────────────────────────────────────────
_summary_cache = {}

def get_cache_key(text, model_name, max_len, min_len):
    content   = f"{model_name}_{max_len}_{min_len}_{text[:200]}"
    return hashlib.md5(content.encode()).hexdigest()

def cached_summarize_chunk(model_pipeline, chunk, model_name, max_len, min_len):
    key = get_cache_key(chunk, model_name, max_len, min_len)
    if key in _summary_cache:
        print(f"⚡ Cache hit for {model_name}")
        return _summary_cache[key]
    result = summarize_chunk(model_pipeline, chunk, model_name, max_len, min_len)
    _summary_cache[key] = result
    return result

# ─── Load Models ───────────────────────────────────────────
print("⏳ Loading models... please wait")

import torch

device = 0 if torch.cuda.is_available() else -1
print(f"🖥️ Using: {'GPU' if device == 0 else 'CPU'}")

models = {
    "DistilBART": pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-6-6",
        device=device,
        torch_dtype=torch.float16 if device == 0 else torch.float32
    ),
    "T5-Small": pipeline(
        "summarization",
        model="t5-small",
        device=device,
        torch_dtype=torch.float16 if device == 0 else torch.float32
    ),
    "PEGASUS-Small": pipeline(
        "summarization",
        model="google/pegasus-cnn_dailymail",
        device=device,
        torch_dtype=torch.float16 if device == 0 else torch.float32
    ),
}
print("✅ Models loaded!")

# ─── Extract Text From PDF ─────────────────────────────────
def extract_from_pdf(file_path):
    try:
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        if not text.strip():
            return None, "❌ PDF appears to be empty or scanned (no extractable text)."
        return text.strip(), None
    except Exception as e:
        return None, f"❌ Error reading PDF: {str(e)}"

# ─── Extract Text From DOC/DOCX ────────────────────────────
def extract_from_docx(file_path):
    try:
        doc = docx.Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        if not text.strip():
            return None, "❌ Document appears to be empty."
        return text.strip(), None
    except Exception as e:
        return None, f"❌ Error reading document: {str(e)}"

# ─── Extract Text From URL ─────────────────────────────────
def extract_from_url(url):
    try:
        # Validate URL format
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted tags
        for tag in soup(["script", "style", "nav", "footer",
                          "header", "aside", "form", "button"]):
            tag.decompose()

        # Extract main content
        # Try article tag first, then main, then body
        main_content = (
            soup.find("article") or
            soup.find("main") or
            soup.find("div", class_=re.compile(r"content|article|post|body", re.I)) or
            soup.find("body")
        )

        if main_content:
            text = main_content.get_text(separator=" ", strip=True)
        else:
            text = soup.get_text(separator=" ", strip=True)

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        if len(text.split()) < 50:
            return None, "❌ Could not extract enough text from this URL."

        return text, None

    except requests.exceptions.ConnectionError:
        return None, "❌ Could not connect. Please check the URL."
    except requests.exceptions.Timeout:
        return None, "❌ Request timed out. Please try again."
    except requests.exceptions.HTTPError as e:
        return None, f"❌ HTTP Error: {str(e)}"
    except Exception as e:
        return None, f"❌ Error extracting URL: {str(e)}"

# ─── Chunker ───────────────────────────────────────────────
def chunk_text(text, chunk_size=200):
    sentences = sent_tokenize(text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current.split()) + len(sentence.split()) <= chunk_size:
            current += " " + sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence
    if current:
        chunks.append(current.strip())
    return chunks

# ─── Summarize One Chunk ───────────────────────────────────
def summarize_chunk(model_pipeline, chunk, model_name, max_len, min_len):
    input_text = "summarize: " + chunk if model_name == "T5" else chunk
    if model_name == "PEGASUS":
        words = input_text.split()
        input_text = " ".join(words[:400])
    result = model_pipeline(
        input_text,
        max_length=max_len,
        min_length=min_len,
        do_sample=False,
        truncation=True
    )
    return result[0]['summary_text']

# ─── Pick Best Summary Using BERTScore ─────────────────────
from rouge_score import rouge_scorer as rs

def pick_best_summary(original_text, summaries):
    scorer     = rs.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    best_model = None
    best_score = -1
    best_f1    = 0

    for model_name, summary in summaries.items():
        if not summary.strip():
            continue
        scores   = scorer.score(original_text, summary)
        combined = (
            scores['rouge1'].fmeasure +
            scores['rouge2'].fmeasure +
            scores['rougeL'].fmeasure
        ) / 3
        if combined > best_score:
            best_score = combined
            best_model = model_name
            best_f1    = combined

    if best_model is None:
        best_model = list(summaries.keys())[0]
        best_f1    = 0.0

    return summaries[best_model], best_model, round(best_f1, 4)
# ─── Fix Incomplete Sentences ──────────────────────────────
def fix_incomplete_sentences(text):
    sentences = sent_tokenize(text.strip())
    clean_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence.split()) < 5:
            continue
        if sentence[0].islower():
            continue
        if sentence.endswith('...'):
            sentence = sentence[:-3].strip()
            if not sentence[-1] in '.!?':
                continue
        if not sentence[-1] in '.!?':
            sentence = sentence + '.'
        clean_sentences.append(sentence)
    return ' '.join(clean_sentences)

# ─── Detect and Extract Headings ───────────────────────────
def extract_headings_and_sections(text):
    """
    Detects headings in text and splits content into sections.
    Handles: ALL CAPS headings, numbered headings, markdown headings
    """
    sections = []
    
    # Patterns to detect headings
    heading_patterns = [
        r'^#{1,6}\s+(.+)$',                    # Markdown: # Heading
        r'^([A-Z][A-Z\s]{3,})$',               # ALL CAPS HEADING
        r'^(\d+[\.\)]\s+[A-Z].+)$',            # 1. Numbered Heading
        r'^([A-Z][a-z]+(?:\s[A-Z][a-z]+)*):$', # Title Case Heading:
        r'^(Chapter\s+\d+.*)$',                 # Chapter headings
        r'^(Section\s+\d+.*)$',                 # Section headings
        r'^(Part\s+\d+.*)$',                    # Part headings
    ]
    
    lines        = text.split('\n')
    current_heading = "Introduction"
    current_content = []
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
            
        is_heading = False
        for pattern in heading_patterns:
            match = re.match(pattern, stripped, re.MULTILINE)
            if match:
                # Save previous section before starting new one
                content_text = ' '.join(current_content).strip()
                if content_text and len(content_text.split()) >= 5:
                    sections.append({
                        "heading": current_heading,
                        "content": content_text
                    })
                # Clean heading — remove # symbols
                current_heading = re.sub(r'^#+\s*', '', stripped).strip()
                current_content = []
                is_heading      = True
                break

        if not is_heading:
            current_content.append(stripped)
    
    content_text = ' '.join(current_content).strip()
    if content_text and len(content_text.split()) >= 5:
        sections.append({
            "heading": current_heading,
            "content": content_text
        })

    # Only return sections if multiple found
    return sections if len(sections) > 1 else None
# ─── Summarize Section by Section ──────────────────────────
def summarize_with_headings(text, word_limit, output_format, tolerance):
    """
    Summarizes each section separately under its heading
    """
    sections = extract_headings_and_sections(text)
    
    if not sections:
        return None  # No headings found — use normal summarizer
    
    total_words    = len(text.split())
    words_per_section = max(25, word_limit // len(sections))
    
    final_output = ""
    all_stats    = []
    
    for section in sections:
        heading = section['heading'].strip()
        content = section['content'].strip()
        
        if len(content.split()) < 8:
            # Too short to summarize — include as is
            if output_format == "Bullet Points":
                final_output += f"\n### {heading}\n• {content}\n"
            else:
                final_output += f"\n### {heading}\n{content}\n"
            continue
        
        # Summarize this section
        chunks        = chunk_text(content)
        per_chunk_lim = max(30, words_per_section // max(1, len(chunks)))
        min_len       = max(10, per_chunk_lim // 2)
        
        section_summaries = {name: [] for name in models}
        for chunk in chunks:
            for model_name, model_pipeline in models.items():
                summary = summarize_chunk(
                    model_pipeline, chunk, model_name,
                    max_len=per_chunk_lim,
                    min_len=min_len
                )
                section_summaries[model_name].append(summary)
        
        combined = {
            name: " ".join(parts)
            for name, parts in section_summaries.items()
        }
        
        best, best_model, f1 = pick_best_summary(content, combined)
        best = fix_incomplete_sentences(best)
        best = enforce_word_limit(best, content, words_per_section, tolerance=int(tolerance))
        best = fix_incomplete_sentences(best)
        
        # Format section
        if output_format == "Bullet Points":
            sentences  = sent_tokenize(best.strip())
            bullet_pts = "\n".join(f"• {s.strip()}" for s in sentences if s.strip() and len(s.split())>3)
            final_output += f"\n### {heading}\n{bullet_pts}\n"
        else:
            final_output += f"\n### {heading}\n{best}\n"
        
        all_stats.append(f"{heading}: {best_model} (F1: {f1})")
    
    stats = (
        f"📊 Original  : {total_words} words\n"
        f"🎯 Requested : {word_limit} words\n"
        f"✅ Sections  : {len(sections)}\n"
        f"🤖 Models Used:\n" +
        "\n".join(f"   {s}" for s in all_stats)
    )
    
    return final_output.strip(), stats

# ─── Smart Word Enforcer ───────────────────────────────────
def enforce_word_limit(summary, original_text, word_limit, tolerance=2):
    sentences = sent_tokenize(summary.strip())
    result_sentences = []
    current_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current_count + sentence_words <= word_limit + tolerance:
            result_sentences.append(sentence)
            current_count += sentence_words
        else:
            break

    result = ' '.join(result_sentences)
    current_count = len(result.split())

    if current_count < word_limit - tolerance:
        orig_sentences = sent_tokenize(original_text.strip())
        result_lower = result.lower()
        for sentence in orig_sentences:
            sentence = sentence.strip()
            sentence_words = len(sentence.split())
            if sentence.lower() in result_lower:
                continue
            if sentence_words < 5:
                continue
            if current_count + sentence_words <= word_limit + tolerance:
                result += ' ' + sentence
                result_lower = result.lower()
                current_count += sentence_words
            if current_count >= word_limit - tolerance:
                break

    return result.strip()

# ─── Convert to Bullet Points ──────────────────────────────
def to_bullet_points(summary_text):
    sentences = sent_tokenize(summary_text.strip())
    points = ""
    for i, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if sentence:
            if not sentence[-1] in '.!?':
                sentence += '.'
            points += f"{i+1}. {sentence}\n"
    return points.strip()

# ─── Save Summary as TXT ───────────────────────────────────
def save_as_txt(summary, keywords):
    if not summary or not summary.strip():
        return None
    # Clean markdown bold markers
    clean_summary  = re.sub(r'\*\*(.*?)\*\*', r'\1', summary)
    clean_keywords = re.sub(r'\*\*(.*?)\*\*', r'\1', keywords) if keywords else ""

    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary_output.txt")
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("=" * 50 + "\n")
            f.write("     HYBRID TEXT SUMMARIZER OUTPUT\n")
            f.write("=" * 50 + "\n\n")
            f.write("SUMMARY:\n")
            f.write("-" * 50 + "\n")
            # ✅ Format heading sections properly in TXT
        lines = clean_summary.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                f.write("\n")
                continue
            if line.startswith('###'):
                heading_text = line.replace('###', '').strip()
                f.write("\n" + "=" * 40 + "\n")
                f.write(f"  {heading_text.upper()}\n")
                f.write("=" * 40 + "\n")
            else:
                f.write(line + "\n")
        f.write("\n")
        f.write("KEYWORDS:\n")
        f.write("-" * 50 + "\n")
        f.write(clean_keywords + "\n")
        print(f"✅ TXT saved to: {file_path}")
        return file_path
    except Exception as e:
        print(f"❌ TXT save error: {e}")
        return None
# ─── Save Summary as PDF ───────────────────────────────────
def save_as_pdf(summary, keywords, stats):
    if not summary or not summary.strip():
        return None

    clean_summary  = re.sub(r'\*\*(.*?)\*\*', r'\1', summary)
    clean_keywords = re.sub(r'\*\*(.*?)\*\*', r'\1', keywords) if keywords else ""
    clean_stats    = stats if stats else ""

    # ✅ Remove emojis — FPDF can't render them
    def remove_emojis(text):
        return re.sub(r'[^\x00-\x7F]+', '', text)

    clean_summary  = remove_emojis(clean_summary)
    clean_keywords = remove_emojis(clean_keywords)
    clean_stats    = remove_emojis(clean_stats)

    try:
        pdf = FPDF()
        pdf.add_page()

        # ── Title ──────────────────────────────────────
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_fill_color(52, 152, 219)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 12, "HYBRID TEXT SUMMARIZER OUTPUT",
                 fill=True,  align="C",new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

        # ── Stats ──────────────────────────────────────
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(52, 152, 219)
        pdf.cell(0, 8, "Summary Stats:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(52, 152, 219)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        for line in clean_stats.split("\n"):
            line = line.strip()
            if line:
                pdf.cell(0, 7, line, ln=True)
        pdf.ln(4)

        # ── Summary ────────────────────────────────────
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(52, 152, 219)
        pdf.cell(0, 8, "Summary:", new_x="LMARGIN", new_y="NEXT")
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(0, 0, 0)
        # ✅ Handle heading-wise sections in PDF
        lines = clean_summary.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                pdf.ln(3)
                continue
            if line.startswith('###'):
                # Section heading
                heading_text = line.replace('###', '').strip()
                pdf.set_font("Helvetica", "B", 12)
                pdf.set_text_color(52, 152, 219)
                pdf.ln(3)
                pdf.cell(0, 8, heading_text,
                         new_x="LMARGIN", new_y="NEXT")
                pdf.set_draw_color(200, 200, 200)
                pdf.line(10, pdf.get_y(), 200, pdf.get_y())
                pdf.ln(1)
                pdf.set_text_color(0, 0, 0)
            elif line.startswith('•'):
                # Bullet point
                pdf.set_font("Helvetica", "", 10)
                pdf.multi_cell(0, 6, line)
            else:
                # Normal text
                pdf.set_font("Helvetica", "", 11)
                pdf.multi_cell(0, 7, line)
        pdf.ln(4)

        # ── Keywords ───────────────────────────────────
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(52, 152, 219)
        pdf.cell(0, 8, "Keywords:", new_x="LMARGIN", new_y="NEXT")
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 7, clean_keywords)

        # Save in same folder as your script — always works
        file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary_output.pdf")
        pdf.output(file_path)
        print(f"✅ PDF saved to: {file_path}")
        return file_path

    except Exception as e:
        print(f"❌ PDF save error: {e}")
        return None

# ─── Download Handler ──────────────────────────────────────
def download_summary(summary, keywords, stats, file_format):
    # Handle empty summary
    if not summary or not str(summary).strip():
        return None, "❌ No summary found. Please summarize first."

    # Convert to string safely
    summary  = str(summary).strip()
    keywords = str(keywords).strip() if keywords else ""
    stats    = str(stats).strip()    if stats    else ""

    try:
        if file_format == "PDF":
            path = save_as_pdf(summary, keywords, stats)
            if path:
                return path, "✅ PDF saved to Desktop!"
            return None, "❌ PDF generation failed. Check console."
        else:
            path = save_as_txt(summary, keywords)
            if path:
                return path, "✅ TXT saved to Desktop!"
            return None, "❌ TXT generation failed. Check console."
    except Exception as e:
        return None, f"❌ Save error: {str(e)}"

# ─── History Storage ───────────────────────────────────────
import json
from datetime import datetime

HISTORY_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "summary_history.json"
)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_to_history(summary, keywords, stats, source="Text"):
    history = load_history()
    clean_summary  = re.sub(r'\*\*(.*?)\*\*', r'\1', summary)
    clean_keywords = re.sub(r'\*\*(.*?)\*\*', r'\1', keywords) if keywords else ""
    entry = {
        "id"       : len(history) + 1,
        "date"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source"   : source,
        "summary"  : clean_summary,
        "keywords" : clean_keywords,
        "stats"    : stats if stats else ""
    }
    history.append(entry)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    return entry

def delete_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return []

def get_history_table():
    history = load_history()
    if not history:
        return []
    return [
        [h['id'], h['date'], h['source'],
         h['summary'][:80] + "..." if len(h['summary']) > 80 else h['summary']]
        for h in history
    ]

def view_history_entry(selected_index):
    history = load_history()
    if not history or selected_index is None:
        return "", "", ""
    try:
        idx = int(selected_index) - 1
        if 0 <= idx < len(history):
            entry = history[idx]
            return entry['summary'], entry['keywords'], entry['stats']
    except:
        pass
    return "", "", ""

def download_history_entry(selected_index, file_format):
    history = load_history()
    if not history or selected_index is None:
        return None, "❌ Please select an entry first."
    try:
        idx = int(selected_index) - 1
        if 0 <= idx < len(history):
            entry = history[idx]
            if file_format == "PDF":
                path = save_as_pdf(entry['summary'], entry['keywords'], entry['stats'])
                return path, f"✅ Entry #{entry['id']} saved as PDF!"
            else:
                path = save_as_txt(entry['summary'], entry['keywords'])
                return path, f"✅ Entry #{entry['id']} saved as TXT!"
    except Exception as e:
        return None, f"❌ Error: {str(e)}"
    return None, "❌ Invalid selection."

# ─── Extract & Highlight Keywords ─────────────────────────
def extract_keywords(text, max_keywords=10):
    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=2,           # up to 2-word phrases
        top=max_keywords
    )
    keywords = kw_extractor.extract_keywords(text)
    # Return just the keyword strings
    return [kw[0].lower() for kw in keywords]

def highlight_keywords(summary_text, keywords):
    """Wrap keywords in ** ** so Gradio renders them bold"""
    highlighted = summary_text
    for kw in keywords:
        # Case-insensitive replacement with bold markdown
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        highlighted = pattern.sub(lambda m: f"**{m.group()}**", highlighted)
    return highlighted

# ─── Core Summarizer ───────────────────────────────────────
def run_summarizer(text, word_limit, output_format, tolerance, progress=None):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    total_words = len(text.split())

    if word_limit >= total_words:
        return f"❌ Word limit ({int(word_limit)}) must be less than total words ({total_words}).", "", "", ""
    if word_limit < 10:
        return "❌ Word limit must be at least 10.", "", "", ""

    # ✅ Step 1 — Try heading-aware summarization
    if progress: progress(0.1, desc="🔍 Detecting headings...")

    heading_result = None
    try:
        heading_result = summarize_with_headings(
            text, int(word_limit), output_format, tolerance
        )
    except Exception as e:
        print(f"⚠️ Heading detection failed: {e}")
        heading_result = None

    if heading_result is not None:
        if progress: progress(0.9, desc="✅ Heading-wise summary done!")
        formatted, stats = heading_result

        clean_for_keywords = re.sub(r'^##\s+.+$', '', formatted, flags=re.MULTILINE)
        clean_for_keywords = re.sub(r'\*\*(.*?)\*\*', r'\1', clean_for_keywords)
        keywords           = extract_keywords(clean_for_keywords.strip())

        lines = formatted.split('\n')
        highlighted_lines = []
        for line in lines:
            if line.startswith('##'):
                highlighted_lines.append(line)
            else:
                highlighted_lines.append(highlight_keywords(line, keywords))
        highlighted = '\n'.join(highlighted_lines)

        keywords_display = "🔑 **Keywords:** " + ", ".join(keywords)
        comparison       = "✅ Heading-wise summarization used."
        return highlighted, keywords_display, stats, comparison

    # ✅ Step 2 — Normal summarization with parallel execution
    if progress: progress(0.2, desc="📄 No headings found, using normal summarization...")

    chunks          = chunk_text(text)
    per_chunk_limit = max(60, int(word_limit) // len(chunks))
    min_len         = max(20, per_chunk_limit // 2)

    final_summaries = {name: [] for name in models}
    lock            = threading.Lock()
    total_tasks     = len(chunks) * len(models)
    completed_count = [0]

    def process_one(args):
        chunk, model_name  = args
        model_pipeline     = models[model_name]
        try:
            result = cached_summarize_chunk(
                model_pipeline, chunk, model_name,
                max_len=per_chunk_limit,
                min_len=min_len
            )
        except Exception as e:
            print(f"⚠️ {model_name} failed: {e}")
            result = ""

        with lock:
            completed_count[0] += 1
            if progress:
                progress(
                    0.2 + (0.6 * completed_count[0] / total_tasks),
                    desc=f"✅ {model_name} {completed_count[0]}/{total_tasks}"
                )
        return model_name, result

    tasks = [
        (chunk, model_name)
        for chunk in chunks
        for model_name in models.keys()
    ]

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(process_one, tasks))

    for model_name in models.keys():
        final_summaries[model_name] = [
            result
            for mn, result in results
            if mn == model_name
        ]

    # ✅ Step 3 — Pick best and format
    combined             = {name: " ".join(parts) for name, parts in final_summaries.items()}
    best, best_model, f1 = pick_best_summary(text, combined)
    best                 = fix_incomplete_sentences(best)
    best                 = enforce_word_limit(best, text, int(word_limit), tolerance=int(tolerance))
    best                 = fix_incomplete_sentences(best)

    keywords         = extract_keywords(best)
    highlighted      = highlight_keywords(best, keywords)
    keywords_display = "🔑 **Keywords:** " + ", ".join(keywords)

    if output_format == "Bullet Points":
        formatted = to_bullet_points(highlighted)
    else:
        formatted = highlighted

    actual_count = len(best.split())
    stats = (
        f"📊 Original  : {total_words} words\n"
        f"🎯 Requested : {int(word_limit)} words\n"
        f"✅ Actual    : {actual_count} words\n"
        f"🤖 Best Model: {best_model}\n"
        f"🏆 Accuracy  : {f1} ROUGE Score"
    )

    comparison = ""
    for model_name, parts in combined.items():
        comparison += f"── {model_name} ──\n{parts}\n\n"

    if progress: progress(1.0, desc="✅ Done!")
    return formatted, keywords_display, stats, comparison.strip()

# ─── Tab 1: Paste Text ─────────────────────────────────────
def summarize_from_text(text, word_limit, output_format, tolerance):
    if not text.strip():
        return "❌ Please paste some text first.", "", "", ""
    summary, keywords, stats, comparison = run_summarizer(text, word_limit, output_format, tolerance)
    save_to_history(summary, keywords, stats, source="Pasted Text")
    return summary, keywords, stats, comparison
# ─── Tab 2: PDF / DOCX File ────────────────────────────────
def summarize_from_file(file, word_limit, output_format, tolerance):
    if file is None:
        return "❌ Please upload a file.", "", "", ""

    file_path = file.name
    file_ext = file_path.lower().split('.')[-1]

    if file_ext == "pdf":
        text, error = extract_from_pdf(file_path)
    elif file_ext in ["docx", "doc"]:
        text, error = extract_from_docx(file_path)
    else:
        return "❌ Unsupported file type. Please upload a PDF or DOCX file.", "", "", ""

    if error:
        return error, "", "", ""

    preview = text  # ✅ show full extracted text with scroll
    summary, keywords, stats, comparison = run_summarizer(text, word_limit, output_format, tolerance)
    save_to_history(summary, keywords, stats, source=f"File: {file_path.split(chr(92))[-1]}")
    return preview, summary, keywords, stats, comparison

# ─── Tab 3: URL ────────────────────────────────────────────
def summarize_from_url(url, word_limit, output_format, tolerance):
    if not url.strip():
        return "❌ Please enter a URL.", "", "", ""

    text, error = extract_from_url(url)
    if error:
        return error, "", "", ""

    preview = text[:500] + "..." if len(text) > 500 else text
    summary, keywords, stats, comparison = run_summarizer(text, word_limit, output_format, tolerance)
    save_to_history(summary, keywords, stats, source=f"URL: {url[:50]}")
    return preview, summary, keywords, stats, comparison

# ─── Live Word Count ───────────────────────────────────────
def update_word_info(text):
    if not text.strip():
        return "Paste your text above to see word count"
    total = len(text.split())
    return (
        f"📊 Total words: {total}  |  "
        f"Short: {total//6}  |  "
        f"Medium: {total//4}  |  "
        f"Detailed: {total//2}"
    )

# ─── Shared Settings Panel ─────────────────────────────────
def settings_panel():
    word_limit = gr.Slider(
        minimum=10, maximum=500,
        value=100, step=5,
        label="🎯 Word Limit"
    )
    output_format = gr.Radio(
        choices=["Paragraph", "Bullet Points"],
        value="Paragraph",
        label="📝 Output Format"
    )
    tolerance = gr.Radio(
        choices=["0", "2", "5", "10"],
        value="2",
        label="⚙️ Word Tolerance (±)"
    )
    return word_limit, output_format, tolerance

# ─── Gradio UI ─────────────────────────────────────────────
with gr.Blocks(title="🤖 Hybrid Text Summarizer") as app:

    gr.Markdown("""
    # 🤖 Hybrid Text Summarizer
    ### Powered by BART + PEGASUS + T5 with BERTScore ranking
    Summarize from **pasted text**, **PDF/DOCX files**, or **any webpage URL**!
    """)

    # ── Tabs ──────────────────────────────────────────────
    with gr.Tabs():

        # ── Tab 1: Paste Text ──────────────────────────────
        with gr.Tab("📝 Paste Text"):
            with gr.Row():
                with gr.Column(scale=2):
                    text_input = gr.Textbox(
                        lines=12,
                        placeholder="Paste your text here...",
                        label="📄 Input Text"
                    )
                    word_info = gr.Markdown("Paste your text above to see word count")
                    text_input.change(
                        fn=update_word_info,
                        inputs=text_input,
                        outputs=word_info
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Settings")
                    wl1, of1, tol1 = settings_panel()
                    btn1 = gr.Button("✨ Summarize Now", variant="primary", size="lg")
                    clr1 = gr.Button("🗑️ Clear", size="sm")

            gr.Markdown("---")
            with gr.Row():
                with gr.Column(scale=2):
                    out1 = gr.Markdown(label="✅ Your Summary")
                    keywords1 = gr.Markdown(label="🔑 Keywords")
                with gr.Column(scale=1):
                    stats1 = gr.Textbox(lines=7, label="📊 Summary Stats")
            with gr.Accordion("🔍 Compare All Model Outputs", open=False):
                comp1 = gr.Textbox(lines=10, label="All Models Side by Side")
            # ── Save Section ──────────────────────────────
            gr.Markdown("---")
            gr.Markdown("### 💾 Save Summary")
            with gr.Row():
                with gr.Column(scale=1):
                    fmt1 = gr.Radio(
                    choices=["PDF", "TXT"],
                    value="PDF",
                    label="📄 Save Format"
            )
                with gr.Column(scale=1):
                    save_btn1 = gr.Button("💾 Download Summary", variant="secondary")
                with gr.Column(scale=2):
                    save_msg1 = gr.Markdown()
            download1 = gr.File(label="📥 Download File", visible=True)

            # Store summary/keywords/stats for saving
            saved_summary1 = gr.State("")
            saved_keywords1 = gr.State("")
            saved_stats1 = gr.State("")

            # Update saved state when summary is generated
           

            save_btn1.click(
                fn=download_summary,
                inputs=[saved_summary1, saved_keywords1, saved_stats1, fmt1],
                outputs=[download1, save_msg1]
            )
            gr.Examples(
                examples=[
                    ["Artificial intelligence is rapidly transforming the way we live and work. From self-driving cars to medical diagnostics, AI systems are being deployed across industries to automate complex tasks and improve efficiency. Machine learning models can now analyze vast amounts of data in seconds, identifying patterns that would take humans years to discover. However, this rapid growth also raises ethical questions about job displacement, privacy, and bias in automated decision-making.", 60, "Paragraph", "2"],
                    ["Climate change is one of the most pressing challenges of our time. Rising global temperatures, caused primarily by human activities such as burning fossil fuels and deforestation, are leading to more frequent and severe weather events. Sea levels are rising, threatening coastal communities around the world. Scientists warn that without significant reductions in greenhouse gas emissions, the consequences could be catastrophic.", 50, "Bullet Points", "2"],
                ],
                inputs=[text_input, wl1, of1, tol1],
                label="📌 Try These Examples"
            )

            btn1.click(
                fn=summarize_from_text,
                inputs=[text_input, wl1, of1, tol1],
                outputs=[out1, keywords1, stats1, comp1],
                show_progress=True
            ).then(
                fn=lambda s, k, st: (s, k, st),
                inputs=[out1, keywords1, stats1],
                outputs=[saved_summary1, saved_keywords1, saved_stats1]
            )
            clr1.click(
                fn=lambda: ("", "", "", "", "Paste your text above to see word count"),
                outputs=[text_input, out1, keywords1, stats1, word_info]
            )

        # ── Tab 2: Upload File ─────────────────────────────
        with gr.Tab("📂 Upload PDF / DOCX"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(
                        label="📂 Upload PDF or DOCX File",
                        file_types=[".pdf", ".docx", ".doc"]
                    )
                    extracted_preview = gr.Textbox(
                        lines=10,
                        label="📄 Extracted Text Preview (Scroll to see all)",
                        interactive=False,
                        autoscroll=False
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Settings")
                    wl2, of2, tol2 = settings_panel()
                    btn2 = gr.Button("✨ Summarize Now", variant="primary", size="lg")
                    clr2 = gr.Button("🗑️ Clear", size="sm")

            gr.Markdown("---")
            with gr.Row():
                with gr.Column(scale=2):
                    out2 = gr.Markdown(label="✅ Your Summary")
                    keywords2 = gr.Markdown(label="🔑 Keywords")
                with gr.Column(scale=1):
                    stats2 = gr.Textbox(lines=7, label="📊 Summary Stats")
            with gr.Accordion("🔍 Compare All Model Outputs", open=False):
                comp2 = gr.Textbox(lines=10, label="All Models Side by Side")
            # ── Save Section ──────────────────────────────
            gr.Markdown("---")
            gr.Markdown("### 💾 Save Summary")
            with gr.Row(scale=1):
                with gr.Column(scale=1):
                    fmt2 = gr.Radio(
                        choices=["PDF", "TXT"],
                        value="PDF",
                        label="📄 Save Format",  
                )
                    with gr.Column(scale=1):
                        save_btn2 = gr.Button("💾 Download Summary", variant="secondary")
                    with gr.Column(scale=2):
                        save_msg2 = gr.Markdown()

# ✅ Define FIRST
            download2 = gr.File(label="📥 Download File", visible=True)

            saved_summary2 = gr.State("")
            saved_keywords2 = gr.State("")
            saved_stats2 = gr.State("")

# Then the click handler AFTER
            save_btn2.click(
                fn=download_summary,
                inputs=[saved_summary2, saved_keywords2, saved_stats2, fmt2],
                outputs=[download2, save_msg2]
            )
            btn2.click(
                fn=summarize_from_file,
                inputs=[file_input, wl2, of2, tol2],
                outputs=[extracted_preview, out2, keywords2, stats2, comp2],
                show_progress=True
            ).then(
                fn=lambda s, k, st: (s, k, st),
                inputs=[out2, keywords2, stats2],
                outputs=[saved_summary2, saved_keywords2, saved_stats2]
            )
            clr2.click(
                fn=lambda: (None, "", "", "", "", ""),
                outputs=[file_input, extracted_preview, out2, keywords2, stats2, comp2]
            )

        # ── Tab 3: URL ─────────────────────────────────────
        with gr.Tab("🌐 Enter URL"):
            with gr.Row():
                with gr.Column(scale=2):
                    url_input = gr.Textbox(
                        lines=1,
                        placeholder="https://example.com/article",
                        label="🌐 Enter Webpage URL"
                    )
                    url_preview = gr.Textbox(
                        lines=10,
                        label="📄 Extracted Text Preview (Scroll to see all)",
                        interactive=False,
                        autoscroll=False
                    )
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Settings")
                    wl3, of3, tol3 = settings_panel()
                    btn3 = gr.Button("✨ Summarize Now", variant="primary", size="lg")
                    clr3 = gr.Button("🗑️ Clear", size="sm")

            gr.Markdown("---")
            with gr.Row():
                with gr.Column(scale=2):
                    out3 = gr.Textbox(label="✅ Your Summary")
                    keywords3 = gr.Markdown(label="🔑 Keywords")
                with gr.Column(scale=1):
                    stats3 = gr.Textbox(lines=7, label="📊 Summary Stats")
            with gr.Accordion("🔍 Compare All Model Outputs", open=False):
                comp3 = gr.Textbox(lines=10, label="All Models Side by Side")
            
            # ── Save Section ──────────────────────────────
            gr.Markdown("---")
            gr.Markdown("### 💾 Save Summary")
            with gr.Row(scale=1):
                with gr.Column(scale=1):
                    fmt3 = gr.Radio(
                        choices=["PDF", "TXT"],
                        value="PDF",
                        label="📄 Save Format",
                    
                    )
                with gr.Column(scale=1):
                    save_btn3 = gr.Button("💾 Download Summary", variant="secondary")
                with gr.Column(scale=2):
                    save_msg3 = gr.Markdown()

            saved_summary3 = gr.State("")
            saved_keywords3 = gr.State("")
            saved_stats3 = gr.State("")
            download3 = gr.File(label="📥 Download File", visible=True)


# Then click handler AFTER
            save_btn3.click(
                fn=download_summary,
                inputs=[saved_summary3, saved_keywords3, saved_stats3, fmt3],
                outputs=[download1, save_msg3]
            )
            btn3.click(
                fn=summarize_from_url,
                inputs=[url_input, wl3, of3, tol3],
                outputs=[url_preview, out3, keywords3, stats3, comp3],
                show_progress=True
            ).then(
                fn=lambda s, k, st: (s, k, st),
                inputs=[out3, keywords3, stats3],
                outputs=[saved_summary3, saved_keywords3, saved_stats3]
            )
            clr3.click(
                fn=lambda: ("", "", "", "", "", ""),
                outputs=[url_input, url_preview, out3, keywords3, stats3, comp3]
            )
            
        # ── Tab 4: History ────────────────────────────────
        with gr.Tab("📚 Summary History"):

            gr.Markdown("## 📚 Summary History")
            gr.Markdown("View and download all your previous summaries.")

            with gr.Row():
                refresh_btn  = gr.Button("🔄 Refresh History", variant="primary")
                delete_btn   = gr.Button("🗑️ Clear All History", variant="stop")

            # ── History Table ─────────────────────────────
            history_table = gr.Dataframe(
                headers=["#", "Date & Time", "Source", "Summary Preview"],
                datatype=["number", "str", "str", "str"],
                label="📋 All Summaries",
                interactive=False,
                wrap=True
            )

            gr.Markdown("---")
            gr.Markdown("### 👁️ View Selected Entry")

            with gr.Row():
                selected_id = gr.Number(
                    label="Enter # to view",
                    value=1,
                    precision=0
                )
                view_btn = gr.Button("👁️ View", variant="primary")

            with gr.Row():
                with gr.Column(scale=2):
                    history_summary  = gr.Textbox(
                        lines=8,
                        label="📝 Summary",
                        interactive=False
                    )
                    history_keywords = gr.Textbox(
                        lines=2,
                        label="🔑 Keywords",
                        interactive=False
                    )
                with gr.Column(scale=1):
                    history_stats = gr.Textbox(
                        lines=7,
                        label="📊 Stats",
                        interactive=False
                    )

            gr.Markdown("---")
            gr.Markdown("### 💾 Download Selected Entry")
            with gr.Row():
                with gr.Column(scale=1):
                    hist_fmt = gr.Radio(
                        choices=["PDF", "TXT"],
                        value="PDF",
                        label="📄 Format"
                    )
                with gr.Column(scale=1):
                    hist_download_btn = gr.Button(
                        "💾 Download", variant="secondary"
                    )
                with gr.Column(scale=2):
                    hist_download_msg = gr.Markdown()

            hist_download_file = gr.File(
                label="📥 Download File",
                visible=True
            )

            # ── Button Actions ────────────────────────────
            refresh_btn.click(
                fn=get_history_table,
                outputs=[history_table]
            )

            delete_btn.click(
                fn=delete_history,
                outputs=[history_table]
            )

            view_btn.click(
                fn=view_history_entry,
                inputs=[selected_id],
                outputs=[history_summary, history_keywords, history_stats]
            )

            hist_download_btn.click(
                fn=download_history_entry,
                inputs=[selected_id, hist_fmt],
                outputs=[hist_download_file, hist_download_msg]
            )

            # Auto load history on tab open
            history_table.change(
                fn=get_history_table,
                outputs=[history_table]
            )

            app.load(
                fn=get_history_table,
                outputs=[history_table]
            )


# ─── Launch ────────────────────────────────────────────────
if __name__ == "__main__":
    app.launch(share=True, theme=gr.themes.Soft())