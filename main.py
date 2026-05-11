import gradio as gr
from transformers import pipeline
from bert_score import score as bert_score
import re

# ─── Load Models ───────────────────────────────────────────
print("⏳ Loading models... please wait")

models = {
    "BART":    pipeline("summarization", model="facebook/bart-large-cnn"),
    "PEGASUS": pipeline("summarization", model="google/pegasus-xsum"),
    "T5":      pipeline("summarization", model="t5-base"),
}
print("✅ Models loaded!")

# ─── Chunker ───────────────────────────────────────────────
def chunk_text(text, chunk_size=400):
    sentences = re.split(r'(?<=[.!?]) +', text)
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
    
    # PEGASUS has max 512 tokens — truncate input to be safe
    if model_name == "PEGASUS":
        words = input_text.split()
        input_text = " ".join(words[:400])  # safe limit for PEGASUS
    
    result = model_pipeline(
        input_text,
        max_length=max_len,
        min_length=min_len,
        do_sample=False,
        truncation=True        # ✅ auto truncate if still too long
    )
    return result[0]['summary_text']

# ─── Pick Best Summary Using BERTScore ─────────────────────
def pick_best_summary(original_text, summaries):
    candidates = list(summaries.values())
    references = [original_text] * len(candidates)
    P, R, F1 = bert_score(candidates, references, lang="en", verbose=False)
    best_idx = F1.argmax().item()
    best_model = list(summaries.keys())[best_idx]
    return candidates[best_idx], best_model, round(F1[best_idx].item(), 4)

# ─── Exact Word Enforcer ───────────────────────────────────
def enforce_word_limit(summary, original_text, word_limit, tolerance=2):
    words = summary.split()
    current_count = len(words)

    # Trim if too long
    if current_count > word_limit + tolerance:
        trimmed = " ".join(words[:word_limit])
        last_punct = max(trimmed.rfind('.'), trimmed.rfind('!'), trimmed.rfind('?'))
        if last_punct != -1:
            summary = trimmed[:last_punct + 1]
        else:
            summary = trimmed
        words = summary.split()
        current_count = len(words)

    # Expand if too short
    if current_count < word_limit - tolerance:
        orig_sentences = re.split(r'(?<=[.!?]) +', original_text.strip())
        summary_lower = summary.lower()
        for sentence in orig_sentences:
            sentence = sentence.strip()
            if sentence.lower() not in summary_lower and len(sentence.split()) > 3:
                candidate = summary + " " + sentence
                candidate_count = len(candidate.split())
                if candidate_count <= word_limit + tolerance:
                    summary = candidate
                    summary_lower = summary.lower()
                    current_count = candidate_count
                elif current_count < word_limit - tolerance:
                    needed = word_limit - current_count
                    extra_words = " ".join(sentence.split()[:needed])
                    summary = summary + " " + extra_words + "..."
                    current_count = len(summary.split())
                    break
                if current_count >= word_limit - tolerance:
                    break
    return summary.strip()

# ─── Convert to Bullet Points ──────────────────────────────
def to_bullet_points(summary_text):
    sentences = re.split(r'(?<=[.!?]) +', summary_text.strip())
    points = ""
    for i, sentence in enumerate(sentences):
        if sentence.strip():
            points += f"{i+1}. {sentence.strip()}\n"
    return points.strip()

# ─── Main Summarizer Function ──────────────────────────────
def hybrid_summarize(text, word_limit, output_format, tolerance):
    # Input validation
    if not text.strip():
        return "❌ Please paste some text first.", "", "", ""

    total_words = len(text.split())

    if word_limit >= total_words:
        return f"❌ Word limit ({int(word_limit)}) must be less than total words ({total_words}).", "", "", ""

    if word_limit < 10:
        return "❌ Word limit must be at least 10.", "", "", ""

    chunks = chunk_text(text)
    per_chunk_limit = max(50, int(word_limit) // len(chunks))
    min_len = max(20, per_chunk_limit // 2)

    final_summaries = {name: [] for name in models}

    for i, chunk in enumerate(chunks):
        for model_name, model_pipeline in models.items():
            summary = summarize_chunk(
                model_pipeline, chunk, model_name,
                max_len=per_chunk_limit,
                min_len=min_len
            )
            final_summaries[model_name].append(summary)

    combined = {name: " ".join(parts) for name, parts in final_summaries.items()}
    best, best_model, f1_score = pick_best_summary(text, combined)
    best = enforce_word_limit(best, text, int(word_limit), tolerance=int(tolerance))

    # Format
    if output_format == "Bullet Points":
        formatted = to_bullet_points(best)
    else:
        formatted = best

    actual_count = len(best.split())
    stats = (
        f"📊 Original  : {total_words} words\n"
        f"🎯 Requested : {int(word_limit)} words\n"
        f"✅ Actual    : {actual_count} words\n"
        f"🤖 Best Model: {best_model}\n"
        f"🏆 Accuracy  : {f1_score} BERTScore F1"
    )

    # All 3 model outputs for comparison
    comparison = ""
    for model_name, parts in combined.items():
        comparison += f"── {model_name} ──\n{parts}\n\n"

    return formatted, stats, comparison.strip()

# ─── Gradio UI ─────────────────────────────────────────────
def update_word_info(text):
    """Dynamically show word count and suggestions as user types"""
    if not text.strip():
        return "Paste your text above to see word count"
    total = len(text.split())
    return (
        f"📊 Total words: {total}  |  "
        f"Short: {total//6}  |  "
        f"Medium: {total//4}  |  "
        f"Detailed: {total//2}"
    )

with gr.Blocks(
    theme=gr.themes.Soft(),
    title="🤖 Hybrid Text Summarizer"
) as app:

    # ── Header ──────────────────────────────────────────
    gr.Markdown("""
    # 🤖 Hybrid Text Summarizer
    ### Powered by BART + PEGASUS + T5 with BERTScore ranking
    Paste any text, choose your settings, and get the most accurate summary!
    """)

    # ── Input Section ───────────────────────────────────
    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                lines=12,
                placeholder="Paste your text here...",
                label="📄 Input Text"
            )
            word_info = gr.Markdown("Paste your text above to see word count")
            text_input.change(fn=update_word_info, inputs=text_input, outputs=word_info)

        # ── Settings Panel ───────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Settings")

            word_limit = gr.Slider(
                minimum=10,
                maximum=500,
                value=100,
                step=5,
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
                label="⚙️ Word Tolerance (±)",
                info="How strictly to enforce the word limit"
            )

            summarize_btn = gr.Button(
                "✨ Summarize Now",
                variant="primary",
                size="lg"
            )
            clear_btn = gr.Button("🗑️ Clear", size="sm")

    # ── Output Section ───────────────────────────────────
    gr.Markdown("---")
    gr.Markdown("## 📝 Results")

    with gr.Row():
        with gr.Column(scale=2):
            summary_output = gr.Textbox(
                lines=10,
                label="✅ Your Summary",
               
            )

        with gr.Column(scale=1):
            stats_output = gr.Textbox(
                lines=7,
                label="📊 Summary Stats",
            )

    # ── Comparison Section ───────────────────────────────
    with gr.Accordion("🔍 Compare All Model Outputs", open=False):
        comparison_output = gr.Textbox(
            lines=12,
            label="All Models Side by Side",
        )

    # ── Examples ────────────────────────────────────────
    gr.Markdown("---")
    gr.Examples(
        examples=[
            ["Artificial intelligence is rapidly transforming the way we live and work. From self-driving cars to medical diagnostics, AI systems are being deployed across industries to automate complex tasks and improve efficiency. Machine learning models can now analyze vast amounts of data in seconds, identifying patterns that would take humans years to discover. However, this rapid growth also raises ethical questions about job displacement, privacy, and bias in automated decision-making. Experts argue that while AI creates new opportunities, governments and organizations must establish clear regulations to ensure it is used responsibly and fairly for all people.", 60, "Paragraph", "2"],
            ["Climate change is one of the most pressing challenges of our time. Rising global temperatures, caused primarily by human activities such as burning fossil fuels and deforestation, are leading to more frequent and severe weather events. Sea levels are rising, threatening coastal communities around the world. Scientists warn that without significant reductions in greenhouse gas emissions, the consequences could be catastrophic. Governments, businesses, and individuals all have a role to play in transitioning to cleaner energy sources and adopting more sustainable practices to protect the planet for future generations.", 80, "Bullet Points", "2"],
        ],
        inputs=[text_input, word_limit, output_format, tolerance],
        label="📌 Try These Examples"
    )

    # ── Button Actions ───────────────────────────────────
    summarize_btn.click(
        fn=hybrid_summarize,
        inputs=[text_input, word_limit, output_format, tolerance],
        outputs=[summary_output, stats_output, comparison_output]
    )

    clear_btn.click(
        fn=lambda: ("", "", "", "Paste your text above to see word count"),
        outputs=[text_input, summary_output, stats_output, word_info]
    )

# ─── Launch ────────────────────────────────────────────────
if __name__ == "__main__":
    app.launch(share=False)