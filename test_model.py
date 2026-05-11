from datasets import load_dataset
from transformers import pipeline
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import pandas as pd

# ─── Load Dataset ──────────────────────────────────────────
print("📥 Loading CNN/DailyMail dataset...")
dataset = load_dataset("cnn_dailymail", "3.0.0", split="test[:50]")
# ↑ Only loading 50 samples for speed — change as needed

print(f"✅ Loaded {len(dataset)} samples")

# ─── Load Your Models ──────────────────────────────────────
print("⏳ Loading models...")
models = {
    "BART":    pipeline("summarization", model="facebook/bart-large-cnn"),
    "PEGASUS": pipeline("summarization", model="google/pegasus-xsum"),
    "T5":      pipeline("summarization", model="t5-base"),
}
print("✅ Models loaded!")

# ─── ROUGE Scorer ──────────────────────────────────────────
scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL'],
    use_stemmer=True
)

# ─── Summarize One Sample ──────────────────────────────────
def summarize_one(model_pipeline, model_name, text, max_len=130, min_len=30):
    if model_name == "T5":
        text = "summarize: " + text
    # Truncate for PEGASUS
    if model_name == "PEGASUS":
        text = " ".join(text.split()[:400])
    try:
        result = model_pipeline(
            text,
            max_length=max_len,
            min_length=min_len,
            do_sample=False,
            truncation=True
        )
        return result[0]['summary_text']
    except Exception as e:
        return f"ERROR: {str(e)}"

# ─── Evaluate All Models ───────────────────────────────────
def evaluate_models(dataset, num_samples=50):
    results = {name: {"rouge1": [], "rouge2": [], "rougeL": [], "bert_f1": []}
               for name in models}

    print(f"\n🔄 Evaluating on {num_samples} samples...\n")

    for i, sample in enumerate(dataset):
        article   = sample['article']
        reference = sample['highlights']  # ground truth summary

        print(f"  Sample {i+1}/{num_samples}", end="\r")

        for model_name, model_pipeline in models.items():
            # Generate summary
            generated = summarize_one(model_pipeline, model_name, article)

            if generated.startswith("ERROR"):
                continue

            # ROUGE Scores
            scores = scorer.score(reference, generated)
            results[model_name]["rouge1"].append(scores['rouge1'].fmeasure)
            results[model_name]["rouge2"].append(scores['rouge2'].fmeasure)
            results[model_name]["rougeL"].append(scores['rougeL'].fmeasure)

    # ── BERTScore (batch for speed) ────────────────────────
    print("\n📊 Computing BERTScores...")
    for model_name, model_pipeline in models.items():
        generated_summaries = []
        references = []
        for sample in dataset:
            gen = summarize_one(model_pipeline, model_name, sample['article'])
            generated_summaries.append(gen)
            references.append(sample['highlights'])

        P, R, F1 = bert_score(generated_summaries, references, lang="en", verbose=False)
        results[model_name]["bert_f1"] = F1.tolist()

    return results

# ─── Print Results Table ───────────────────────────────────
def print_results(results):
    print("\n" + "=" * 65)
    print("                   📊 EVALUATION RESULTS")
    print("=" * 65)
    print(f"{'Model':<12} {'ROUGE-1':>10} {'ROUGE-2':>10} {'ROUGE-L':>10} {'BERTScore':>10}")
    print("-" * 65)

    best_scores = {}
    for model_name, scores in results.items():
        r1  = sum(scores['rouge1'])  / len(scores['rouge1'])  if scores['rouge1']  else 0
        r2  = sum(scores['rouge2'])  / len(scores['rouge2'])  if scores['rouge2']  else 0
        rL  = sum(scores['rougeL'])  / len(scores['rougeL'])  if scores['rougeL']  else 0
        brt = sum(scores['bert_f1']) / len(scores['bert_f1']) if scores['bert_f1'] else 0

        best_scores[model_name] = {
            "rouge1": r1, "rouge2": r2,
            "rougeL": rL, "bert_f1": brt
        }
        print(f"{model_name:<12} {r1:>10.4f} {r2:>10.4f} {rL:>10.4f} {brt:>10.4f}")

    print("=" * 65)

    # ── Find Best Model ────────────────────────────────────
    best_model = max(
        best_scores,
        key=lambda m: (
            best_scores[m]['rouge1'] +
            best_scores[m]['rouge2'] +
            best_scores[m]['bert_f1']
        )
    )
    print(f"\n🏆 Best Overall Model: {best_model}")
    print("=" * 65)
    return best_scores

# ─── Save Results to CSV ───────────────────────────────────
def save_results_csv(best_scores):
    df = pd.DataFrame(best_scores).T
    df.index.name = "Model"
    df.to_csv("evaluation_results.csv")
    print("\n💾 Results saved to evaluation_results.csv")

# ─── Show Sample Outputs ───────────────────────────────────
def show_sample_outputs(dataset, num=3):
    print("\n" + "=" * 65)
    print("           📝 SAMPLE OUTPUTS COMPARISON")
    print("=" * 65)

    for i in range(min(num, len(dataset))):
        sample    = dataset[i]
        article   = sample['article']
        reference = sample['highlights']

        print(f"\n📄 Sample {i+1}:")
        print(f"Original (first 200 chars): {article[:200]}...")
        print(f"\n✅ Reference Summary:\n{reference}")

        for model_name, model_pipeline in models.items():
            generated = summarize_one(model_pipeline, model_name, article)
            print(f"\n🤖 {model_name} Summary:\n{generated}")

        print("\n" + "-" * 65)

# ─── Run Evaluation ────────────────────────────────────────
if __name__ == "__main__":
    # Step 1: Evaluate
    results = evaluate_models(dataset, num_samples=50)

    # Step 2: Print scores
    best_scores = print_results(results)

    # Step 3: Save to CSV
    save_results_csv(best_scores)

    # Step 4: Show sample outputs
    show_sample_outputs(dataset, num=3)