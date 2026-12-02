"""Evaluation harness: BLEU-4, ROUGE-L, Exact Match over a query set.

Usage:
  python evaluation/run_eval.py --queries evaluation/sample_queries.json \
      [--model mistral-7b] [--api http://localhost:8000]

Scores generated answers against reference answers, reproducing the
dissertation's benchmark table format.

Every run is also logged as an MLflow experiment (params + metrics +
per-query predictions artifact), so model comparisons are recorded
instead of lost to the console:

  python evaluation/run_eval.py --model mistral-7b
  mlflow ui --backend-store-uri ./mlruns   # browse runs at localhost:5000

Disable with --no-track.
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TRACKING_URI = f"file:{(Path(__file__).resolve().parent.parent / 'mlruns').as_posix()}"


def load_metrics():
    from evaluate import load
    bleu = load("bleu")
    rouge = load("rouge")
    return bleu, rouge


def ask(api: str, q: dict, model: str) -> str:
    body = json.dumps({"question": q["question"], "lang": "en", "model": model}).encode()
    req = urllib.request.Request(
        f"{api.rstrip('/')}/query", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(Path(__file__).parent / "sample_queries.json"))
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--model", default="mistral-7b")
    ap.add_argument("--no-track", action="store_true",
                    help="skip MLflow logging for this run")
    ap.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI,
                    help="MLflow tracking URI (default: ./mlruns at the repo root)")
    args = ap.parse_args()

    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    bleu, rouge = load_metrics()

    preds, refs = [], []
    for q in queries:
        print(f"Q: {q['question'][:70]}…")
        preds.append(ask(args.api, q, args.model))
        refs.append(q["reference"])

    bleu_res = bleu.compute(predictions=preds, references=[[r] for r in refs])
    rouge_res = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    em = sum(p.strip().lower() == r.strip().lower()
             for p, r in zip(preds, refs)) / len(refs)

    results = {
        "model": args.model,
        "n_queries": len(refs),
        "BLEU-4": round(bleu_res["bleu"], 3),
        "ROUGE-L": round(rouge_res["rougeL"], 3),
        "Exact Match": round(em, 3),
    }
    print(json.dumps(results, indent=2))

    if args.no_track:
        return

    # ---- Experiment tracking (MLflow): one run per (model, query set) ----
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed — run not tracked. `pip install mlflow` to enable.")
        return

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("agri-rag-advisor")
    run_name = f"{args.model}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model": args.model,
            "api": args.api,
            "query_set": Path(args.queries).name,
            "n_queries": len(refs),
        })
        mlflow.log_metrics({
            "bleu4": results["BLEU-4"],
            "rouge_l": results["ROUGE-L"],
            "exact_match": results["Exact Match"],
        })
        mlflow.set_tags({
            "harness": "evaluation/run_eval.py",
            "repo": "agri-rag-advisor",
        })
        # Per-question predictions + references, so any run can be audited later.
        per_query = [
            {"question": q["question"], "reference": r, "prediction": p}
            for q, r, p in zip(queries, refs, preds)
        ]
        artifact_path = Path("_run_artifacts") / f"{run_name}.json"
        artifact_path.parent.mkdir(exist_ok=True)
        artifact_path.write_text(
            json.dumps({"summary": results, "per_query": per_query}, indent=2),
            encoding="utf-8")
        mlflow.log_artifact(str(artifact_path), artifact_path="predictions")
        artifact_path.unlink()  # keep only the tracked copy in mlruns
        artifact_path.rmdir()

    print(f"Tracked in MLflow run '{run_name}' → view with: mlflow ui --backend-store-uri {args.tracking_uri}")


if __name__ == "__main__":
    main()
