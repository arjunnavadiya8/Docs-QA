"""Judge saved answers with DeepEval. Run it through Docker, after eval.run:

  docker compose run --rm judge test --limit 15

Two scores from 0 to 1 per answer:
- faithfulness: is every claim supported by the retrieved text?
- relevancy: does the answer address the question?

The judge is a model that writes none of the answers. Groq's free tier allows 100 requests a day per
model and each answer needs about 5, so results are saved and the next run continues from there.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

RESULTS = Path(__file__).parent / "results"
JUDGE = os.environ.get("JUDGE_MODEL", "qwen/qwen3.8-27b")
THRESHOLD = 0.8


class DailyLimit(Exception):
    pass


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise SystemExit("GROQ_API_KEY is not set")
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"}, timeout=60
        )
        self.requests = 0
        super().__init__(JUDGE)

    def load_model(self):
        return self

    def get_model_name(self):
        return JUDGE

    def generate(self, prompt: str, schema=None):
        body = {
            "model": JUDGE,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema.model_json_schema()},
            }
        for _ in range(6):
            self.requests += 1
            try:
                response = self.client.post(
                    "https://api.groq.com/openai/v1/chat/completions", json=body
                )
            except httpx.TransportError:
                time.sleep(10)
                continue
            if response.status_code == 200:
                text = response.json()["choices"][0]["message"]["content"]
                return schema.model_validate_json(text) if schema else text
            wait = float(response.headers.get("retry-after", 10))
            if response.status_code == 429 and wait > 120:
                raise DailyLimit
            if response.status_code not in (429, 500, 502, 503):
                raise RuntimeError(f"Judge failed: {response.status_code} {response.text[:200]}")
            time.sleep(wait + 1)
        raise RuntimeError("Judge is still busy after several attempts")

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)


def judge(record: dict, model: GroqJudge) -> dict:
    case = LLMTestCase(
        input=record["question"],
        actual_output=record["reply"]["answer"],
        retrieval_context=[chunk["text"] for chunk in record["reply"]["context"]],
    )
    scores = {"question": record["question"], "answer": record["reply"]["answer"]}
    for name, metric in (
        ("faithfulness", FaithfulnessMetric),
        ("relevancy", AnswerRelevancyMetric),
    ):
        # Explanations are off because they cost an extra request each.
        test = metric(model=model, threshold=THRESHOLD, include_reason=False, async_mode=False)
        test.measure(case, _show_indicator=False)
        scores[name] = round(test.score, 2)
        scores[f"{name}_problems"] = [
            v.reason or "no reason given" for v in test.verdicts if v.verdict.strip().lower() == "no"
        ]
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", nargs="?", default="test", help="question set, e.g. test or hard")
    parser.add_argument("--limit", type=int, default=15, help="most answers to judge in this run")
    args = parser.parse_args()

    source = RESULTS / f"{args.name}.json"
    if not source.exists():
        print(f"Run first: python -m eval.run eval/{args.name}.jsonl", file=sys.stderr)
        return 1
    records = [
        r
        for r in json.loads(source.read_text(encoding="utf-8"))
        if r["reply"].get("refused") is False and r["reply"].get("context")
    ]
    if not records:
        print("These results have no retrieved text. Run eval.run again.", file=sys.stderr)
        return 1

    saved = RESULTS / f"{args.name}_judged.json"
    done = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else []
    # A score only counts for the exact answer it was given to.
    current = {(r["question"], r["reply"]["answer"]) for r in records}
    done = [d for d in done if (d["question"], d["answer"]) in current]
    known = {d["question"] for d in done}
    model = GroqJudge()
    for record in [r for r in records if r["question"] not in known][: args.limit]:
        try:
            done.append(judge(record, model))
        except DailyLimit:
            print("The judge's daily limit is used up. Run this again tomorrow to continue.")
            break
        except (RuntimeError, ValueError, httpx.HTTPError) as exc:
            print(f"Could not judge: {record['question']} ({type(exc).__name__}: {str(exc)[:150]})")
            continue
        saved.write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{done[-1]['faithfulness']:.2f}  {done[-1]['relevancy']:.2f}  {record['question']}", flush=True)

    print(f"\nJudged {len(done)} of {len(records)} answers with {JUDGE} ({model.requests} requests)")
    for name in ("faithfulness", "relevancy"):
        if done:
            passed = sum(d[name] >= THRESHOLD for d in done)
            mean = sum(d[name] for d in done) / len(done)
            print(f"  {name:13} average {mean:.2f}, {passed}/{len(done)} at {THRESHOLD} or higher")
    for entry in done:
        for name in ("faithfulness", "relevancy"):
            if entry[name] < THRESHOLD:
                print(f"  - {entry['question']}\n      {name} {entry[name]}: {entry[f'{name}_problems']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
