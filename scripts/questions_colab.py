"""Write and score questions for answer segments with an open-weights model (Qwen3.5-9B).

Runs on the Colab VM (CUDA). Input: /content/segments.jsonl from scripts/build_dataset.py.
Output: /content/questions.jsonl, one line per segment:
  {"id", "questions": [{"q", "score"}], "followup"}
which build_dataset.py turns into sft.jsonl (score >= 4) and dialogs.jsonl.

Two passes, as in instruction back-translation (Humpback, Li et al. 2023):
  1. generate: 1-3 questions of different kinds an interviewer could ask, to which the
     segment is the answer, plus a follow-up that leads from the previous segment into
     this one (for multi-turn dialogues);
  2. score: a separate prompt rates each question 1-5 for how well the segment answers it.
The speaker's words are never rewritten; only the user turns are generated.

The questions are written by an open model, not by Claude: Anthropic's consumer terms
forbid using Claude output to train other models.

Engine: vLLM by default, transformers with --engine hf (bf16, no 4-bit: bitsandbytes support
for Qwen3.5 is not established); no silent fallback. The model revision is pinned with
--revision and written, with the engine and versions, to /content/questions_run.json.
Every segment gets a record: a failure is written with "error", never left out.
Resumable: segments already in the output are skipped.

Usage (on the VM): python questions_colab.py [--model Qwen/Qwen3.5-9B] [--limit N] [--ids a,b]
Prints progress and `SUMMARY done= skipped= failed=`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

IN = Path("/content/segments.jsonl")
OUT = Path("/content/questions.jsonl")
MAX_CHARS = 6000  # a segment longer than this (no sentence ends) gets an error record, never a cut

GEN = (
    "Ниже фрагмент устной речи одного человека (расшифровка видео). Представь, что это ответ "
    "в интервью. Напиши от 1 до 3 разных вопросов, на которые этот фрагмент был бы естественным "
    "и полным ответом: например, вопрос о мнении, просьба объяснить, вопрос «как/почему». "
    "Вопросы задаёт собеседник, который не знает содержания ответа: до 25 слов, без имён людей, "
    "без пересказа ответа, без оценок. Если фрагмент не похож на ответ ни на какой вопрос "
    "(приветствие, реклама, обрывок), верни пустой список.\n"
    "{prev_block}"
    "Ответь строго JSON без пояснений: {{\"questions\": [\"...\"], \"followup\": \"...\"}}\n"
    "{fu_rule}\n\nФрагмент:\n{text}"
)
FU_RULE = ("followup — короткая реплика собеседника (до 20 слов), которая после предыдущего "
           "фрагмента естественно подводит к этому фрагменту; без имён.")
PREV = "\nПредыдущий фрагмент той же речи (только для контекста):\n{prev}\n"

SCORE = (
    "Оцени, насколько хорошо ответ отвечает на вопрос, по шкале от 1 до 5:\n"
    "1 — ответ не про это; 2 — касается темы, но не отвечает; 3 — отвечает частично или "
    "вопрос выдаёт содержание ответа; 4 — хороший ответ на естественный вопрос; "
    "5 — ответ полностью и по существу отвечает, вопрос звучит как живой вопрос собеседника.\n"
    "Ответь одной цифрой.\n\nВопрос: {q}\n\nОтвет:\n{text}"
)


def _has(mod: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def parse_json(s: str):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        r = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    qs = [q.strip() for q in r.get("questions", []) if isinstance(q, str) and q.strip().endswith("?")
          and len(q.split()) <= 35][:3]
    fu = r.get("followup", "")
    fu = fu.strip() if isinstance(fu, str) and len(fu.split()) <= 30 else ""
    return qs, fu


class Engine:
    def __init__(self, model: str, revision: str, kind: str):
        self.kind = kind
        if kind == "vllm":
            from vllm import LLM, SamplingParams
            self.llm = LLM(model=model, revision=revision, dtype="bfloat16", max_model_len=4096,
                           gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 0, "video": 0})
            self.SP = SamplingParams
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
            self.tok.padding_side = "left"
            self.m = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16,
                                                          device_map="cuda")

    def chat(self, prompts: list[str], max_tokens: int) -> list[str]:
        msgs = [[{"role": "user", "content": p}] for p in prompts]
        if self.kind == "vllm":
            sp = self.SP(temperature=0.7, top_p=0.8, top_k=20, max_tokens=max_tokens)  # Qwen non-thinking defaults
            outs = self.llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            return [o.outputs[0].text for o in outs]
        res = []
        for i in range(0, len(msgs), 8):
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False) for m in msgs[i:i + 8]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.no_grad():
                gen = self.m.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=0.7,
                                      top_p=0.8, top_k=20)
            res += [self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True) for g in gen]
        return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--revision", default="main", help="a commit hash pins the model")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--limit", type=int, default=0, help="only the first N segments (a sample)")
    ap.add_argument("--ids", default="", help="only segments of these video ids")
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()

    segs = [json.loads(l) for l in IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    prev = {}
    for s0, s1 in zip(segs, segs[1:]):
        if s0["video_id"] == s1["video_id"]:
            prev[s1["id"]] = s0["text"]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["id"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    if a.ids:
        keep = set(a.ids.split(","))
        segs = [s for s in segs if s["video_id"] in keep]
    if a.limit:
        segs = segs[:a.limit]
    todo = [s for s in segs if s["id"] not in done]
    print(f"todo={len(todo)} skipped={len(done)}", flush=True)
    if not todo:
        print(f"SUMMARY done=0 skipped={len(done)} failed=0")
        return 0

    eng = Engine(a.model, a.revision, a.engine)
    from huggingface_hub import HfApi
    import importlib.metadata as md
    run = {"model": a.model, "revision": HfApi().model_info(a.model, revision=a.revision).sha,
           "engine": a.engine, "versions": {k: md.version(k) for k in ("torch", "transformers", "vllm")
                                            if _has(k)}}
    Path("/content/questions_run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(f"run={run}", flush=True)
    n_ok = n_fail = 0
    with OUT.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), a.chunk):
            chunk = todo[i:i + a.chunk]
            too_long = {k for k, s in enumerate(chunk) if len(s["text"]) > MAX_CHARS}
            prompts = []
            for s in chunk:
                p = prev.get(s["id"])
                prompts.append(GEN.format(
                    prev_block=PREV.format(prev=p[-1200:]) if p else "",
                    fu_rule=FU_RULE if p else "followup оставь пустым.",
                    text=s["text"]))
            gens = [None if k in too_long else g for k, g in enumerate(parse_json(x) for x in eng.chat(prompts, 300))]
            pairs = [(k, q) for k, g in enumerate(gens) if g for q in g[0]]
            scores = eng.chat([SCORE.format(q=q, text=chunk[k]["text"]) for k, q in pairs], 4)
            by = {}
            for (k, q), sc in zip(pairs, scores):
                m = re.search(r"[1-5]", sc)
                by.setdefault(k, []).append({"q": q, "score": int(m.group(0)) if m else 0})
            for k, s in enumerate(chunk):
                if gens[k] is None:
                    n_fail += 1
                    out.write(json.dumps({"id": s["id"], "questions": [], "followup": "",
                                          "error": "too_long" if k in too_long else "unparsed_output"}) + "\n")
                    continue
                out.write(json.dumps({"id": s["id"], "questions": by.get(k, []), "followup": gens[k][1]},
                                     ensure_ascii=False) + "\n")
                n_ok += 1
            out.flush()
            print(f"{min(i + a.chunk, len(todo))}/{len(todo)} failed={n_fail}", flush=True)
    print(f"SUMMARY done={n_ok} skipped={len(done)} failed={n_fail}")
    return 2 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
