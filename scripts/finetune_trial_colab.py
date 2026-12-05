"""Trial fine-tune of the dataset plan (revision 3, approved 2026-12-04): runs on a Colab GPU.

Inputs (frozen by `scripts/trial_report.py freeze`, uploaded to --inputs, default /content/trial_inputs):
  sft_trial.jsonl, sft_trial_dev.jsonl, questions.jsonl (20), fewshot.json (4 examples), inputs.json (hashes).
Arms, identical decoding (seed 3407 before each answer, same max_new_tokens):
  base   the untuned model with a system prompt holding the 4 few-shot monologues (V1)
  tuned  the LoRA-tuned model with the question only
Recipe (unsloth.ai/docs/models/qwen3.5/fine-tune, read 2026-12-04): LoRA r=16, alpha=16, adamw_8bit,
gradient checkpointing "unsloth", responses only, thinking off. 4B in bf16 on L4: Qwen3.5 does not train in fp16
(Unsloth falls back to fp32 on T4, which does not fit 15 GB), 9B with --load-4bit, also on L4.

Time: the whole script has --max-minutes (default 35) from process entry. The parent process starts a
child that does the GPU work and kills it at the deadline minus --save-reserve; the child checks the time
between phases and between questions, stops training through a callback when the time left is below the
measured cost of the remaining phases, and writes answers as it goes. A killed or stopped run says
stopped_early=1 and cannot count for the blind read or C3. A NaN or inf loss aborts with nan_loss=1.

Outputs in --out/<run_id>/ (run_id = <tag>-<utc>): answers.jsonl ({qnum, q, arm, text, tokens}),
summary.json (phase minutes, steps, losses, dtype, ppl_before/after on dev, dev pair and video counts,
stopped_early, nan_loss, input hashes, few-shot token counts), adapter/ (private, never published).
--smoke: load, two trainer steps on 16 pairs (the real trainer path), one generation; prints dtype and loss; no outputs.
--project <summary.json of a 4B run>: prints the 9B time projection on T4 and L4 and exits (no GPU).

Pip line (Colab): unsloth. Usage:
  python finetune_trial_colab.py --model unsloth/Qwen3.5-4B --tag 4b16 --smoke
  python finetune_trial_colab.py --model unsloth/Qwen3.5-4B --tag 4b16
  python finetune_trial_colab.py --project /content/trial/4b16-.../summary.json
  python finetune_trial_colab.py --model unsloth/Qwen3.5-9B --load-4bit --tag 9b4
Prints `SUMMARY tag= pairs= steps= loss_first= loss_last= dtype= ppl_before= ppl_after= stopped_early= minutes=`.
Exit 0 ok, 2 stopped early or nan, 1 failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_NEW_TOKENS = 400
SEED = 3407
STEP_FACTOR_9B = {"T4": 2.4, "L4": 1.1}  # 9B 4-bit step time vs 4B 16-bit on T4, rough, refined by measurement
SYSTEM_FEW = ("Ты отвечаешь на вопросы устно, своими словами, как в интервью. Вот примеры твоей речи:\n\n{ex}\n\n"
              "Отвечай в том же духе.")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


class Budget:
    """Seconds left until the deadline, which is fixed at process entry and passed to the child."""

    def __init__(self, deadline: float, clock=time.time):
        self.deadline, self.clock = deadline, clock

    def left(self) -> float:
        return self.deadline - self.clock()


class TimeBudgetCallback:
    """Trainer callback: stop when the time left is below what the remaining phases need, and abort on a
    NaN/inf loss. A plain class (no transformers import here): Trainer only calls these hooks."""

    def __init__(self, budget: Budget, reserve_s: float):
        self.budget, self.reserve_s = budget, reserve_s
        self.stopped_for_time, self.nan, self.step_times, self._t = False, False, [], None

    def __getattr__(self, name):  # Trainer calls every on_* event on every callback
        if name.startswith("on_"):
            return lambda *a, **k: None
        raise AttributeError(name)

    def on_step_begin(self, args, state, control, **kw):
        self._t = self.budget.clock()

    def on_step_end(self, args, state, control, **kw):
        if self._t is not None:
            self.step_times.append(self.budget.clock() - self._t)
        step = (sum(self.step_times[-5:]) / len(self.step_times[-5:])) if self.step_times else 0
        if self.budget.left() < self.reserve_s + step:
            self.stopped_for_time = True
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kw):
        loss = (logs or {}).get("loss")
        if loss is not None and (math.isnan(loss) or math.isinf(loss)):
            self.nan = True
            control.should_training_stop = True
        return control


def ppl_from_losses(losses: list[float], weights: list[int]) -> float | None:
    """Perplexity from mean per-token losses weighted by answer-token counts."""
    tot = sum(weights)
    if not tot:
        return None
    return math.exp(sum(l * w for l, w in zip(losses, weights)) / tot)


def clean(text: str) -> str:
    text = THINK_RE.sub("", text)
    for t in ("<|im_end|>", "<|endoftext|>", "<|im_start|>assistant", "<think>", "</think>"):
        text = text.replace(t, "")
    return text.strip()


def project(summary: dict) -> dict:
    """9B projection from a 4B run's measured phases."""
    ph = summary["phase_minutes"]
    out = {}
    for gpu, f in STEP_FACTOR_9B.items():
        out[gpu] = round(ph.get("load", 2) * 1.5 + (ph.get("base_answers", 0) + ph.get("tuned_answers", 0)
                         + ph.get("ppl_before", 0) + ph.get("ppl_after", 0) + ph.get("train", 0)) * f, 1)
    return out


# ---------- the child: GPU work ----------

def child(a) -> int:
    import torch
    import transformers
    import trl
    import unsloth
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    budget = Budget(float(os.environ["TRIAL_DEADLINE"]))
    inp, out = Path(a.inputs), Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((inp / "inputs.json").read_text(encoding="utf-8"))
    for f, h in info["sha256"].items():
        if sha_file(inp / f) != h:
            print(f"inputs changed since freeze: {f}", file=sys.stderr)
            return 1
    S = {"tag": a.tag, "model": a.model, "load_4bit": a.load_4bit, "inputs_sha256": info["sha256"],
         "phase_minutes": {}, "stopped_early": 0, "nan_loss": 0,
         "versions": {"unsloth": unsloth.__version__, "transformers": transformers.__version__,
                      "trl": trl.__version__, "torch": torch.__version__},
         "gpu": torch.cuda.get_device_name(0)}

    def save():
        (out / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")

    def phase(name, t0):
        S["phase_minutes"][name] = round((time.time() - t0) / 60, 2)
        save()

    pairs, dev = jl(inp / "sft_trial.jsonl"), jl(inp / "sft_trial_dev.jsonl")
    qs, few = jl(inp / "questions.jsonl"), json.loads((inp / "fewshot.json").read_text(encoding="utf-8"))
    S["pairs"], S["dev_pairs"] = len(pairs), len(dev)
    S["dev_videos"] = info.get("dev_videos", 0)
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(model_name=a.model, max_seq_length=a.max_len,
                                                   load_in_4bit=a.load_4bit, load_in_16bit=not a.load_4bit,
                                                   full_finetuning=False)
    tok = getattr(tok, "tokenizer", tok)  # Qwen3.5 loads with a multimodal processor: text goes to its tokenizer
    S["dtype"] = str(next(model.parameters()).dtype)
    phase("load", t)

    def lora(m):
        return FastLanguageModel.get_peft_model(
            m, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=SEED, max_seq_length=a.max_len,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth")

    def make_trainer(m, texts, callbacks, max_steps=-1):
        tok.padding_side = "right"
        cfg = dict(per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum, num_train_epochs=1,
                   warmup_steps=5,
                   max_steps=max_steps, learning_rate=2e-4, logging_steps=1, optim="adamw_8bit", seed=SEED,
                   output_dir=str(out / "trainer"), report_to="none", dataset_num_proc=1, save_strategy="no",
                   dataset_text_field="text")
        cfg["max_length" if "max_length" in SFTConfig.__dataclass_fields__ else "max_seq_length"] = a.max_len
        tr = SFTTrainer(model=m, train_dataset=Dataset.from_dict({"text": texts}), processing_class=tok,
                        callbacks=callbacks, args=SFTConfig(**cfg))
        return train_on_responses_only(tr, instruction_part="<|im_start|>user\n",
                                       response_part="<|im_start|>assistant\n")
    system = SYSTEM_FEW.format(ex="\n\n".join(f"Пример {i + 1}: {x['text']}" for i, x in enumerate(few)))

    def prompt(q: str, with_few: bool) -> str:
        msgs = ([{"role": "system", "content": system}] if with_few else []) + [{"role": "user", "content": q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    few_tokens = max(len(tok(prompt(q["q"], True))["input_ids"]) for q in qs)
    S["fewshot_prompt_tokens_max"] = few_tokens
    gen_len = max(a.max_len, few_tokens + a.max_new)  # raise the context when the examples need it
    S["context_for_answers"] = gen_len

    def answer(arm: str, with_few: bool, f) -> bool:
        FastLanguageModel.for_inference(model)
        tok.padding_side = "left"
        for q in qs:
            if budget.left() < a.save_reserve:
                return False
            transformers.set_seed(SEED)
            ids = tok(prompt(q["q"], with_few), return_tensors="pt").to(model.device)
            g = model.generate(**ids, max_new_tokens=a.max_new, temperature=0.7, top_p=0.8, top_k=20,
                               do_sample=True)
            new = g[0][ids["input_ids"].shape[1]:]
            f.write(json.dumps({"qnum": q["qnum"], "q": q["q"], "arm": arm,
                                "text": clean(tok.decode(new, skip_special_tokens=True)),
                                "tokens": int(new.shape[0])}, ensure_ascii=False) + "\n")
            f.flush()
        return True

    def dev_ppl() -> float | None:
        FastLanguageModel.for_inference(model)
        losses, weights = [], []
        for p in dev:
            if budget.left() < a.save_reserve:
                return None
            full = tok.apply_chat_template(p["messages"], tokenize=False, enable_thinking=False)
            head = tok.apply_chat_template(p["messages"][:1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ids = tok(full, return_tensors="pt", truncation=True, max_length=a.max_len)["input_ids"].to(model.device)
            n_head = len(tok(head)["input_ids"])
            labels = ids.clone()
            labels[:, :n_head] = -100
            n = int((labels != -100).sum())
            if n == 0:
                continue
            with torch.no_grad():
                losses.append(float(model(input_ids=ids, labels=labels).loss))
            weights.append(n)
        return ppl_from_losses(losses, weights)

    if a.smoke:
        # the same trainer path as the real run: two optimizer steps on 16 pairs, then one short generation
        model2 = lora(model)
        texts = [tok.apply_chat_template(p["messages"], tokenize=False, enable_thinking=False) for p in pairs[:16]]
        res = make_trainer(model2, texts, [], max_steps=2).train()
        FastLanguageModel.for_inference(model2)
        tok.padding_side = "left"
        g = model2.generate(**tok(prompt(qs[0]["q"], True), return_tensors="pt").to(model2.device), max_new_tokens=16)
        print(f"SMOKE dtype={S['dtype']} loss={res.training_loss:.3f} steps={res.global_step} gen_tokens={g.shape[1]} "
              f"fewshot_tokens={few_tokens} minutes={(time.time() - float(os.environ['TRIAL_START'])) / 60:.1f}")
        return 0

    with (out / "answers.jsonl").open("w", encoding="utf-8") as f:
        t = time.time()
        ok = answer("base", True, f)
        phase("base_answers", t)
        if not ok:
            S["stopped_early"] = 1
            save()
            return 2
        t = time.time()
        S["ppl_before"] = dev_ppl()
        phase("ppl_before", t)
        model = lora(model)
        texts = [tok.apply_chat_template(p["messages"], tokenize=False, enable_thinking=False) for p in pairs]
        # what training must leave time for: tuned answers and the second perplexity pass, as measured
        reserve = 60 * (S["phase_minutes"]["base_answers"] * 1.1 + S["phase_minutes"]["ppl_before"]) + a.save_reserve
        cb = TimeBudgetCallback(budget, reserve)
        trainer = make_trainer(model, texts, [cb])
        t = time.time()
        res = trainer.train()
        phase("train", t)
        losses = [x["loss"] for x in trainer.state.log_history if "loss" in x]
        S.update(steps=res.global_step, steps_planned=trainer.state.max_steps, loss_first=losses[0] if losses else None,
                 loss_last=losses[-1] if losses else None, step_seconds=cb.step_times,
                 stopped_for_time=cb.stopped_for_time)
        if cb.nan:
            S["nan_loss"] = 1
            save()
            return 2
        model.save_pretrained(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        t = time.time()
        ok = answer("tuned", False, f)
        phase("tuned_answers", t)
        if not ok:
            S["stopped_early"] = 1
            save()
            return 2
        t = time.time()
        S["ppl_after"] = dev_ppl()
        phase("ppl_after", t)
    save()
    return 0


# ---------- the parent: deadline ----------

def main(argv=None) -> int:
    start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3.5-4B")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--tag", default="4b16")
    ap.add_argument("--inputs", default="/content/trial_inputs")
    ap.add_argument("--out", default="/content/trial")
    ap.add_argument("--max-minutes", type=float, default=35.0)
    ap.add_argument("--save-reserve", type=float, default=60.0, help="seconds kept for writing outputs")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2, help="per-device batch (1 for long-form pairs)")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--max-new", type=int, default=MAX_NEW_TOKENS, help="new tokens per answer")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--project", type=Path, help="summary.json of a 4B run: print the 9B projection and exit")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--run-dir", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.project:
        p = project(json.loads(a.project.read_text(encoding="utf-8")))
        print(f"PROJECTION 9B minutes: T4 {p['T4']}, L4 {p['L4']} (budget {a.max_minutes})")
        return 0
    if a.child:
        return child(a)
    run_id = f"{a.tag}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    run_dir = Path(a.out) / run_id
    deadline = start + a.max_minutes * 60
    env = {**os.environ, "TRIAL_DEADLINE": str(deadline - a.save_reserve), "TRIAL_START": str(start)}
    cmd = [sys.executable, os.path.abspath(__file__), *(argv if argv is not None else sys.argv[1:]),
           "--child", "--run-dir", str(run_dir)]
    proc = subprocess.Popen(cmd, env=env)
    try:
        rc = proc.wait(timeout=max(1.0, deadline - a.save_reserve / 2 - time.time()))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        rc = 2
    sp = run_dir / "summary.json"
    S = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"tag": a.tag}
    if rc != 0 and not a.smoke:
        S["stopped_early"] = S.get("stopped_early") or (0 if S.get("nan_loss") else 1)
    S["minutes"] = round((time.time() - start) / 60, 1)
    S["run_id"] = run_id
    if not a.smoke:
        run_dir.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"SUMMARY tag={a.tag} run={run_id} pairs={S.get('pairs')} steps={S.get('steps')} "
              f"loss_first={S.get('loss_first')} loss_last={S.get('loss_last')} dtype={S.get('dtype')} "
              f"ppl_before={S.get('ppl_before')} ppl_after={S.get('ppl_after')} "
              f"stopped_early={S.get('stopped_early', 0)} nan_loss={S.get('nan_loss', 0)} minutes={S['minutes']}")
    return 0 if rc == 0 else 2 if rc == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
