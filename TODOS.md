# TODOS

## E4 — WER reference on channel audio
- **What:** hand-correct about 10 minutes of audio from three eras (2010, 2015, recent) and compute GigaAM-v4's word error rate.
- **Why:** the v3/v4 comparison measures agreement, not accuracy; every later output depends on the transcript text.
- **Pros:** one honest accuracy number for docs/dataset.md.
- **Cons:** needs a human listener, about one hour.
- **Context:** deferred in the 2026-12-04 review; start from three random transcripts in data/transcripts_asr/.
- **Depends on / blocked by:** final ASR pass.

## E5 — pyannote diarization instead of the ECAPA centroid
- **What:** replace per-line similarity to one channel centroid with speaker diarization.
- **Why:** a single centroid can drift across microphones and years.
- **Pros:** handles interviews and overlapping speech.
- **Cons:** Hugging Face token, more Colab time.
- **Context:** reopen when the speaker spot-check finds more than 2 of 20 kept lines that are not the author.
- **Depends on / blocked by:** reports/speaker_spotcheck.local.md.

## E7 — second-family judge for question scores
- **What:** score the 40-pair sample with a model of another family (Qwen on Colab via scripts/questions_colab.py).
- **Why:** DeepSeek scores its own questions.
- **Pros:** cheap check of self-scoring bias.
- **Cons:** Colab units.
- **Context:** reopen when the owner judges more than 4 of the 20 high-scored pairs unusable.
- **Depends on / blocked by:** reports/questions_sample.local.md read by the owner.

## Voice clone stage
- **What:** choose and train a local voice-clone/TTS model with Russian support. Source audio: the solo videos the owner picked on 2026-12-04, listed in data/voice_sources.tsv (about 4.5 h; three of four have a machine dub, so take audio_orig/), cut into 3-15 s lines by the bounds in their .lines.tsv; exports/dataset/v1/tts_clips.tsv is the fallback.
- **Why:** the owner asked for it on 2026-12-04.
- **Pros:** the model can answer in the author's voice.
- **Cons:** research and GPU time; output must stay private and be labelled synthetic.
- **Context:** start with fresh research of current local TTS options; the clip list already exists after v1.
- **Depends on / blocked by:** dataset v1 with line bounds (lines.tsv sidecars).

## X5 — continued pre-training on core raw text as a trial variant
- **What:** a third trial variant: one pass of continued pre-training on exports/dataset/v1/raw_train core pieces, then the same SFT, compared blind with the two trial variants.
- **Why:** the author's manner may come more from his running speech than from question-answer pairs.
- **Context:** deferred by the CEO review of plan revision 3 (2026-12-04): outside the 2-unit trial budget. Take it when the trial's decision rule says stop (tuned answers picked on fewer than 8 of 10).
- **Effort:** human M / CC S. **Priority:** P3. **Depends on:** the trial result.

## X8 — long-context prompting comparison
- **What:** answer the trial questions with a frontier long-context model given many core segments (or retrieval over them) as a fifth blind answer.
- **Why:** it is the cheapest competitor to a fine-tuned 9B; shows what fine-tuning adds.
- **Context:** deferred by the CEO dual voices on plan revision 3 (2026-12-04): sends core text to another API; not training data. **Effort:** human S / CC S. **Priority:** P3.

## X9 — Q4 export check of the winning adapter
- **What:** export the winning trial adapter to GGUF Q4_K_M, answer the same questions on the owner's machine, record his preference, memory and speed.
- **Why:** the owner asked whether q4 is enough; the trial compares training recipes, not the local export.
- **Context:** owned by the fine-tune plan (Codex 6, 2026-12-04). **Effort:** human S / CC S. **Priority:** P2.

## DX deferrals (autoplan run 075949, 2026-12-04)
- **Thresholds config file** — What: data/dataset_config.json for voice 0.40, solo 0.95/0.15, core 0.9/0.6/300, segment 40-400, score 4. Why: data checks tell the owner to change constants in code. Pros: reproducible builds without edits. Cons: one more file. Context: DX14 already records the values in manifest.tsv. Depends on: v1 build final.
- **Price/peak constant age warning** — What: warn when DeepSeek price and peak constants are older than 60 days. Why: a changed price misprices silently. Pros: safe reuse at v2. Cons: small. Context: constants in questions_api.py with their source date. Depends on: none.

## Four dubbed "original" files
- **What:** re-download the original audio track of the 4 videos whose data/audio_orig/ file turned out to be a machine dub, re-run ASR on them with `--audio-track original`, then rebuild.
- **Why:** they are excluded now as `orig_unverified`; the author's words in them are lost to the dataset.
- **Context:** found by `fetch_audio.py --verify-orig` on 2026-12-04; ids are in data/audio_tracks.tsv (provenance not `verified`).
- **Effort:** human S / CC S, Colab well under 1 unit. **Priority:** P2. **Depends on:** YouTube not rate-limiting the home address.

## G1 — story pass over the graph (recurring episodes)
- **What:** after the full graph, extract recurring episodes (the same story told in several videos) and link them to characters and dates.
- **Why:** goal 1 asks for «цельные истории», not only recurring characters; the graph answers the second.
- **Pros:** completes goal 1 and gives the video its strongest material.
- **Cons:** a new extraction pass with its own judge.
- **Context:** deferred by the CEO review of the graph plan v4 (2026-12-04); start from media page segments and same_as chains. The graph code lives in WSL ~/gofman/graph.
- **Effort:** human L / CC M. **Priority:** P3 (optional). **Depends on:** full graph (plan v4 step 6).
- **Owner, 2026-12-04:** goal 1 is answered by the recurring links; the graph is not meant to prove stories («свой ответ я получил»). Do this only if the video needs it.
- **Owner, 2026-12-04, later:** the pass can be done any time from the finished graph and transcripts; or the fine-tuned model can keep the graph at hand and tell the stories itself. Note: fine-tuning does not put the graph into the weights; give the model the graph as a read-only tool (gbrain serve, graph-query with quotes) — the 5.5 twin path. Graph done: WSL /home/dev/gofman/graph-brain-all, README in ~/gofman/graph.

## Chat — vector search in the Colab brain
- **What:** decide whether the embedding key may go to the Colab VM so the chat's brain uses vector search, not keywords only.
- **Why:** keyword search misses nicknames and some follow-ups (pre-check 2026-12-04: 5 of 6 answerable messages hit) and cannot tell an unanswerable question from an answerable one.
- **Pros:** better recall, a score that may separate "nothing relevant".
- **Cons:** a credential in a VM; paid embedding calls per message.
- **Context:** plan revision 5, "Not in this revision"; decide after the first chat with the owner.
- **Depends on / blocked by:** the first real chat session.
