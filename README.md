# gofman-nlp

Open-source NLP experiments on a public corpus: 200+ YouTube monologues by Igor Gofman, a speaker whose delivery is distinctive and instantly recognizable.

## Two directions

1. **Narrative analysis.** Is the stream of speech incoherent, or do people, stories and events intersect and at least recur across videos? Transcribe every video, extract entities and relations, merge aliases, build a knowledge graph, then measure recurrence, clusters and drift over time. Result: an interactive map and the numbers behind it.
2. **Style model.** Fine-tune an open-weights LLM (QLoRA) on the transcripts, possibly after the labeling from part 1, so it reproduces the author's manner. If it works, open it to the public through a Telegram bot or a web page.

## Plan

The engineering plan (in Russian) is [docs/handoff.md](docs/handoff.md). The entity and relation types it lists are examples, not a fixed schema. The stages are tracked as [issues](https://github.com/exGeni/gofman-nlp/issues). How the transcripts and the fine-tune dataset are built, with the runbook, is [docs/dataset.md](docs/dataset.md). To talk to the trial model privately in Colab, see [Поговорить с моделью](docs/dataset.md#поговорить-с-моделью).

## Budget

Minimal: free GPU notebooks for transcription and fine-tuning, cheap or free LLM APIs for extraction.

## Status

Stage 1: transcripts of every video and dataset v1 are built; a trial fine-tune decides the model.

## License

Code: [MIT](LICENSE).
