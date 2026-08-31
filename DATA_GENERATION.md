# AdaMem-Bench Data Generation

`prepare_data.py` implements the outline-first synthetic generation pipeline used
for AdaMem-Bench. The released `data/adamem_bench/` directory already contains
the five Camera-Ready stories, so no API access is needed to inspect or use the
benchmark.

## Pipeline

For each story, the generator performs four stages:

1. Create six recurring interaction personas and a distinct memory preference
   for each persona.
2. Generate a ten-week outline with recurring topic anchors, preference-aligned
   target facts, and related distractors.
3. Expand each outlined session into a multi-turn conversation and produce its
   preference-aligned Golden Memories.
4. Generate weekly QA items, reference answers, supporting-memory links, and
   corrective feedback.

The resulting layout is:

```text
data/adamem_bench/story_<id>/
├── character_profiles.json
├── outline.json
├── week1.json ... week10.json
└── test_qa.json
```

Each story contains 100 dialogue sessions and 100 QA items. All public commands
and result files use story IDs `1..5`.

## Regenerating data

Data regeneration requires an OpenAI-compatible chat endpoint. Set only local
environment variables; do not place credentials in source files:

```bash
cp .env.example .env
# edit .env locally; .env is ignored by git
python prepare_data.py --story 1 --weeks 10
```

`DATA_GEN_MODEL` in `common.py` is the model identifier sent to the configured
endpoint. If your provider uses a different identifier, change the constant or
map that public name in your own gateway. Generated data may vary because LLM
sampling and provider implementations are not deterministic.

## Feedback modes

The public CLI uses the same terms as the Camera-Ready paper:

- `explicit`: an incorrect-answer correction also states the relevant memory
  preference.
- `implicit`: the correction supplies the answer but omits the preference, so
  the updater must infer it from interaction history.

## Validation

Validate an existing story without making an API call:

```bash
python prepare_data.py --validate --story 1 --weeks 10
```

The validator checks required files, weekly structure, conversations, Golden
Memories, QA items, and feedback fields.
