# CME295 Companion: Transformers & LLMs, Lecture by Lecture

A self-study companion for Stanford **CME295 "Transformers & Large Language Models"** (Autumn 2026, taught by Afshine and Shervine Amidi).

Each lecture gets its own folder with:

- a **lecture guide** (`README.md`): learning objectives, topics with video timestamps, key formulas, reading list
- **from-scratch code** (NumPy first, PyTorch where it helps) that implements the ideas in the lecture
- **tests** that pin the behaviour of that code: unit tests, Hypothesis property tests and doctests
- **exercises** to check your understanding

The code is written for reading. Each file is small, every tensor shape is annotated, and nothing is hidden behind a framework call until it has been built by hand once.

> This is an unofficial study resource. It is not affiliated with Stanford University or the course staff. Slides, videos and exams belong to their authors and are linked, not copied.

## Lectures

| # | Lecture | Date | Status |
|---|---|---|---|
| 01 | [Transformers](lectures/01-transformers/) | 2026-09-25 | 🟢 in progress |
| 02 | [Large Language Models](lectures/02-large-language-models/) | 2026-10-02 | ✅ done |
| 03 | [LLM Training](lectures/03-llm-training/) | 2026-10-09 | ✅ done |
| 04 | [Reinforcement Learning with LLMs](lectures/04-reinforcement-learning/) | 2026-10-16 | ✅ done |
| 05 | LLM Systems | 2026-10-30 | ⚪ planned |
| 06 | AI Agents | 2026-11-06 | ⚪ planned |
| 07 | LLM Evaluation | 2026-11-13 | ⚪ planned |
| 08 | Diffusion LLMs | 2026-11-20 | ⚪ planned |
| 09 | Trending Topics | 2026-12-04 | ⚪ planned |

The full plan (topics, objectives and code deliverables for every lecture) is in [SYLLABUS.md](SYLLABUS.md).

## Getting started

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GeenccMustafa/cme295-companion.git
cd cme295-companion
uv sync
uv run pytest
```

Run a lecture's demo:

```bash
uv run python lectures/01-transformers/demo.py
```

## Repository layout

```
cme295-companion/
├── SYLLABUS.md                  # course-wide plan
├── AGENTS.md                    # guidance for AI coding agents (CLAUDE.md imports it)
├── REVIEW.md                    # what a bad change looks like here
├── .claude/skills/              # agent workflows: lecture development, testing, review, ...
├── lectures/
│   ├── 01-transformers/
│   │   └── ...
│   ├── 02-large-language-models/
│   │   └── ...
│   ├── 03-llm-training/
│   │   └── ...
│   └── 04-reinforcement-learning/
│       ├── README.md            # lecture guide
│       ├── EXERCISES.md         # practice problems
│       ├── SOLUTIONS.md         # worked answers to the numeric exercises
│       ├── demo.py              # runnable walk-through
│       ├── l04/                 # the implementations, numbered in reading order:
│       │   ├── 1_rewards.py     #   1_rewards.py, 2_policy_gradient.py, ...
│       │   └── ...
│       └── tests/               # pytest suite for this lecture
└── pyproject.toml
```

Each lecture's package has a unique name (`l01`, `l02`, ...) so that all lectures can be tested in one run.

Inside a package the files are numbered in the order to read them (`1_tokenization.py`, `2_word2vec.py`, ...), which is also the order in which they build on each other. Read a lecture's README first, then the numbered files, then run its `demo.py`. In code the modules keep their short names: `from l01.attention import softmax` loads `l01/4_attention.py`.

## Working with AI coding agents

[AGENTS.md](AGENTS.md) describes the conventions, and [.claude/skills/](.claude/skills/) holds the workflows agents follow here, such as lecture development, test-driven and property-based testing, documentation and pre-merge verification. Some skills are adapted from [addyosmani/agent-skills](https://github.com/addyosmani/agent-skills) and [GeenccMustafa/claude-skills](https://github.com/GeenccMustafa/claude-skills); see [.claude/skills/README.md](.claude/skills/README.md).

## Official course resources

- Course site: <https://cme295.stanford.edu/>
- Syllabus: <https://cme295.stanford.edu/syllabus/>
- Lecture videos: YouTube playlist linked from the course site

## License

Code is released under the [MIT License](LICENSE). Course materials referenced here remain the property of their authors.
