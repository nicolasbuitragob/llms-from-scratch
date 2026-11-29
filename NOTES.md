# Tutor Notes

Notes for the tutor. Read at the start of each session. Update at the end.

## Learner preferences

- Communication: ASD-STE100 Simplified Technical English.
- Prefers diagrams and visualizations over long text. Tufte style, clean typography.
  A simple question does not need an HTML artifact.
- Hints first. No solution code unless the learner asks for it.
- Goal is storage strength, not fluency: use retrieval practice, shape tracing, and desirable difficulty.
- Pace and workflow (updated 2026-11-29, combo of core-only coding + test scaffolds with prediction blanks):
  - Tutor supplies the file skeleton and 2 to 4 focused pytest test scaffolds with blanks (`...` / `# predict`) for expected values, shapes, and dtypes. Never give away the expected answers in tests.
  - Learner fills in the predicted assertions before running pytest, then writes the core implementation themselves (10 to 30 lines of the real mechanism).
  - Skip defensive input-validation boilerplate and bloated test suites. Keep conceptual LLM edge cases (e.g., `context_length == len(token_ids)` giving 0 windows) as recall/predict questions, and only test an edge case when it is central (e.g., sequence length > context length in positional embeddings).
  - Learner can still add a quick sanity check when useful, without test-writing grind.
- Code must be clean: KISS, YAGNI, DRY. Imports at top of file.

## Session protocol

1. Recall: 2–3 questions on earlier topics (see review queue). No notes. Then give feedback.
2. Continue the current exercise from `study-plan.html`.
3. End: update `study-plan.html` statuses and this file.

## Progress log

| Date       | Topic                                | Result |
|------------|--------------------------------------|--------|
| (earlier)  | App A: tensors, modules, gradients   | Done. `student/ch01/warmup.py` + tests. |
| (earlier)  | Ch 1: pipeline notes, toy next-token | Done. Several corrections needed (see below). |
| (earlier)  | Ch 2.1–2.4: simple tokenizer         | Done. All tests pass. |
| (earlier)  | Ch 2.5: tiktoken BPE                 | Done. All tests pass. |
| 2026-10-10 | Ch 2.6: sliding windows / Dataset    | In progress. Loop body is empty. |
| 2026-10-11 | Ch 2.6: sliding windows              | Loop correct. Learned: expected values come from hand calculation, not a formula in the test; parametrize. Found the off-by-one only after writing targets by hand. Forgot the 3-window result once (recall slip). |

## Observed misconceptions (corrected in Ch 1)

- Thought `loss.backward()` also updates parameters. (It only fills `.grad`; `optimizer.step()` updates.)
- Thought tokens must be unique in the text. (Vocabulary entries are unique; tokens repeat.)
- Described a module as "the blueprint / computational graph". (A module holds parameters and defines `forward`.)

Check these again in recall questions. Storage strength is not yet proven.

## Recall results

| Date       | Question                          | Result |
|------------|-----------------------------------|--------|
| 2026-10-11 | Token / token ID / embedding      | Partial. Token and ID correct. Embedding vague: did not say "a row of a trainable weight matrix". |
| 2026-10-11 | What `loss.backward()` changes    | **Wrong again.** Said it changes params. Same misconception as Ch 1. Ask again next session. |
| 2026-10-11 | Why BPE needs no `<|unk|>`        | Partial. Said "byte pair encoding" but not the fallback to sub-words and single bytes. |
| 2026-10-11 | Order of zero_grad / backward / step | Wrong. Thinks backward computes the loss. Did not know `zero_grad()` or that gradients accumulate. |

## Open points for Ch 2.6 (dataset)

Keep it focused on the core LLM mechanics (skip defensive validation boilerplate):

- Turn `GPTDatasetV1` into a `torch.utils.data.Dataset` (`__init__` builds the sliding-window tensor pairs once, `__len__`, `__getitem__` returns `(input_tensor, target_tensor)` with `torch.long` dtype and shape `(context_length,)`).
- Add a thin `create_dataloader_v1` wrapper using `torch.utils.data.DataLoader` so batches have shape `(batch_size, context_length)`.
- Pass 4 focused test scaffolds (learner fills in expected values/shapes before running):
  1. Exact shifted pair values.
  2. Dataset length across different strides.
  3. Item shape `(context_length,)` and dtype `torch.long`.
  4. Batched `DataLoader` shape `(batch_size, context_length)`.
- Then move to Ch 2.7–2.8 (embeddings).

## Review queue (spaced retrieval)

- What is the order of `zero_grad()` / `backward()` / `step()`, and why does `zero_grad()` exist?
- What does `loss.backward()` change? What does it not change?
- Why are targets shifted one token forward?
- Why does `context_length == len(token_ids)` produce 0 windows?
- Why does BPE not need `<|unk|>`?
- Token vs token ID vs embedding.
