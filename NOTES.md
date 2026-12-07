# Tutor Notes

Notes for the tutor. Read at the start of each session. Update at the end.

## Learner preferences

- Communication: ASD-STE100 Simplified Technical English.
- Prefers diagrams and visualizations over long text. Tufte style, clean typography.
  A simple question does not need an HTML artifact.
- Hints first. No solution code unless the learner asks for it.
- Goal is storage strength, not fluency: use retrieval practice, shape tracing, and desirable difficulty.
- Pace and workflow (updated 2026-12-06, code first, then test predictions, then pytest):
  - Tutor supplies the file skeleton and 2 to 4 focused pytest test scaffolds with blanks (`...` / `# predict`) for expected values, shapes, and dtypes. Never give away the expected answers in tests.
  - Strict order:
    1. Learner implements the core mechanism in the module file first (10 to 30 lines).
    2. Learner fills in the `# predict` assertions in the test file by hand before running pytest.
    3. Learner runs pytest.
  - Never instruct the learner to edit or run tests before implementing the module file (avoids hitting `NotImplementedError` on an unimplemented skeleton).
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
| 2026-11-29 | Ch 2.6: Dataset + DataLoader         | Done. 6/6 tests pass with learner-predicted values, shapes, and dtypes. Switched to core-only coding + test scaffolds with prediction blanks. |
| 2026-12-06 | Ch 2.7–2.8: InputEmbeddings          | Done. 5/5 tests pass. Chapter 2 complete. Caught `len(token_ids)` vs `token_ids.shape[1]` bug and token-ID vs position-index confusion in `out[0, 2]` prediction. Locked in code-first workflow. |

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
| 2026-12-06 | Order + roles of zero_grad / backward / step | **Correct.** Got order and all three effects right (clears grads so they don't accumulate, computes new grads, updates weights). Re-check once more in Ch 3 for storage strength. |
| 2026-12-06 | Why `context_length == len(token_ids)` gives 0 windows | Core idea right; said "one stride" instead of "target shifted by 1 token". Clarified distinction. |
| 2026-12-06 | What is an embedding in concrete terms | Partial. Still gave high-level "vector representation of unstructured data" instead of "row of a trainable weight matrix indexed by integer ID". Re-check in Ch 3. |

## Next up: Ch 3.1–3.3 (Attention without trainable weights)

Not scaffolded yet. Next session plan:
1. **Recall (2–3 min, no notes):**
   - What is an embedding in concrete PyTorch terms (matrix shape + lookup behavior)?
   - For `token_ids` of shape `(B, T)`, what does `len(token_ids)` return vs `token_ids.shape[1]`?
   - Why can `(T, D)` be added to `(B, T, D)` in PyTorch?
   - Why does BPE not need `<|unk|>`? (from earlier review queue)
2. **Skim (5 min):** `LLMs-from-scratch/ch03/01_main-chapter-code/ch03.ipynb`, sections 3.1 to 3.3.
3. **Checkpoint questions before coding:**
   - What does a dot product between two token vectors measure?
   - Which axis receives softmax, and what does one row of attention weights represent?
   - How is a context vector built from attention weights and input vectors?
4. **Scaffold + Build -> Predict -> Test:**
   - Supply skeleton in `student/ch03/attention.py` and focused test scaffold with `# predict` blanks in `student/ch03/tests/test_attention.py`.
   - Strict order: learner implements `student/ch03/attention.py` first, then fills in `# predict` blanks by hand, then runs pytest.
5. **Compare** with `ch03.ipynb` sections 3.1–3.3.

## Review queue (spaced retrieval)

- Concrete definition of `nn.Embedding` (trainable matrix `(vocab_size, embedding_dim)`, integer ID selects a row).
- `len(tensor)` vs `tensor.shape[1]` on a `(B, T)` batch.
- Broadcasting `(T, D)` into `(B, T, D)`.
- Why does BPE not need `<|unk|>`? (fallback to sub-words and single bytes).
- Order and roles of `zero_grad()` / `backward()` / `step()` (one more check to confirm storage strength).
- Difference between target shift (always 1) and `stride` (window jump).
