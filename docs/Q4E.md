# q4e: several conversations at once on Qwen4-35B-A3B

[← back to the README](../README.md)

> ⚠️ **Measured on one machine only** (two Tesla P100 16 GB, 125 W a card). Reports are welcome.

**q4e** is an inference engine we wrote from scratch for **Qwen4-35B-A3B** (Unsloth's UD-Q4_K_XL) on two Tesla P100 16 GB,
made for **serving several conversations at the same time**: up to four decode together in one window, each with its own
drafts (the model's MTP layer and prompt lookup), and every answer is the one that conversation gets alone, bit for bit.

It holds no Strata code. Strata's server (v0.2.9, taught Qwen4 by `engine-q35/serve_qwen4.py`) runs it over Strata's engine
line protocol, so the OpenAI and Anthropic APIs, tool calls, streaming and reasoning efforts are the same as with
`strata-split-2`.

**Which engine for Qwen4-35B-A3B?**

- One conversation at a time (one user, one agent): `strata-split-2`, [docs/QWEN4-35B.md](QWEN4-35B.md). It is faster on
  code edits and long reads, and it reads pictures.
- Several at once (a chat app and a coding agent together, a small team, a few agents): **q4e**.

## Numbers

Same machine and server, 768k profile, `--batch 4`, 125 W a card, temperature 0. Fresh answers (400 tokens) and file edits
(a Python and a Markdown file, two edits each, 700-1,400 tokens), sent all at once; tok/s in all over the group's wall time,
prompt reads included (in brackets: the sum of the conversations' own decode rates). Medians of five runs of q4e, means of
two runs of Strata.

| Conversations at once | **q4e** | `strata-split-2 --batch 4` |
|---|---|---|
| 1, fresh | 145 | 145 |
| 2, fresh | **170.9** (203.4) | 167.9 (181.3) |
| 4, fresh | **214.5** (227.2) | 197.4 (217.2) |
| 1, edits (Py / Md) | 254 / 265 | **272 / 285** |
| 2, edits | 225.5 (235.1) | **243.9** (254.7) |
| 4, edits | **237.2** (277.3) | 227.2 (246.7) |
| Same answers as alone | **all** | fresh 0 of 6, edits 4 of 6 |

The totals move by up to 12 % from one run to the next (the order the prompts get read in). With Strata's own batching the
fresh answers part from the ones they get alone after about 30 tokens: its windows do not give each row the same sums in
every window size. q4e's do.

**One conversation at a time** through the same profile (the server runs a lone conversation on q4e's single-conversation
path): fresh writing 145 tok/s, edits 254 / 265 tok/s, a 36k read at 1,497 tok/s. `strata-split-2` with its own 768k
profile: 145, 272 / 285 and 1,681.

## How the conversations share a window

- **One window, every conversation's rows.** A window holds up to 16 rows: each conversation's next token and its drafts, one
  conversation after the other. Its layout (which slot, which rows, at which position) is a small table on the cards.
  - The kernels that do not depend on the conversation (the dense products, the HC mixers, the router, the experts, the
    head, the exchanges between the cards) take all the rows at once.
  - The ones that do (PLE's conv, the GDN recurrence, QSA's indexer, the attention, the two tiers of K/V) find each row's
    conversation in the table and do for it what a window of that conversation alone does, in one launch for all of them.
  - A window of four conversations with two rows each costs what a window of eight rows of one conversation costs
    (30.2 against 31.0 ms); graphs are made per row count, not per layout.
- **Exact.** Each row's sums are those of the same row in a window of its conversation alone, so every answer is the one it
  gets alone: checked with 2, 3 and 4 conversations, with MTP drafts, prompt lookup and both, and through the server.
- **Each conversation drafts for itself.**
  - The MTP layer runs over every row of the window right after it (on the cards, no step back to the host), so each
    conversation's first draft for its next window is ready; further drafts are one MTP window of a row per conversation.
  - Prompt lookup drafts from each conversation's own text (long runs in edits).
  - The plan: each further draft's chance to stand (each conversation's record per draft position) against what a row more
    costs the window (measured as it runs), up to the full window. It is made twice, with the MTP layer and its run after the
    window, and with prompt lookup only and no MTP run (with four conversations the MTP layer does not pay); the one with
    more tokens a millisecond is taken.
- **Slots.** Slot 0 holds up to 786,432 positions (its K/V in two tiers: every position in host memory, a cache of blocks on
  the cards). On 16 GB cards the other three hold 8,192 positions each, on the cards. A prompt is read in slot 0 by the
  chunked read; the conversation there moves to a free slot first. When slot 0's conversation is too long to move, the new
  prompt is read in a free slot by the windows instead (slower, but the others keep writing).
- **Parked conversations.** A conversation is copied to page-locked host memory (4 GB a card) before anything writes over its
  slot, and so is every prompt as read up to its last token: a prompt sent again, or a conversation's next turn, reads only
  what is new (a 1,443-token prompt sent again: 33 ms).
- A single conversation left alone goes back to the single-conversation path (Strata's server does this), with its full drafts.

## Correctness

- **Drafted output equals undrafted output, bit for bit.** Every window size (1 to 16 tokens) has its own kernels and CUDA
  graph, and each token's sums are the same in every window size and in every layout of several conversations.
- **K/V in f16**, as llama.cpp's default cache. First-token KL against llama.cpp on 16 prompts: median 0.00101, mean 0.0230,
  the same first token in 15 of 16 (with f32 K/V: 0.00099 / 0.0225 / 15). On 4 long prompts (2.5k-14k) against llama.cpp
  with f32 K/V: mean KL 0.081.
- **Two tiers give the same bits as one.** A 120k prompt read with a cache of 40,960 positions on the cards and the rest in
  host memory gives the same logits and tokens as with every position on the cards.
- A prompt read by the windows in an extra slot (above) sums in f32 where the chunked read multiplies in f16: its first
  tokens can differ a little from the same prompt read in slot 0.
- No lossy switch: every expert of every token is computed, every sum is f32 (the chunked read multiplies in f16 and adds in f32).

## How it works

- **Both cards on every layer.** Each card holds half of every expert's FF, half of the GDN value heads, one of the two K/V
  heads and half of the vocabulary. Two partial-sum exchanges a layer go card to card (P2P).
- **Windows of 1 to 16 tokens** run as CUDA graphs, with the MTP layer folded in after the head.
- **Prompts are read in chunks** of 2048-4096 tokens, as two halves whose exchanges overlap the other half's work.
- **QSA**, Qwen4's sparse attention: past 2,051 tokens a token attends to the 512 best blocks of 4 positions by the indexer's
  scores, and its own last block. Each card scores and selects for one half of a chunk; the selection reads again only the
  groups of blocks whose best score can be among the 512.
- **Long contexts:** every position's K/V in pinned host memory past what the cards hold, the cards keeping a cache of
  blocks (a clock evicts them), the chunked read streaming K/V in segments, checkpoints of the recurrent state every 65,536
  positions of a read.

## Build and run

Needs CUDA 12.x (CUDA 13 has no sm_60), g++ 13 or older, two P100 16 GB that can reach each other (P2P), and 64 GB of RAM
(the K/V host tier is ~22 GB at 768k, the token tables ~12 GB, the parked conversations 8 GB).

```bash
bash engine-q4e/build.sh                                                   # 6-10 minutes: engine-q4e/build/q4e
bash setup.sh /data/qwen4-35b-q4e --model qwen4_35b --engine q4e          # the model (36 GB), Strata v0.2.9's server, the profile
bash run.sh /data/qwen4-35b-q4e                                            # OpenAI-compatible API on http://127.0.0.1:8080/v1
```

- `--models /data/qwen4-35b/models` shares the model files with a `strata-split-2` setup.
- `setup.sh` writes `profile.json` from `profile/qwen4-35b-q4e-768k.template.json`: 786,432 positions, `--batch 4` with
  extra slots of 8,192 positions, the MTP drafter (`--mtp nextn`, its layer is in the GGUF), prompt lookup up to 15 tokens.
- For larger extra slots, give up some of slot 0's cache on the cards: `Q4E_SLOT_CTX` (the engine says at load how many slots
  of that size fit, and lowers the count if they do not).

## Settings

| Variable | Default (profile) | What |
|---|---|---|
| `--batch N` | 4 | conversations at once (1: one at a time) |
| `Q4E_SLOT_CTX` | 16384 (8192) | positions of each extra slot |
| `Q4E_KV_KEEP_TIER_MIB` | 2000 (1500) | card memory left beside K/V with two tiers (the chunked read's) |
| `Q4E_KV_MIN_CACHE` | 65536 (20480) | the least positions of slot 0's cache on the cards; fewer extra slots if they would make it smaller |
| `Q4E_PARK_MIB` | 4000 | page-locked host memory a card for parked conversations (0: none) |
| `Q4E_PARK_MIN` | 256 | shorter conversations are not parked |
| `Q4E_PARK_PROMPT_MAX` | 32768 | prompts of up to this many positions are parked as read |
| `Q4E_BATCH_DRAFTS` | 1 | 0: one token a conversation a window, no drafts |
| `Q4E_BATCH_CHAIN_MS` | 1.5 | the plan's price of an MTP chain step |
| `Q4E_BATCH_PROF` | 0 | 1: each window of several conversations, its plan and ms, on stderr |
| `Q4E_CTX` | `--max-context` | positions of K/V (a multiple of 256) |
| `Q4E_KV_KEEP_MIB` | 1500 | card memory left beside K/V when every position fits on the cards |
| `Q4E_KV_CACHE` | as fits | at most this many positions on the cards (tests) |
| `Q4E_CKP_EVERY` | 65536 | positions between host checkpoints of a read |
| `Q4E_PF_CHUNK` | by free memory | the read's chunk (4096 / 3072 / 2048; 2048 with `--batch` above 1) |
| `Q4E_DRAFT_MIN_P` | 0.6 | the MTP draft gate |
| `Q4E_XCHG=host` | P2P | exchanges through pinned host memory |

Tests that run on the cards: `Q4E_MULTI=n` with `--prompts` decodes n prompts together and writes their tokens, to compare
with the same prompts alone; `Q4E_MBENCH=5;3,2;2,2,2,2` times windows of those layouts (rows a conversation).

## Limits

- No pictures (use `strata-split-2`).
- With the 768k profile on 16 GB cards, the extra slots hold 8,192 positions each. A short prompt that comes while a long
  conversation is writing in slot 0 is read in a free extra slot (a 12,200-token conversation writing, two short questions
  read in 160 ms each and answered alongside it). A fifth conversation, or a second one longer than an extra slot while slot
  0's is writing, waits: Strata's server retries for about 12 s, then answers 503 "try again".
- One conversation alone is a little slower than `strata-split-2` on edits and long reads (above).
- Two cards only.

## Credits

[Strata](https://github.com/Niko1221/Strata)'s server and engine protocol serve q4e; the split engine of
[sFNX](https://github.com/johnfink8/sfnx) and Strata showed what two cards can do together on one layer. llama.cpp is the
reference q4e is checked against.
