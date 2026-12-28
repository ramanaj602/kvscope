# Tier simulation

`kvscope simulate` estimates what a tier under the GPU cache, in CPU memory
or on SSD, would have saved on a recorded run. It reads the merged trace
that `kvscope merge` writes, and takes about a second per 20 MB.

```sh
kvscope simulate run-60.jsonl --prefill prefill.csv
kvscope simulate run-60.jsonl --prefill prefill.csv \
  --tier cpu:64:25:25 --tier ssd:2000:5:3 --policy lru --policy pause-aware
```

A tier is `NAME:CAPACITY_GB:READ_GBPS:WRITE_GBPS`, per replica. The default
compares 256 GB of CPU memory at 25 GB/s with 2 TB SSDs at 2, 5 and 10 GB/s.
`--prefill` is the `prefill.csv` from `kvscope calibrate` on the same GPU
and model; without it every prompt is computed at `--prefill-tps`.
`--kv-bytes-per-token` defaults to Qwen3-8B's 147,456 (36 layers × 8 KV
heads × 128 dimensions × 2 for K and V × 2 bytes).

## How it works

The run's engine events stay exactly as they happened. On top of them:

1. **A block the engine evicts is written to the tier.** Only blocks the
   replica really held count, as in the classifier. A block already in the
   tier is refreshed, not written again.
2. **A request reads what it can from the tier.** After the request's
   cached prefix on the GPU, the prefix continues through blocks that are
   on the GPU or in the tier, and stops at the first block in neither.
   Blocks read from the tier are no longer computed; the rest of the
   prompt is, as before.
3. **The GPU's history doesn't change.** A block read back lands on the GPU
   just as a recomputed one does: vLLM stores it either way, and the
   recorded events already show that store. So the simulation needs no
   model of the GPU cache, and with an empty tier it reproduces
   `kvscope analyze` exactly (a test checks this).
4. **Writes happen on eviction, or with `--write-through` on store.** By
   default a block is written to the tier when the GPU evicts it, so the
   tier holds only what the GPU has lost. vLLM's own CPU offload writes each
   block when it is first stored, so the tier also holds blocks still on
   the GPU; `--write-through` models that.
5. **When the tier is full, it evicts by policy.** `lru` drops the least
   recently used block. `pause-aware` drops blocks last used by sessions
   that are running first, and keeps blocks of sessions that are paused
   right now (in a tool call or waiting on their user) until nothing else
   is left; within each group, least recently used first. On the H100
   runs it did worse than LRU when the tier was small, because the
   "running" sessions include those whose requests are queued in vLLM,
   which lose the most ([results](results.md#tier-simulation)).

Each tier and policy is simulated in the same pass over the trace. The
trace places each request at its admission (see `kvscope merge --at`), so
blocks lost while a request waited in vLLM's queue count as evicted, and a
tier can hold them too.

## What it reports

| Column | Meaning |
|---|---|
| computed | Share of prompt tokens still computed with the tier. |
| prefill saved | GPU prefill seconds saved, and their share of the run's prefill time. Prefill time per request is its computed tokens divided by the calibrated speed for its prompt length. |
| TTFT p50, p95 | For the requests that read from the tier: read time minus prefill time saved, so negative is faster. p95 is the slowest 5% of them. |
| p50 prefetch | The same, if the read happened during the pause, before the request arrived. |
| TB/day | Bytes written to the tier, scaled to a day at this run's rate: what an SSD's endurance rating has to cover. |

## Writing on eviction against writing through

With room to spare the two give the same savings: everything that comes
back is in the tier either way. With a small tier they don't. On
`h100-tb01-c12`, a 64 GB CPU tier with LRU eviction saves 78% of prefill
time when written on eviction, and 26% when written through, because the
write-through tier spends its space on blocks the GPU still holds. From
128 GB up both save 90–92%.

## Checked against a real tier

`h100-tb01-c12-cpu64` ran with vLLM's own 64 GB CPU offload, which writes
through. Simulating that run with the same tier (`--write-through`)
predicts 9.1M tokens read back from CPU; vLLM's counters say 14.5M, so the
estimate is about 37% low. That point is on the steep part of the curve,
where the tier holds about as many tokens as the GPU (1.0M predicted at
32 GB, 22.8M at 96 GB, about 30M from 128 GB up), and small differences in
what vLLM chooses to store move the result a lot. Treat estimates near
that cliff as rough, and those for tiers well above it as firmer.

## What it leaves out

- **Feedback.** A GPU that recomputes less serves the waiting requests
  sooner, and in a closed-loop replay those agents then send their next
  requests sooner too. A replay of fixed timestamps can't show that, so the
  time-to-first-token changes leave out queueing, which in these runs was
  often the larger part of the wait (a median of 64 s at 20 agents). One
  real run with an offload tier, against the simulated one, checks the
  estimate.
- **Reads competing with each other.** Each read uses the tier's full
  bandwidth; several sessions reading at once would share it.
- **The GPU's own eviction policy.** vLLM's LRU decides what leaves the
  GPU. Pause-aware eviction on the GPU itself would change the GPU's
  history, which this replay keeps fixed; it applies only to the tier.
- **Prefetch timing.** The prefetch column assumes the read finishes before
  the request arrives. Doing that for real means predicting when a pause
  ends.

## Choosing speeds

The pod used for these runs measured 3.8 GB/s writing and 1.1 GB/s reading
on its local disk, with one `dd` stream and direct I/O. That is a floor:
offload engines read many blocks at once. Data-center NVMe drives read at
several GB/s each, and CPU memory over PCIe 5.0 at tens of GB/s.
