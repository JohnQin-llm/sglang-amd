# Muse Spark Open on 4x MI455X (TP4 / EP4): the SGLang side

This branch (`mi455x/tp4-serving`) is SGLang `afeee9ccff`, the SGLang of
`lmsysorg/sglang-rocm:v1.0.0-rocm101-mi45x-20261215`, plus four commits. The commits change or add 36 files
under `python/sglang`: 26 modified, 10 added. Together with the sgl-amd-mono monokernels they serve Muse Spark Open
816B (Quark MXFP4) with the DFlash2 draft on one node of 4x MI455X (gfx1250).

The monokernels, the launch scripts and the full guide live in the sgl-amd-mono fork, branch `mi455x/tp4-mono`:

- `sgl_amd_mono/muse_spark/README.md`: what the launches cover, widths, numerics, results, limits.
- `scripts/muse_spark_tp4/`: `launch.sh c1|c8|c32`, the environment files, `sglang_overlay.sh`, and the AgentX
  client with the InferenceX metric (`agentx.sh`, `agx_req.py`).

## Commits

| Commit | What |
| --- | --- |
| stock-path per-layer kernels | QKV + gate projection with QK-norm / RoPE / FP8 cache store, the norm-residual boundary kernel, the gfx1250 decode GEMM table and o_proj small-M kernel, verify attention splits, MoE align / BF16 expert tile / routing glue, and the FP8 joint router (off) |
| DFlash2 draft-side kernels | draft split-KV attention, the draft selection in five launches, the draft fc on the row-major split-K launch |
| eager-section folds | fewer launches and host syncs between the target and draft CUDA graphs (verify commit, draft prep, KV commit, verify metadata, one D2H, one all-gather, full embedding table) |
| sharded pooler / unpooler, per-N lm_head, MoE warm-up | the pieces the c=32 point adds: router pooler / unpooler split over TP4, lm_head split-K configs at 17-64 rows, the A8W4 MoE warm-up at load |

Almost every new knob defaults to stock behavior; the exceptions are listed under Defaults below. Three gfx1250
changes also apply without a knob:

- The DFlash draft's QKV / down / gate-up `nn.Linear` calls at up to 64 rows run on aiter's tgemm instead of the
  row-major launch. This affects the draft only.
- The lm_head split-K takes per-N configs for the TP4 head shard at 17-64 rows. These keep the same K order and are
  bitwise.
- `SGLANG_MUSE_QKV_FUSED=1` routes 17-32 rows to the streaming kernel. This is bitwise.

## Deploying

Run the image and mount the 36 files over its tree: `sglang_overlay.sh <this checkout>` in the sgl-amd-mono branch
prints the `docker run` arguments. You can instead check this branch out in the image's `/sgl-workspace/sglang`.
Then start the server with `launch.sh` from the sgl-amd-mono branch, which sources the knobs below.

## Knobs as served

The `c1 / c8` and `c32` columns give the values the measured runs set. A dash means the knob was not set.
Numerics are stated against stock SGLang.

| Knob | c1 / c8 | c32 | What | Numerics |
| --- | --- | --- | --- | --- |
| `SGLANG_MUSE_COMPACT_REBUILD_FUSED` | 1 | 1 | compact draft lengths and the req-to-token rebuild in one launch | bitwise |
| `SGLANG_MUSE_SET_KV_ONE_LAUNCH` | 1 | 1 | draft KV commit: per-layer FP8 prefix-valid writes as one launch | bitwise |
| `SGLANG_MUSE_SCHED_ON_FORWARD_STREAM` | 1 | 1 | scheduler GPU work on the forward stream | bitwise |
| `SGLANG_MUSE_VERIFY_COMMIT_FUSED` | 1 | 1 | greedy verify commit (cross-rank argmax merge, accept / bonus, relay writes) in one launch | bitwise |
| `SGLANG_MUSE_DRAFT_PREP_FOLD` | 1 | 1 | cached draft `num_token_non_padded` | bitwise |
| `SGLANG_MUSE_KVPROJ_SUM_FOLD` | 1 | 1 | draft KV projection split-K sum inside the norm / RoPE kernel | bitwise |
| `SGLANG_MUSE_VERIFY_META_FOLD` | 1 | 1 | verify metadata (page tables, KV lengths, qo_indptr) in one launch | bitwise |
| `SGLANG_MUSE_ONE_D2H` | 1 | 1 | one device-to-host copy for accepted tokens and lengths | bitwise |
| `SGLANG_MUSE_DRAFT_SELECT_GFX1250` | 1 | 1 | DFlash2 draft selection in five launches | bitwise |
| `SGLANG_MUSE_DRAFT_FULL_EMBED` | 1 | - | draft block embedding from a gathered, normalized full table (about 3.1 GiB per GPU) | bitwise (a -0.0 in the table is logged) |
| `SGLANG_MUSE_ONE_GATHER`, `_ONE_GATHER_MERGE` | - | 1 | argmax rows and the draft fc slice in one all-gather | draft only, rounding: bitwise against SGLang's own fc projection, but it bypasses the sgl-amd-mono draft fc override, so draft rounding differs from the mono's |
| `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY`, `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS`, `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH` | 1 | 1 | existing SGLang options | bitwise |
| `SGLANG_ROCM_MUSE_GFX1250_MOE_WARMUP` | 0 | - (row list) | A8W4 MoE prefill variants built at load | startup only |
| `SGLANG_MUSE_QKV_TDM`, `_QKV_SPLIT_EPI` | - | 1 | QKV + gate projection: TDM split-K partials and split epilogue at up to 16 rows | bitwise |
| `SGLANG_MUSE_QKV_FUSED` | - (default 1) | 1 | streaming partials at 17-32 rows | bitwise |
| `SGLANG_MUSE_NORM_RESIDUAL_HOIST` | - | 1 | hoisted-load norm-residual boundary kernel | bitwise |
| `SGLANG_GFX1250_DECODE_GEMM`, `_SHAPES` | - | 1, `8192x2048,14336x8192,8192x7168` | gfx1250 decode GEMM table for these shapes | float64 error equal to stock |
| `SGLANG_MUSE_OPROJ_SMALL_M` | - | 1 | o_proj small-M kernel at 1-64 rows | float64 error equal to stock |
| `SGLANG_MUSE_VERIFY_FULL_SPLITS`, `_SWA_SPLITS` | - | 128, 32 | verify attention split counts at one sequence | reduction order |
| `SGLANG_MUSE_VERIFY_FULL_FP8_SMALL` | - | 0 | full layers at one sequence in exact BF16 QK / PV instead of FP8 Q / P | error about 12x lower than stock's |
| `SGLANG_MUSE_ALIGN_SMALL_VEC`, `SGLANG_MUSE_BF16_SMALL_GFX1250`, `SGLANG_ROCM_MUSE_GFX1250_MOE_GLUE` | - | 1 | MoE: vectorized small-M align, BF16 expert small tile (layers 0 / 61), one-launch routing and quant glue | bitwise |
| `AITER_CONFIG_GROUPED_FMOE` | - | `gfx1250_tp4_ep4_a8w4_merged_fmoe.csv` | grouped-MoE tile table for TP4 / EP4 A8W4 (in the sgl-amd-mono branch's `scripts/muse_spark_tp4/cfg/`) | tile choice |
| `SGLANG_MUSE_DRAFT_ATTN_SPLITS`, `_BLOCK_N`, `_MAX_BS` | - | 32, 64, 2 | draft split-KV attention at up to 2 requests | draft only, at most 1 BF16 ulp |
| `SGLANG_MUSE_FC_TP4_ROWMAJOR` | - | 1 | draft fc slice on the row-major split-K launch | draft only, rounding |
| `SGLANG_MUSE_GFX1250_SHARDED_PROJ`, `_SHARDED_PROJ_EXACT` | - | 1, 0 | router pooler / unpooler split over TP4, gathered inside the consumer kernels with bounded polls | fast mode: fixed-order K split, error against float64 about 6x lower than stock's; `EXACT=1` is bitwise |

`launch.sh` also sets these existing SGLang / ROCm options at c8 and c32: `SGLANG_OPT_SCHEDULER_SHM_SYNC=1` and
`HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`.

### Defaults

Code defaults that differ from 0 / unset:

- `SGLANG_MUSE_QKV_FUSED=1`.
- `SGLANG_ROCM_MUSE_GFX1250_MOE_WARMUP`: a row list; `0` disables it.
- `SGLANG_MUSE_DRAFT_ATTN_MAX_BS=2`.
- `SGLANG_MUSE_VERIFY_SPLITS_MAX_SEQS=1`.

### Opt-in knobs not served

- `SGLANG_MUSE_NO_DEAD_EVENTS`: drops GPU event records nothing waits on.
- `SGLANG_MUSE_PREP_TRIM`: two replay-prep trims. Not recommended; leave it off. It gave no measurable gain, and it
  is suspected of changing greedy tokens. The code stays in the branch, off by default.
- `SGLANG_MUSE_FP8_JOINT_GFX1250`: the FP8 joint router / pooler at up to 16 rows. It changes numerics.
- `SGLANG_MUSE_SHARDED_PROJ_EXACT=1`: test mode.
- `SGLANG_MUSE_OPLOG`: a debug-only per-rank log of two decode steps' eager ops.

## Limits

- The branch is a set of files over `afeee9ccff`, not a rebase onto newer SGLang.
- The kernels target gfx1250 at TP4 / EP4; the knobs were measured only there.
