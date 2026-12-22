# Inspect a checkpoint on CPU

The optional `engram-parser` feature enables the published 0.3.0 reader with
Safetensors support. It requires Rust 1.97.1 or newer. The default build can
read saved documents without the parser.

Run from the workspace root. Each command writes a JSON report to stdout.

```sh
cargo run --features engram-parser -- checkpoint fixtures/engram-parser/dense.gguf
cargo run --features engram-parser -- checkpoint fixtures/engram-parser/sharded
cargo run --features engram-parser -- checkpoint fixtures/engram-parser/experts.safetensors \
  --attach fixtures/neuromod/lif target/experiment-with-checkpoint
```

Use a GGUF file, a Safetensors file, a Safetensors index, or a directory
that the parser can resolve. The supplied path must resolve to a regular file
or directory. Keep input files unchanged throughout inspection.
Hashing streams all input bytes in a separate pass. **GGUF requires memory
for the full file** because 0.3.0 loads it for expert enumeration. The CLI
warns on stderr before opening any regular input of at least 256 MiB.
This includes files whose names do not reveal the format. Missing or
malformed checkpoints fail with a nonzero exit and no JSON report.

## Reading the report

- `caption` records the parser and version, supplied path, detected container
  format, SHA-256, resolved index (if any) and tensor source files. Check
  the path and metadata for private information before sharing a report.
- `metadata` contains the parser's checkpoint metadata. Non-finite numbers
  appear as strings.
- `tensors` sorts by name. Each row has the normalized outermost-first
  shape, native dtype, `packing/storage` (packed, unpacked or unknown),
  byte length, source and Safetensors labels. An empty list means the
  manifest supplied no labels. GGUF has no such manifest and uses null.
  Storage describes the representation on disk. The adapter never
  dequantizes weights.
- `moe` appears only with expert evidence. GGUF supplies ordered
  `[block, expert]` pairs from `list_experts`. Safetensors supplies manifest
  **candidates**, including groups and their original weight kinds, even
  `unknown`. A router alone does not establish expert presence.
- `moe_omitted` explains when GGUF enumeration exceeds 1,000,000
  parser-reported pairs before deduplication. If a tensor could exceed the
  remaining budget, the adapter asks the 0.3.0 parser about at most two
  outer slices. Only stacked weights can return two pairs from those slices.
  Dense tensors consume no budget regardless of shape. If the limit is
  exceeded, the full inventory still renders and expert presence remains
  unknown.

## Digest convention

A single file uses SHA-256 of its exact bytes. For an index or directory,
use one SHA-256 stream. Feed the parser-resolved index first when present,
then each distinct shard in ascending UTF-8 byte order of the relative
names from `CheckpointSource.files`. For each file feed, in order,

1. UTF-8 name length in bytes as a little-endian unsigned 64-bit integer
2. relative name bytes
3. file length in bytes encoded the same way
4. raw file bytes

The root directory is excluded. Opening the pinned sharded directory or
its index yields `d87e9af444c4d26fcd1450cf67b342496fb192189531b20c1c64577fb7bbe9e0`.
Use UTF-8 filenames for the index and shards. For directory input every entry
name must be UTF-8 because 0.3.0 reopens files by display name.
If the parser cannot name all inspected shards, inspection fails to avoid
publishing a partial digest.

## Experiment bundles

`--attach <BUNDLE_DIR> <NEW_DIR>` copies the original channel payloads byte
for byte, preserving float64 spike amplitudes. Keep the input experiment
unchanged during attachment. The writer opens payloads relative to the
source directory handle and validates the copy in a temporary directory
beside the destination. It preserves original producer records and extensions
as raw JSON, including numeric precision. Both builds validate the manifest
with the same reader. The writer publishes the entire bundle
with one rename. Choose a path outside the source bundle with an existing,
writable parent. The destination must not exist, even as an empty directory.

**Mounts and aliases.** Use a destination that is physically separate from
the source tree. The writer checks canonical paths. On Unix it also compares
the source root's device and inode with each visible destination ancestor.
A bind mount of a source subdirectory such as `channels/` can hide the
source root from that check. Such destinations are unsupported and can
create files inside the original experiment. Choose a sibling of the
original bundle under a trusted parent and keep the mount layout stable.

On Unix the staged and published directory is owner-only. The resolved
parent and every ancestor must belong to the caller or root. Group- or
world-writable directories must have the sticky bit set, as on a typical
`/tmp`. On macOS, choose a path without extended access grants on the
parent or its ancestors. These grants can override private mode bits.

On Windows the writer creates a locked staging directory with access
restricted to the current user from the start. The destination
filesystem must support Windows access control lists.

Publication requires a rename that refuses to replace an existing directory.
Attachment supports Windows, Linux, Android and macOS. It fails if the
filesystem cannot provide this guarantee. If interrupted before publication,
retry with the same destination.

If the CLI publishes the bundle but cannot write or flush the report to
stdout, it exits with status 3 and prints the published path if stderr is available.
Read the saved `checkpoint` document there instead of retrying the attachment.

Unknown manifest fields, unsupported layouts and conflicting producer or
channel IDs fail the copy.
To attach a different checkpoint, start from the original experiment.
Attachment leaves the original manifest and channel payloads unchanged.

In Rust, pass `CheckpointReport::inspect(path)?` to
`builder.contribute(&report)?` on an existing `BundleBuilder`. The
`engram-parser` producer contributes the same JSON as the CLI under the
`checkpoint` diagnostics channel with document layout and `time: "static"`.
Only the experiment owns a timebase and grid. Read the document in either
build with `ExperimentBundle::open(dir)?.load_document("checkpoint")?`.

## Pinned fixtures

The synthetic inputs in [fixtures/engram-parser](../fixtures/engram-parser/)
come from [the 0.3.0 source revision](https://github.com/rmems/engram-parser/tree/f02c935864c36fcc48972fb7cca70d1926d7809f).

| Input | Upstream source |
| --- | --- |
| `dense.gguf` | `tests/checkpoint_api.rs` → `gguf_fixture().0` |
| `experts.gguf` | `tests/gguf_smoke.rs` → `extracts_stacked_q8_0_expert_slices` bytes from `build_gguf` |
| `experts.safetensors` | `src/safetensors/tests.rs` → expert record from `unknown_expert_weight_kind_is_retained`, serialized with the upstream `write_safetensors` zero payload helper |
| `sharded/` | Unmodified `tests/fixtures/safetensors/sharded/` index and both shards |

The third example generated the pinned `bundle/` from the existing
neuromod fixture. It demonstrates document attachment only. It makes no
claim that the recorded experiment used these weights.
