# Finite retrieval workers

Run the module from the project root in the project environment. Batch and neural live commands acquire a real single-GPU lease through `infra.vast.lease`. Run them only for an authorized study job. No background service, automatic retry or lease extension is installed.

## Batch

Use the directory printed by `python -m retrieval prepare` as `$INDEX`.

```sh
python -m infra.retrieval_gpu run --search "$INDEX" --model dense --modalities image text
python -m infra.retrieval_gpu run --search "$INDEX" --model late --modalities image text
```

Each invocation checks the preparation manifest, source inventory, input digests and exact argument vectors in `gpu_jobs.json`. The two modalities are sequential by default. Omit a modality to skip it. The controller transfers a local Linux `uv` executable, explicit worker sources and the minimum inputs for the pending jobs. These are query IDs and text, the requested corpus files and their referenced images, plus verified recovery shards if any. Benchmark records, references, credentials, the database and host environment stay local.

The new worker uses a private directory, a Python 3.12 virtual environment, pinned CUDA dependencies installed through `uv pip` and a CUDA preflight. It runs each selected command without changing any arguments. Shards stream back over SSH as they complete. The receiver accepts only expected relative names, bounded lengths and matching byte digests, with exclusive file creation. It checks revision, input slice, IDs, numeric type, shape and offsets before retaining a shard.

Repeat the same command after an interruption. Under `$INDEX/gpu`, `.resume` holds checked shards and `.attempts` isolates unfinished results. A model lock prevents concurrent writes. Verified finished jobs are skipped. Invalid existing artifacts stop the command. Do not repair them in place.

The lease exits before local reconstruction. The controller concatenates shard matrices into the original NumPy layout, verifies the merged digests against the worker, checks vector norms in bounded blocks, validates complete rankings and atomically publishes each completed directory under `$INDEX/gpu/<model>-<modality>`. Interrupted transfers can require repeating the current shard or the scoring step. All neural encoding and scoring take place on CUDA.

## Live retrieval

After P2 is frozen, wrap one finite local harness command.

```sh
python -m infra.retrieval_gpu live -- python -m agent.stages.s3_agent --retrieval-cmd '{retrieval_cmd}' "$@"
```

The placeholder expands to a one-shot command accepted by the harness. It is also available to the child as `CARDIOCITE_RETRIEVAL_CMD`. The three standard stage modules receive the option automatically if omitted. The harness must use its default one-shot client mode. A child process with the inherited environment can also run the client directly.

```sh
python -m infra.retrieval_gpu search --query "$QUERY" --k 10
```

The private controller binds only to `127.0.0.1` on an ephemeral port. The client reads an owner-only session file. Access data never enters the remote process. The service serializes requests, validates returned page IDs, image identities, ranks and scores, and emits a JSON list on stdout. Logs contain query hashes and returned hits. If the selected channel requires translation of a German query, the host handles it using the frozen provider. For a private translator supply `--local-port PORT` before `--`.

A purely lexical selection stays on the host. A neural selection uses one persistent `python3 -m retrieval serve --worker` process over SSH stdio with the frozen corpus indices. The worker shares a query encoder across modalities of each selected model. A fixed warmup loads the encoders before starting the harness. No network listener runs on the worker. Child exit, deadline, signal or worker failure closes the service and exits the lease.

## Limits and records

Both commands accept `--seconds` from 60 through 21600 (default 10800), `--disk` in GB (default 140), `--mem` in MB (default 45000, or 75000 for two live models), and `--skip` followed by excluded machine IDs. The lease deadline includes startup and transport. Check the unique `runs/*-retrieval-*` directory for the manifest, dependency logs, per-file receipts or search events, and the provider release verification in `released.json` for a rented worker. Treat an absent release verification as unresolved and check the recorded lease identity. A hard host failure or uncatchable signal can prevent local cleanup.

## Offline verification

```sh
python -m pytest -p no:cacheprovider -q infra/retrieval_gpu/tests
```

The tests use temporary synthetic records, fixed vectors, local subprocesses and a real loopback socket. They exercise the actual retrieval client and P2 verifier. They do not provision a GPU, contact a model endpoint or execute neural inference. Remote installation and real GPU operation require a separate authorized run.
