# RUDRA Phase 03.1 shared training

## Running locally

Run the PowerShell commands from the repository root. Supply a new directory for each launch. The scripts reuse the repository virtual environment.

~~~powershell
./scripts/run_phase03_1_tests.ps1
./scripts/run_phase03_1.ps1 -OutputRoot runs/phase03_1_founder_demo
./scripts/start_shared_training.ps1 -Mode start -RunDir runs/phase03_1_manual -Rounds 300
~~~

Run the following commands in a second terminal while the manual run is active. An eligible transfer needs a committed round and an active foreground launcher. The return target is `host_a`. Equivalent commands appear under `rudra cluster --help`.

~~~powershell
./scripts/start_shared_training.ps1 -Mode status -RunDir runs/phase03_1_manual
./scripts/start_shared_training.ps1 -Mode workers -RunDir runs/phase03_1_manual
./scripts/start_shared_training.ps1 -Mode transfer-host -RunDir runs/phase03_1_manual -Target host_b
./scripts/start_shared_training.ps1 -Mode stop -RunDir runs/phase03_1_manual
~~~

The launcher prints actual worker interpreter PIDs, host and epoch, model version, completed and assigned tasks, last committed loss, checkpoint status, framed communication bytes, process-tree RSS, available RAM, optional NVML device memory and notable events. The demo writes an offline HTML report and terminal captures to the run directory.

## Protocol and trust

The host binds an ephemeral port on `127.0.0.1`. A socket carries one UTF-8 JSON request and one response per connection, each preceded by a four-byte network-order length. Frames are capped at 32 KiB. Each read has a deadline and the listener uses a bounded connection queue. This narrow format supports strict size checks before decoding and uses only the Python standard library for transport.

Workers register their identity, PID, task and device, claim their assigned slot, retrieve a hash-pinned model, submit gradients, poll status and disconnect. Claims and other requests refresh heartbeats. Workers reconnect on a new endpoint and register again under its epoch. Local control commands authenticate the administrator against the authority database. Independently launched coordinators authenticate with individually scoped credentials. Credentials are generated per run, passed to child processes through the environment and kept outside transfer manifests. Plain loopback transport and local files assume trust in the workstation account. Same-user filesystem access remains privileged.

The registered `linear_fp64` and `torch_mlp_fp32` tasks generate deterministic, disjoint sample ranges. Workers submit a fixed ordered vector of gradient sums and a validated sample count for their slot. Messages fail on invalid schema, identity, shape, dtype, nonfinite values, oversized payload, stale model/epoch/attempt, unexpected count or changed replay. A repeat of an already accepted identical contribution returns its original ID. The coordinator combines both fixed slots as `G = sum(worker_gradients) / sum(valid_counts)`, clips the global gradient, updates momentum SGD once and advances its learning-rate schedule once. A missing slot stalls or retries the same samples. A masked-token task can extend the same weighted-sum strategy by defining eligible counts and a new validated task contract.

## Durable state, migration and recovery

One local SQLite WAL database with FULL synchronous commits holds membership, capability registrations, leases, accepted updates, round identity, checkpoints, transfer tickets and recovery events. The primary key on rounds and the unique contribution identity prevent repeated application. Retention grows with the run and has no 4,096-entry contribution limit. The prototype caps planned workload length at 1,000 rounds per run and supports two assigned worker identities.

Each small immutable JSON generation has validated parameter names and finite numeric vectors, content hash, byte count, cluster/run/model/data identity, model version, optimizer momentum, scheduler step and learning rate, cursor and fixture seed. The task uses deterministic sample generation after initialization and has no worker RNG state to replay. Checkpoint publication flushes complete files and verifies two distinct local file copies before committing the SQLite reference. Local file-level replicas are on one machine. Full disk or workstation loss remains outside that durability guarantee.

Administrator authorization creates a transfer ticket at a committed boundary, writes a manifest bound to the checkpoint and ledger digest, and quiesces the current coordinator. Jobs beyond the committed boundary are explicitly abandoned for the old epoch. The independently launched target verifies the manifest, copies the checkpoint to its own directory and verifies both copies. SQLite validates the ticket, durable ledger and checkpoint again inside the promotion transaction. Only that transaction advances the epoch. The old coordinator's transaction compares host, epoch and process instance against the same authority, including after restart or delayed requests. When a local transfer is interrupted, unlinked temporary copies have no authority and a complete verified copy can be reused.

Expired or disconnected work is reissued with a new attempt. An accepted but lost reply is recoverable through the same update identity or a claim that finds the accepted contribution. A coordinator crash before commit can leave unreferenced generations. A restart uses the last SQLite reference and reuses a byte-identical generation if the transaction did not commit. A crash after commit resumes at the next round. The fixture injects both failures and terminates the actual worker interpreter. The foreground launcher permits up to two same-identity restarts per run and records each in SQLite. Each host runs in its own working directory. Authority lock or missing authority halts progress. Launchers bound their runtime and check RAM before and during work. The PyTorch demonstration uses one CPU worker interpreter at a time, alternating the two identities, to limit process-tree RAM. NVML figures cover the device as a whole.

## Future network operation

SQLite and both file copies are single-workstation dependencies. Future physical-node operation needs authenticated encrypted transport, independent durable replicas, majority coordination and persistent fencing at each mutation. A competing host must pause if quorum or the last acknowledged generation cannot be verified. An independent arbiter is required to resolve an ambiguous two-node partition. The future recovery-point target is zero lost acknowledged rounds under the selected replica policy. Failure detection, quorum, replica availability and reconnect time determine the recovery-time objective. These network capabilities require their own implementation and physical testing.

## Code map

| Module | Responsibility |
| --- | --- |
| `distributed/training.py` | Trusted task configuration, numeric validation, aggregation, optimizer and reference comparison inputs |
| `distributed/artifacts.py` | Bounded schema, flushed immutable files, verified primary and replica, copy to target |
| `distributed/authority.py` | Credentials by role, durable leases and rounds, transfer tickets and transactional fencing |
| `distributed/process.py` | Foreground loopback coordinator and independent worker entry points |
| `distributed/runner.py` | Local launcher, process limits, migration and recovery experiments, console |
| `distributed/cli.py` and `reporting.py` | Founder commands and sanitized measurements |

The Phase 03 simulation and checkpoint interfaces remain available under their original commands.
