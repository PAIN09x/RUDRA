# Planned cross-host handoff contract

The local authority stores the committed round, checkpoint identity, ordered applied updates, coordinator and fencing instance in SQLite. The Continuation II canonical test rotates leadership A → B → A within this authority and checks exact model and AdamW state. This setup uses a single database on one workstation.

A physical handoff requires one authority that can serialize admission, leadership changes and optimizer commits for both coordinators. An authenticated external service with durable compare-and-set and availability independent of either coordinator can provide this role. The source and target each have one persistent, distinct identity. Clients pin the authority identity and an authenticated endpoint. Authority decisions survive coordinator restart. Both clients fail closed when they cannot establish current authority.

## Proposed transition

1. The founder authorizes a specific target from an authenticated session and supplies the expected source identity, epoch and committed round. The authority freezes assignment at that committed boundary and invalidates pending work from the old epoch.
2. The source sends the committed checkpoint generation and its manifest to the target. The target verifies the content digest, scope, corpus, tokenizer, architecture and execution contract. The target verifies the checkpoint's source epoch and committed round and durably stages it by digest. Training artifacts omit private pairing material and worker credentials.
3. The target reports durable readiness to the authority with the authorized target identity and exact boundary digest. A compare-and-set changes the leader and strictly increments the epoch in one durable transaction. It binds the applied update ledger hash and target readiness to that epoch. The source has no further permission to publish rounds or authorize new jobs after this transaction.
4. The target restores the staged generation and committed history. It activates only with the returned epoch and verifies that the authority still recognizes its identity. Workers reauthenticate, observe the new epoch and obtain fresh assignments. Stale results are rejected before any optimizer update.

## Recovery requirements

- Before authority commit, the source can cancel an authorized transfer through the authority and resume at the unchanged committed boundary. An incomplete or corrupt target artifact grants no ownership.
- After authority commit, recovering the target uses the same epoch and matching staged generation. A repeated request is idempotent for the exact boundary and target. Rolling leadership back to the source requires a new authorized transition and a higher epoch.
- A coordinator partitioned from the authority suspends writes. Workers preserve last verified progress and reauthenticate when a current coordinator becomes reachable. Two candidates with unrelated local databases cannot establish a safe new epoch for the same run.

Production physical activation needs authenticated target readiness, an external authority implementation and verification against crash, corruption, restart and partition cases. The existing `Authority.prepare` and `Authority.activate` are the local simulation APIs. Their checkpoint and applied-window checks can be reused by the future physical path.
