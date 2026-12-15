# Frozen External Judge Handoff (`research-judge` External Mode)

- **`verification_scope`**: `local_comparison` (no `--live` keys generated on this developer host).
- **`plan_external_unseen.json`**: Frozen `research-judge` `external` mode protocol (`plan` object) + `development_sources` (the 12 source image IDs already seen in `benchmarks/round7b_6bucket_results.json`).
- **`development_sources.json`**: Standalone 12-element JSON array for `research-judge seal --seen`.

## Separate-Host Execution Protocol (per `JUDGE.md`)

1. **Observer Host** (isolated non-developer account):
   ```bash
   research-judge init --role observer --vault /var/lib/observer-vault --live > observer-key.json
   ```
2. **Judge Host** (isolated custodian account, holding hidden unseen source images & baseline measurements):
   - Substitute `plan_external_unseen.json["plan"]["observer_key"]` with the real `observer-key.json` and save the inner `plan` object as `plan.json`.
   - Seal the unseen holdout (guaranteed disjoint from all 12 IDs in `development_sources.json`):
     ```bash
     research-judge init --vault /var/lib/judge-vault --live > judge-key.json
     research-judge seal --vault /var/lib/judge-vault --plan plan.json \
       --rows hidden_unseen_rows.json --seen development_sources.json > challenge.json
     ```
3. **Register -> Observe -> Score -> Verify**:
   - Judge registers frozen candidate artifact -> `ticket.json`.
   - Observer measures candidate on unseen rows and signs `private/observation.json` via `research-judge observe`.
   - Judge runs `research-judge score` -> `receipt.json`.
   - Publisher verifies with pinned `judge-key.json` + `challenge.json` via `research-judge verify`.
