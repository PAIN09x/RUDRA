# Checkpoints Directory

Stores local training checkpoints.
Large checkpoint binary files are excluded by `.gitignore`.
Phase 00 stores only **weights-only** SafeTensors smoke checkpoints (`checkpoints/phase00_smoke/model.safetensors` + `manifest.json`). Full resumable checkpoints (optimizer, scheduler, RNG states, dataset cursor) are deferred to Phase 01.
