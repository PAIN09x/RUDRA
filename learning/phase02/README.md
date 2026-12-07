# Phase 02 શીખવાની માર્ગદર્શિકા

એક dataset build કેવી રીતે source file ને verified JSONL recordમાં ફેરવે છે તે પગલાં પ્રમાણે વાંચો. શરૂઆત `fixtures/phase02/original` ની એક નાની Python fileથી કરો. પછી `data_factory/filtering.py`, `index.py` અને `artifacts.py` માં તે જ data flow અનુસરો.

| વિષય | કોડ | ધ્યાન આપો |
| --- | --- | --- |
| Source અને license evidence | `sources.py` | Pinned commit, blob hash, byte limit |
| AST અને quality | `filtering.py` | Parse, line statistics, quarantine reason |
| Deduplication અને split | `index.py` | SHA-256, MinHash, connected groups |
| Export અને reader | `artifacts.py` | JSONL shard, fingerprint, cursor |

ક્લાસમાં પરીક્ષણ કરવા `.\scripts\run_phase02_tests.ps1` ચલાવો. [Exercises](EXERCISES.md) માં નાનાં ફેરફારો કરીને શું બદલાય છે તે તપાસો.
