# Phase 02 પ્રેક્ટિસ

1. **Reading source** — `Path.open("rb")` થી એક fixture file વાંચો. `read(64)` કેટલા bytes આપે છે તે નોંધો.
2. **AST** — `ast.parse` થી એક function અને એક class શોધો. Colon કાઢીને ફરી parse કરો અને exception class નોંધો.
3. **SHA-256** — મૂળ bytes અને `CRLF` વાળી નકલ hash કરો. પછી normalized text hash સરખાવો અને બંને પગલાંનો તફાવત નોંધો.
4. **JSONL streaming** — એક shard માં દરેક line ને `json.loads` વડે વાંચો. Loop પછી record count સરખાવો. એક cursor સાચવો અને તેના પરથી આગળ વાંચો.
5. **Duplicate detection** — એક function માં variable rename કરો. Exact hash બદલે છે કે નહીં અને lexical shingle overlap કેટલો છે તે ગણો.
6. **Split isolation** — બે fixture sourcesમાં એક જ file રાખો. `attribution.jsonl` માં બંને occurrence શોધો અને split તથા group સરખાવો.
7. **Manifest verification** — એક અલગ test copy માં shard નો એક byte બદલો અને `dataset verify` ચલાવો. મૂળ published dataset ને experiments માટે read-only રાખો.
