# Dataset split and leakage policy

1. Hash the original bytes and normalized UTF-8 code. Put normalized exact copies into one duplicate group.
2. Compare token shingles using versioned MinHash bands and an explicit Jaccard threshold. The pilot uses five lexical tokens per shingle, 32 MinHash rows in eight bands, and an 85% threshold. Normalize variable names, literals and indentation tokens for this comparison while preserving the exported source.
3. Join connected exact and near matches. Choose the lowest record ID as the representative. Store every alias and license claim in the separate attribution index.
4. Join each duplicate component with all contributing source families and repositories. Place the entire connected group in train, validation or test. A stable seed breaks size ties before assigning groups toward 80/10/10 target proportions.
5. Verify split membership across representatives, aliases, hashes, groups, repositories and families. With fewer than three independent groups the pilot assigns them to train. Report achieved ratios and group counts.

Bounded MinHash candidate lookup is approximate and may miss edge cases. Common templates, renamed variables and literals may group semantically distinct files. Candidate overflow goes to quarantine. Private reference solutions are separate from source roots and can be screened for exact and approximate overlap before the index accepts a record. Private tasks, hidden tests and reference solutions stay in ignored storage. The current split demonstrates isolation on a small pilot. Future tokenizer fitting should use the train split with validation and test held out.
