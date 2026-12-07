# Dataset quality policy

Read only allowlisted paths and regular files under the configured byte and time budgets. Enforce UTF-8, reject binary payloads and invalid syntax, and compile the parsed AST without executing it. Keep comments, docstrings, and indentation. Normalize BOM and line endings according to Python's UTF-8 source handling. Oversized, empty, generated, very long-line and excessively repetitive files have independent reason codes.

The quality indicators count lines, characters, functions, classes, docstrings and lexical tokens from the Python interpreter's `tokenize` module. The supported parser version is recorded in each manifest. The configuration caps lexical tokens to bound per-file processing. Advanced Python syntax is allowed when it passes the configured parser and screening.

The screen quarantines known secret patterns, suspicious personal data, literal credential assignments, license discrepancies and selected risky AST patterns. Quarantine retains only a hashed candidate reference, source ID, reason and disposition. No rejected content appears in reports, CLI progress, or the published dataset. Static rules have false positives and can miss secrets, PII or unsafe behavior. The factory performs no imports, setup-script execution, or execution of reviewed source.
