# Dataset license policy

The pilot allows manually reviewed MIT, BSD-2-Clause, BSD-3-Clause, Apache-2.0 and ISC files. Each allowlist entry identifies the repository revision, regular file path and expected Git blob ID. Record the notice hash, applicable file-level exceptions, and obligations before enabling a source. Preserve notices and attribution for all retained code and duplicate occurrences. Quarantine missing, conflicting or unknown evidence. Apache-2.0 sources require review of applicable NOTICE and other attribution material before inclusion.

The eight external records come from the runtime package of ItsDangerous 2.2.0, commit `096c8d42545d3b68ea21a4f890fb2b2d8979c0bd`. The pinned tree identified eight regular `.py` files under `src/itsdangerous/`. Tests, packaging, docs, lock files and `py.typed` were outside the approved scope. The exported BSD-3-Clause notice preserves the original copyright, conditions and disclaimer. The original TEAM HIND fixtures use an internal provenance ID and notice. [ItsDangerous 2.2.0 release](https://github.com/pallets/itsdangerous/releases/tag/2.2.0) · [Pinned notice](https://github.com/pallets/itsdangerous/blob/096c8d42545d3b68ea21a4f890fb2b2d8979c0bd/LICENSE.txt)

| Reviewed source | Pilot decision |
| --- | --- |
| GitHub | Use public pinned blobs after checking notices and file ownership. The ability to view or fork a repository is separate from its license terms. |
| BigCode and The Stack v2 | Consulted the project and dataset card. File access requires accepting its conditions and underlying files have their own license metadata. The pilot uses no Stack v2 content. |
| Software Heritage | Consulted archive API terms and licensing FAQ. Use the immutable identity and metadata as evidence, then review original file rights. The pilot uses no archive content. |

Official references for the source review are [GitHub repository licensing](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository), [GitHub contents API](https://docs.github.com/en/rest/repos/contents), [BigCode](https://huggingface.co/bigcode), [The Stack v2 dataset card](https://huggingface.co/datasets/bigcode/the-stack-v2), [Software Heritage API terms](https://www.softwareheritage.org/legal/api-terms-of-use/), and [Software Heritage licensing FAQ](https://www.softwareheritage.org/software-heritage-faq/).
