# MagiAttention CI Protocol

- Pull requests targeting `main` and pushes to `main` run the full pre-commit suite on Ubuntu.
- Pushes to `main` build the English and Chinese documentation on Ubuntu and update `docs/main/` on `gh-pages`. Other published versions stay available.

See [the documentation build guide](../docs/deploy_docs.md) for local build commands.
