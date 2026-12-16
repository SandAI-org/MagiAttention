# Build and publish documentation

From the repository root on Linux with Python 3.12, install the documentation dependencies and build both languages:

```bash
bash docs/install_deps.sh
bash docs/build.sh
```

Open `docs/build/html/index.html` for English or `docs/build/html/zh_CN/index.html` for Simplified Chinese.
The build imports the source checkout to render API reference pages.

The [documentation workflow](../.github/workflows/docs.yaml) publishes the result after pushes to `main`.
It updates `docs/main/` on `gh-pages`. Existing versioned documentation and the version switcher remain on that branch.
