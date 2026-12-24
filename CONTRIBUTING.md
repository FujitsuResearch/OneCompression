# Contributing

Thank you for your interest in contributing to Fujitsu One Compression (OneComp)!
Bug reports, fixes, features, documentation, examples, and test results are welcome.

Use [GitHub Issues](https://github.com/FujitsuResearch/OneCompression/issues) to report
bugs or discuss substantial changes. For a bug report, include the OneComp and
PyTorch versions, relevant hardware, and steps to reproduce the issue. Report
vulnerabilities privately using the [Security Policy](https://github.com/FujitsuResearch/OneCompression/blob/main/SECURITY.md).
Participation is covered by the [Code of Conduct](https://github.com/FujitsuResearch/OneCompression/blob/main/CODE_OF_CONDUCT.md).

## Development Setup

1. Fork and clone the repository.

    ```bash
    git clone https://github.com/<your-username>/OneCompression.git
    cd OneCompression
    ```

2. Install development dependencies. Use the PyTorch extra for your environment.
   The example below uses CUDA 12.8. See the
   [installation guide](https://fujitsuresearch.github.io/OneCompression/getting-started/installation/)
   for other CUDA versions, CPU, and macOS.

    ```bash
    uv sync --extra cu128 --extra dev
    ```

## Code Style

The codebase uses [Black](https://black.readthedocs.io/) for code formatting with
a line length of 99 characters.

```bash
# Check formatting
uv run black --check onecomp/

# Auto-format
uv run black onecomp/
```

## Running Tests

```bash
uv run pytest tests/ -v
```

## Linting

```bash
uv run pylint onecomp/
```

## Building Documentation

```bash
uv sync --extra docs
uv run mkdocs serve
```

## Submitting Changes

1. Create a feature branch from `main`.
2. Make your changes with clear commit messages. Update relevant tests and
   documentation when behavior changes.
3. Run the relevant tests and formatting checks.
4. Open a pull request describing the changes and the checks you ran. Link the
   related issue when one exists.
