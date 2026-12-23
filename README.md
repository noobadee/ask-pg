# AskPG

- A chatbot that answers questions about PostgreSQL using the official documentation as its knowledge base.
- [View Live Demo](https://ask-pg.pages.dev/)

## Quick Start

Get the project running locally in a few minutes.

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Git

### 1. Clone the repositoty

```bash
git clone https://github.com/noobadee/ask-pg.git
cd ask-pg
```

### 2. Initialize a virtual environment

```bash
uv init
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Fill in the required values in `.env`.

## Usage

### ruff

Format code.

```bash
uv run ruff format <file-path-or-directory>
```

### ty

Check for type errors.

```bash
uv run ty check <file-path-or-directory>
```

### isort

Sort Python import statements.

```bash
uv run isort <file-path-or-directory>
```

### pytest

Test modules.

```bash
uv run pytest
```
