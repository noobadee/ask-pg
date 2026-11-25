# AskPG

- A chatbot that answers questions about PostgreSQL using the official documentation as its knowledge base.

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

### 2. Create a virtual environment

```bash
uv venv --python 3.12
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

For development:

```bash
uv pip install -r requirements-dev.txt
```

For production only (runtime dependencies):

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Fill in the required values in `.env`.
