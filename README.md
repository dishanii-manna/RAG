# PDF RAG (Docker)

Upload a PDF and ask questions about it. The LLM and embeddings run **locally** inside Docker via [Ollama](https://ollama.com).

## Prerequisites

- Docker and Docker Compose

## Run the app

```bash
./start.sh
```

Then open **http://localhost:8000**. The script stops any existing stack, starts the containers, waits for Ollama, and pulls the embedding and LLM models (e.g. tinyllama) so the app is ready to use.

## Running flow

1. **Start** — `./start.sh` brings up the app and Ollama and pulls models.
2. **Upload** — In the UI, choose a PDF and click Upload. The app extracts text, chunks it, and stores it in the vector DB under a document ID.
3. **Ask** — The “Ask a question” section appears. Type a question and click Ask. The app retrieves relevant chunks and the LLM answers using only that context.

Same document = same upload; all questions use that PDF until you upload another.

## API

- **POST /upload** — `file`: PDF file. Returns `doc_id` and chunk count.
- **POST /ask** — `question`, `doc_id`. Returns `answer`.

## Configuration

- **OLLAMA_LLM_MODEL**: LLM for answers (default `tinyllama`). Set in `docker-compose.yml` or env. For better quality on machines with more RAM, use `llama3.2` (Docker memory 4GB+).
- **OLLAMA_EMBED_MODEL**: Embedding model (default `nomic-embed-text`).

### Optional: more powerful model

| Model        | Rough size | Note              |
|-------------|------------|-------------------|
| `tinyllama` | ~637MB     | Default, low RAM  |
| `llama3.2`  | ~1.9GB     | Needs 4GB+ Docker |
| `mistral`   | ~4GB       | Stronger          |

Set `OLLAMA_LLM_MODEL` in `docker-compose.yml`, then run `docker exec rag-ollama ollama pull <model>` and `./start.sh`.

## Notes

- First answer can be slow while the model loads.
- Uploaded documents are in-memory; restarting the app clears them.
- GPU: see [Ollama Docker guide](https://docs.ollama.com/docker) for GPU options.
