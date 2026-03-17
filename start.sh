#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "Stopping PDF RAG stack..."
docker compose down

echo "Starting PDF RAG stack..."
docker compose up -d

echo "Waiting for Ollama to be ready..."
until curl -s http://localhost:11434/api/tags >/dev/null 2>&1; do
  sleep 2
done

echo "Ensuring Ollama models are available..."
docker exec rag-ollama ollama pull nomic-embed-text 2>/dev/null || true
LLM_MODEL="${OLLAMA_LLM_MODEL:-tinyllama}"
docker exec rag-ollama ollama pull "$LLM_MODEL" 2>/dev/null || true

echo ""
echo "Application is running."
echo "  UI:  http://localhost:8000"
echo "  API: http://localhost:8000/docs"
echo ""
