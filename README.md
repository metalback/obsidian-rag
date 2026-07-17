# Obsidian RAG

Capa vectorial para tu segundo cerebro con Qdrant + Gemma embeddings.

## Arquitectura

```
~/Obsidian/Brain (.md, sync GitHub)
       ↓
  Ollama local (embeddinggemma:300m)
       ↓
  Qdrant (Docker)
       ↓
  Hermes (consulta + RAG)
```

## Requisitos

- Docker + Docker Compose
- Ollama corriendo localmente (CPU)
- Python 3.10+
- requests (`pip install requests`)

## Setup

```bash
# 1. Levantar Qdrant
cd ~/ObsidianRAG
docker compose up -d

# 2. Asegurate que Ollama tenga el modelo
ollama pull embeddinggemma:300m

# 3. Ingerir tu vault (usa ~/Obsidian/Brain por defecto)
python3 ingest.py
```

## Uso

### Busqueda directa
```bash
python3 query.py "como configurar FastAPI"
```

### Desde Hermes
Cuando quieras buscar algo en tu vault, dime:
- "Busca en mi vault sobre [tema]"
- "Que dice mi vault sobre [topic]"

Hermes usara el script de consulta y te dara la respuesta con contexto.

## Mantenimiento

### Re-ingerir despues de cambios
```bash
python3 ingest.py  # Lee de ~/Obsidian/Brain
```

### Verificar estado
```bash
# Qdrant dashboard
http://localhost:6333/dashboard

# Ollama models
curl http://localhost:11434/api/tags
```

## Archivos

- `docker-compose.yml` — Qdrant (Ollama corre local)
- `ingest.py` — Ingesta del vault a Qdrant
- `query.py` — Busqueda semantica
- `README.md` — Este archivo
