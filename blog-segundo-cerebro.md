# Mi Segundo Cerebro Digital: Obsidian + RAG con Qdrant y Gemma

## Introducción

Un segundo cerebro digital es un sistema personal de gestión de conocimiento que te permite capturar, organizar y recuperar información de manera eficiente. En este artículo, muestro cómo construí el mío usando Obsidian como base y una capa vectorial con RAG (Retrieval Augmented Generation) para búsquedas semánticas.

## Arquitectura General

```
~/Obsidian/Brain (.md, sync GitHub)
       ↓
  Ollama local (embeddinggemma:300m)
       ↓
  Qdrant (Docker)
       ↓
  Hermes (consulta + RAG)
```

El sistema consta de tres componentes principales:

1. **Obsidian** - Editor de notas con archivos Markdown locales
2. **Qdrant** - Base de datos vectorial para búsquedas semánticas
3. **Ollama** - Servidor de embeddings locales con Gemma

## Estructura PARA

Utilicé el método PARA (Proyectos, Áreas, Recursos, Archivo) para organizar mi vault:

```
Obsidian/Brain/
├── Proyectos/
│   ├── AgroPro/
│   ├── Ralph-Loop/
│   └── Message-Gateway/
├── Areas/
│   ├── Salud/
│   ├── Finanzas/
│   └── Carrera/
├── Recursos/
│   ├── Programacion/
│   ├── DevOps/
│   └── Cocina/
├── Archive/
├── Templates/
└── index.md
```

### Por qué PARA

- **Proyectos** - Esfuerzos a corto plazo con deadline
- **Áreas** - Responsabilidades a largo plazo
- **Recursos** - Temas de interés y referencia
- **Archivo** - Elementos inactivos

Esta estructura mantiene todo organizado sin complicarse.

## Stack Tecnológico

### Obsidian

- Editor Markdown local y offline
- Graph view para visualizar conexiones
- Backlinks y wikilinks `[[]]`
- Sincronización con GitHub
- Plugins comunitarios potentes

### Qdrant

Base de datos vectorial open-source optimizada para búsqueda de similitud:

```yaml
# docker-compose.yml
version: '3.8'

services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    restart: unless-stopped

volumes:
  qdrant_data:
```

### Ollama + Gemma

Ollama corre localmente en modo CPU con el modelo `embeddinggemma:300m`:

```bash
# Verificar modelos instalados
ollama list

# Descargar modelo de embeddings
ollama pull embeddinggemma:300m
```

El modelo genera vectores de 768 dimensiones, suficiente para capturar semántica de texto técnico.

## Implementación

### 1. Ingesta de Documentos

Script Python que lee los archivos Markdown, los divide en chunks y los ingesta a Qdrant:

```python
def chunk_text(text: str, max_chars: int = 1000, overlap: int = 200) -> list[str]:
    """Divide texto en chunks superpuestos."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks
```

El overlap de 200 caracteres asegura que no se pierda contexto entre chunks.

### 2. Generación de Embeddings

Cada chunk se convierte a un vector usando Gemma:

```python
def get_embedding(text: str) -> list[float]:
    """Obtiene embedding de Ollama."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}
    )
    resp.raise_for_status()
    return resp.json()["embedding"]
```

### 3. Almacenamiento en Qdrant

Los vectores se almacenan con metadata:

```python
point = {
    "id": point_id,
    "vector": embedding,
    "payload": {
        "text": chunk,
        "path": doc["path"],
        "title": doc["title"],
        "chunk_index": j,
        "modified": doc["modified"]
    }
}
```

### 4. Búsqueda Semántica

Para buscar, convierto la query a vector y busco los más similares:

```python
def search(query: str, limit: int = 5) -> list[dict]:
    """Busca chunks similares en Qdrant."""
    embedding = get_embedding(query)
    
    resp = requests.post(
        f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
        json={
            "vector": embedding,
            "limit": limit,
            "with_payload": True
        }
    )
    resp.raise_for_status()
    
    return resp.json()["result"]
```

## Resultados

Con 12 archivos ingeridos (14 chunks), las búsquedas funcionan correctamente:

- Query "AgroPro" → Encuentra el proyecto AgroPro (score: 0.46)
- Query "FastAPI" → Encuentra Message Gateway (score: 0.45)
- Query "Pizza" → Encuentra la receta de pizza (score: 0.50)

El sistema recupera contexto relevante para cada consulta.

## Integración con Hermes Agent

El componente clave de este sistema es **Hermes**, un agente de IA que actúa como capa de inteligencia sobre la infraestructura vectorial.

### Cómo funciona

Hermes no es solo un chatbot - es un agente con acceso directo a:

1. **Qdrant** vía API REST (puerto 6333)
2. **Ollama** para generar embeddings de queries
3. **Tu vault** para mantener contexto

Cuando le haces una pregunta, Hermes:

1. Convierte tu pregunta a un vector usando Gemma
2. Busca los chunks más similares en Qdrant
3. Recupera el contexto relevante de tu vault
4. Genera una respuesta basada en esa información

### Ejemplo de uso

```
Tú: "¿Qué proyectos tengo activos?"

Hermes ejecuta:
  python3 rag.py "proyectos activos"

Resultado del vault:
  [MOC - Proyectos]
  - AgroPro
  - Ralph Loop  
  - Message Gateway

Hermes responde:
  "Tienes 3 proyectos activos: AgroPro (app compliance agrícola),
   Ralph Loop (orquestador Bash con agy), y Message Gateway (CPaaS SMS/WhatsApp)."
```

### Capacidades

- **Búsqueda semántica** - No necesita palabras exactas, entiende el significado
- **Contexto automático** - Recupera información sin que busques manualmente
- **Respuestas aumentadas** - Combina lo que sabe con lo que hay en tu vault
- **Aprendizaje continuo** - Cada vez que ingresas notas nuevas, el sistema las incorpora

### Scripts disponibles

```bash
# Búsqueda directa
python3 query.py "tu búsqueda"

# RAG completo (busca y prepara contexto)
python3 rag.py "tu pregunta"

# Re-ingestar después de cambios
python3 ingest.py
```

### Ejemplo práctico

Si preguntas "¿Cómo preparar pizza?", Hermes:

1. Busca en Qdrant: `python3 rag.py "preparar pizza"`
2. Encuentra tu receta en `Recursos/Cocina/Pizza.md`
3. Recupera los ingredientes y pasos
4. Te da una respuesta completa y contextualizada

Esto convierte tu vault de Obsidian en un cerebro consultivo, no solo un almacén de notas.

## Mantenimiento

### Re-ingestar después de cambios

```bash
python3 ingest.py  # Lee de ~/Obsidian/Brain
```

### Verificar estado

```bash
# Dashboard de Qdrant
http://localhost:6333/dashboard

# Modelos de Ollama
curl http://localhost:11434/api/tags
```

## Conclusiones

Un segundo cerebro digital con RAG ofrece:

- **Búsqueda semántica** - Encuentra información por significado, no solo por palabras clave
- **Contexto automático** - Recupera la información relevante sin buscar manualmente
- **Escalabilidad** - Crece con tu conocimiento
- **Privacidad** - Todo corre localmente, sin dependencias externas

La combinación de Obsidian + Qdrant + Gemma es una solución potente, privada y escalable para gestión de conocimiento personal.

## Recursos

- [Obsidian](https://obsidian.md/)
- [Qdrant](https://qdrant.tech/)
- [Ollama](https://ollama.ai/)
- [Gemma](https://ai.google.dev/gemma)
- [Método PARA](https://fortelabs.com/blog/para/)
