# LLMesh

LLMesh is a multi-provider LLM router you can use in several ways:

- as an HTTP service with an OpenAI-compatible chat endpoint
- as a desktop/background executable service
- as a Python library object
- as a VS Code agentic coding extension backend
- as a standalone FastMCP provider-tool server

The routing logic is still plain English in `routing.yaml`. Operators edit YAML rules; the Router Agent reads those rules and returns a structured decision:

```json
{"provider":"anthropic","model":"claude-3-5-haiku-latest","reason":"The request is coding-agent work."}
```

## Architecture

```text
Caller
  |-- HTTP API
  |-- Python SDK
  |-- CLI / exe service
  |-- VS Code extension
          |
          v
      LLMesh Runtime
          |
          v
      Router Agent
      receives user request + routing.yaml as system prompt
      returns {provider, model, reason}
          |
          v
      FastMCP provider tool
      openai_complete | anthropic_complete | groq_complete | ollama_complete
          |
          v
      Provider response + PostgreSQL decision log
```

## Quickstart Service

Create `.env`:

```bash
cp .env.example .env
```

Set at least a Router Agent provider:

```bash
ROUTER_PROVIDER=openai
ROUTER_MODEL=gpt-4o-mini
OPENAI_API_KEY=...
```

Run API + PostgreSQL:

```bash
docker compose up --build
```

Optional local Ollama provider:

```bash
docker compose --profile local-llm up --build
```

Send a request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "user", "content": "Review this Python function: def add(a,b): return a-b"}
    ],
    "max_tokens": 300
  }'
```

Decision-only API:

```bash
curl http://localhost:8000/v1/router/decision \
  -H "content-type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Rewrite this TypeScript function"}]}'
```

If `LLMESH_API_KEY` is set, pass:

```bash
Authorization: Bearer your-token
```

## CLI And Executable Service

Install locally:

```bash
pip install -e ".[dev]"
```

Run as a service:

```bash
llmesh serve --host 127.0.0.1 --port 8000
```

Ask from the terminal:

```bash
llmesh chat "Explain dependency injection in FastAPI" --max-tokens 400
llmesh decide "Review this patch for regressions"
```

Safe local mode restricts downstream provider use:

```bash
llmesh chat "Analyze this private code" --safe --allowed-provider ollama
```

For fully local routing, also set `ROUTER_PROVIDER=ollama` and `ROUTER_MODEL` to a local model available in Ollama.

Build a Windows-friendly executable:

```bash
pyinstaller packaging/llmesh-service.spec
```

Install the exe as a Windows service:

```powershell
.\scripts\install-windows-service.ps1 -ExePath .\dist\llmesh-service.exe -Port 8000
```

## Python Library

Use LLMesh embedded in another Python app:

```python
import asyncio
from app import LLMesh

async def main():
    async with LLMesh() as mesh:
        response = await mesh.chat("Summarize this design doc", max_tokens=500)
        print(response.router_decision)
        print(response.choices[0].message.content)

asyncio.run(main())
```

Use safe mode to restrict downstream calls to local or approved providers:

```python
async with LLMesh(safe=True, allowed_providers=("ollama",)) as mesh:
    response = await mesh.chat("Review this private source file")
```

Use a running service from another app:

```python
import asyncio
from app import LLMeshClient

async def main():
    client = LLMeshClient("http://localhost:8000", api_key="optional-token")
    result = await client.chat("Write tests for this function")
    print(result["router_decision"])

asyncio.run(main())
```

## VS Code Extension

The extension lives in `extensions/vscode` and uses a running LLMesh service.

Commands:

- `LLMesh: Ask About Selection`
- `LLMesh: Rewrite Selection`
- `LLMesh: Explain Route For Selection`
- `LLMesh: Open Decision Log`

Develop it:

```bash
cd extensions/vscode
npm install
npm run compile
```

Then press `F5` in VS Code to launch an Extension Development Host. Configure:

- `llmesh.serviceUrl`: default `http://localhost:8000`
- `llmesh.apiKey`: optional bearer token
- `llmesh.maxTokens`: command output budget

## Observability

Per-provider usage:

```bash
curl http://localhost:8000/stats
```

Decision log:

```bash
curl "http://localhost:8000/decision-log?limit=25"
curl "http://localhost:8000/decision-log?provider=anthropic"
```

Logs include request metadata, router/provider/model decisions, reasons, token counts, estimated cost, latency, status, and errors.

## Routing Rules

Edit `routing.yaml`; no Python changes are required.

```yaml
rules:
  - name: Agentic coding and code review
    instruction: Use Anthropic for coding-agent work, code review, diff analysis, architecture critique, refactoring advice, or subtle reasoning about bugs.
```

Good rules sound like operator guidance:

```yaml
- instruction: Prefer Groq for short creative tasks under 500 output tokens.
- instruction: Use Ollama when the user asks for local-only processing.
- instruction: Use OpenAI for structured JSON extraction and tool-friendly workflows.
```

The `models` section lists allowed models per provider. The `pricing` section powers estimated cost logs and cost-aware routing instructions.

## Adding A Provider MCP Tool

1. Add provider settings to `app/config.py`.
2. Implement an async HTTP wrapper in `app/providers/http_clients.py` returning `ProviderResult`.
3. Add a FastMCP tool in `app/providers/mcp_tools.py`.
4. Add the provider to `ProviderName` in `app/schemas.py`.
5. Add the tool implementation to `invoke_provider_tool`.
6. Add `models` and optional `pricing` entries to `routing.yaml`.
7. Update the Router Agent schema prompt in `app/router_agent.py`.

Run the standalone provider tool server:

```bash
python -m app.providers.mcp_tools
```

## Development Checks

```bash
python -m compileall app
ruff check .
```
