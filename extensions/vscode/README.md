# LLMesh VS Code Extension

This extension turns a running LLMesh router service into an agentic coding tool inside VS Code.

Commands:

- `LLMesh: Ask About Selection`
- `LLMesh: Rewrite Selection`
- `LLMesh: Explain Route For Selection`
- `LLMesh: Open Decision Log`

Configuration:

- `llmesh.serviceUrl`: default `http://localhost:8000`
- `llmesh.apiKey`: optional bearer token if `LLMESH_API_KEY` is set on the service
- `llmesh.maxTokens`: max output tokens for coding commands

Development:

```bash
cd extensions/vscode
npm install
npm run compile
```

Press `F5` from VS Code to launch an Extension Development Host.
