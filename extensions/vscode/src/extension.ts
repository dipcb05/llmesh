import * as vscode from "vscode";

type ChatResponse = {
  choices: Array<{ message: { content: string } }>;
  router_decision?: {
    provider: string;
    model: string;
    reason: string;
  };
};

type DecisionResponse = {
  decision: {
    provider: string;
    model: string;
    reason: string;
  };
  latency_ms: number;
};

export function activate(context: vscode.ExtensionContext) {
  context.subscriptions.push(
    vscode.commands.registerCommand("llmesh.askSelection", askSelection),
    vscode.commands.registerCommand("llmesh.rewriteSelection", rewriteSelection),
    vscode.commands.registerCommand("llmesh.explainRoute", explainRoute),
    vscode.commands.registerCommand("llmesh.openDecisionLog", openDecisionLog)
  );
}

export function deactivate() {}

async function askSelection() {
  const editor = activeEditor();
  if (!editor) {
    return;
  }

  const selected = selectedText(editor);
  if (!selected) {
    return;
  }
  const task = await vscode.window.showInputBox({
    title: "Ask LLMesh",
    prompt: "What should the coding agent do with the selected code?",
    value: "Explain this code and point out risks.",
  });
  if (!task) {
    return;
  }

  const response = await chat(`${task}\n\nSelected code:\n\n${selected}`);
  await showMarkdown("LLMesh Answer", formatChatResponse(response));
}

async function rewriteSelection() {
  const editor = activeEditor();
  if (!editor) {
    return;
  }

  const selection = editor.selection;
  const selected = selectedText(editor);
  if (!selected) {
    return;
  }
  const task = await vscode.window.showInputBox({
    title: "Rewrite With LLMesh",
    prompt: "Describe the change to make. The selected code will be replaced.",
    value: "Improve this code while preserving behavior.",
  });
  if (!task) {
    return;
  }

  const response = await chat(
    [
      "You are editing code inside VS Code.",
      "Return only the replacement code. Do not wrap it in markdown fences.",
      `Task: ${task}`,
      "Selected code:",
      selected,
    ].join("\n\n")
  );

  const replacement = response.choices[0]?.message.content ?? "";
  const accepted = await vscode.window.showWarningMessage(
    "Replace the selected code with the LLMesh response?",
    { modal: true },
    "Replace"
  );
  if (accepted !== "Replace") {
    await showMarkdown("LLMesh Proposed Rewrite", replacement);
    return;
  }

  await editor.edit((edit) => edit.replace(selection, replacement));
}

async function explainRoute() {
  const editor = activeEditor();
  if (!editor) {
    return;
  }
  const selected = selectedText(editor);
  if (!selected) {
    return;
  }
  const response = await decide(
    `Route this coding request and explain the provider choice. Selected code:\n\n${selected}`
  );
  await showMarkdown(
    "LLMesh Route Decision",
    [
      `Provider: ${response.decision.provider}`,
      `Model: ${response.decision.model}`,
      `Reason: ${response.decision.reason}`,
      `Latency: ${response.latency_ms} ms`,
    ].join("\n\n")
  );
}

async function openDecisionLog() {
  const config = getConfig();
  const url = `${config.serviceUrl}/decision-log?limit=50`;
  const response = await request(url, "GET");
  await showMarkdown("LLMesh Decision Log", "```json\n" + JSON.stringify(response, null, 2) + "\n```");
}

function activeEditor(): vscode.TextEditor | undefined {
  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    vscode.window.showInformationMessage("Open a file and select code first.");
  }
  return editor;
}

function selectedText(editor: vscode.TextEditor): string | undefined {
  const text = editor.document.getText(editor.selection);
  if (!text.trim()) {
    vscode.window.showInformationMessage("Select code before running this command.");
    return undefined;
  }
  return text;
}

async function chat(prompt: string): Promise<ChatResponse> {
  const config = getConfig();
  const payload = {
    model: "auto",
    messages: [{ role: "user", content: prompt }],
    max_tokens: config.maxTokens,
  };
  return request(`${config.serviceUrl}/v1/chat/completions`, "POST", payload) as Promise<ChatResponse>;
}

async function decide(prompt: string): Promise<DecisionResponse> {
  const config = getConfig();
  const payload = {
    model: "auto",
    messages: [{ role: "user", content: prompt }],
    max_tokens: config.maxTokens,
  };
  return request(`${config.serviceUrl}/v1/router/decision`, "POST", payload) as Promise<DecisionResponse>;
}

async function request(url: string, method: string, body?: unknown): Promise<unknown> {
  const config = getConfig();
  const headers: Record<string, string> = {
    "content-type": "application/json",
  };
  if (config.apiKey) {
    headers.authorization = `Bearer ${config.apiKey}`;
  }

  const response = await fetch(url, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`LLMesh request failed (${response.status}): ${detail}`);
  }
  return response.json();
}

function getConfig() {
  const config = vscode.workspace.getConfiguration("llmesh");
  return {
    serviceUrl: config.get<string>("serviceUrl", "http://localhost:8000").replace(/\/$/, ""),
    apiKey: config.get<string>("apiKey", ""),
    maxTokens: config.get<number>("maxTokens", 1200),
  };
}

function formatChatResponse(response: ChatResponse): string {
  const content = response.choices[0]?.message.content ?? "";
  const decision = response.router_decision;
  if (!decision) {
    return content;
  }
  return [
    content,
    "",
    "---",
    "",
    `Routed to: ${decision.provider} / ${decision.model}`,
    "",
    `Reason: ${decision.reason}`,
  ].join("\n");
}

async function showMarkdown(title: string, content: string) {
  const document = await vscode.workspace.openTextDocument({
    language: "markdown",
    content,
  });
  await vscode.window.showTextDocument(document, { preview: false });
}
