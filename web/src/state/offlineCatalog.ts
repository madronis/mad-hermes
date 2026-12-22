import type { MemoryEntry, ToolDescriptor } from "@/api/types";

export const DEFAULT_TOOL_CATALOG: ToolDescriptor[] = [
  {
    name: "terminal",
    toolset: "execution",
    description: "Run shell commands inside the configured terminal or sandbox backend.",
    risk: "high",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "read_file",
    toolset: "filesystem",
    description: "Inspect repository and workspace text files with line bounds.",
    risk: "low",
    requiresApproval: false,
    enabled: true,
  },
  {
    name: "write_file",
    toolset: "filesystem",
    description: "Create or patch files inside allowed workspace boundaries.",
    risk: "medium",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "web_fetch",
    toolset: "web",
    description: "Fetch remote documents through the SSRF-guarded HTTP client.",
    risk: "medium",
    requiresApproval: false,
    enabled: true,
  },
  {
    name: "browser_navigate",
    toolset: "browser",
    description: "Drive headless Chromium via CDP with SSRF and dialog guardrails.",
    risk: "medium",
    requiresApproval: true,
    enabled: true,
  },
  {
    name: "code_exec",
    toolset: "sandbox",
    description: "Execute isolated scripts inside the Hermes sandbox kernel.",
    risk: "high",
    requiresApproval: true,
    enabled: true,
  },
];

export const DEFAULT_MEMORY_PREVIEW: MemoryEntry[] = [
  {
    id: "mem-runtime",
    scope: "project",
    key: "gateway.protocol",
    summary: "Hermes gateway speaks JSON-RPC 2.0 (hermes-gateway-v1) and OpenAI SSE.",
    updatedAt: "Local preview",
  },
  {
    id: "mem-security",
    scope: "user",
    key: "security.approvals",
    summary: "High-risk tool invocations require interactive Approve Once / Session / Deny.",
    updatedAt: "Local preview",
  },
];
