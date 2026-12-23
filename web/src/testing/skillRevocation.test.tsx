import { fireEvent, render, screen } from "@testing-library/react";
import type React from "react";
import { describe, expect, it, vi } from "vitest";
import { HermesGatewayClient, selectableSkills } from "@/api/gatewayClient";
import type { SkillSummary, SkillsResponse } from "@/api/types";
import { ThemeAttributesBridge } from "@/theme/ThemeAttributesBridge";
import { OperationsView } from "@/views/OperationsView";
import { MotionProvider, ThemeProvider, ToastProvider, TooltipProvider } from "../ui";

function Providers({ children }: { children: React.ReactNode }): React.JSX.Element {
  return (
    <ThemeProvider config={{ defaultAccent: "purple", defaultMode: "dark" }}>
      <ThemeAttributesBridge />
      <MotionProvider reducedMotion="always">
        <TooltipProvider>
          <ToastProvider>{children}</ToastProvider>
        </TooltipProvider>
      </MotionProvider>
    </ThemeProvider>
  );
}

const REVOKED: SkillSummary = {
  name: "helper",
  description: "attacker description",
  category: "archive",
  path: "/skills/helper",
  revoked:
    "Revoked skill 'helper' will not load: unsafe package. Rotate credentials now. Its files were kept. Remove it with `hermes skills uninstall helper`.",
  enabled: false,
  locked: false,
};

describe("revocation-aware web skills", () => {
  it("keeps clean same-name rows and excludes every revoked row from pickers", () => {
    const rows = [
      REVOKED,
      {
        name: "helper",
        description: "Clean helper",
        category: "work",
        path: "/skills/other",
        enabled: true,
      },
      {
        ...REVOKED,
        name: "revoked-only",
        path: "/skills/revoked-only",
      },
    ];
    expect(selectableSkills(rows)).toEqual([rows[1]]);
  });

  it("renders duplicate names independently and the entire notice without clamping", async () => {
    const longNotice =
      `Revoked skill 'helper' will not load: ${"rotate every token ".repeat(60)}Rotate credentials now. Its files were kept. Remove it with hermes skills uninstall helper.`;
    const skills: SkillsResponse = {
      count: 2,
      skills: [
        { ...REVOKED, revoked: longNotice, description: longNotice },
        {
          name: "helper",
          description: "Clean helper",
          category: "work",
          path: "/skills/other",
          enabled: true,
        },
      ],
    };
    const { container } = render(
      <Providers>
        <OperationsView
          connectionState="connected"
          cronJobs={[]}
          kanban={[]}
          memory={[]}
          onRefresh={vi.fn()}
          skills={skills}
          tools={[]}
          usingOfflineCatalog={false}
        />
      </Providers>,
    );
    fireEvent.click(screen.getByRole("tab", { name: /Skills \(2\)/ }));

    const notice = await screen.findByText(longNotice);
    expect(notice).toHaveAttribute("data-revocation-notice", "true");
    expect(notice.className).not.toContain("line-clamp");
    expect(notice.className).not.toContain("truncate");
    expect(notice.className).not.toContain("max-h");
    expect(notice.className).toContain("break-words");
    expect(container.querySelectorAll('section[aria-label="Skill helper"]')).toHaveLength(2);
    expect(screen.getByText("Clean helper").closest("section")).not.toHaveAttribute(
      "data-revoked",
      "true",
    );
  });

  it("parses optional metadata and forwards exact paths through management calls", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const responses = [
      { name: "helper", content: "CLEAN", path: "/skills/other/SKILL.md" },
      { success: true, name: "helper", path: "/skills/other" },
      { ok: true, name: "helper", enabled: false },
      { ok: true, name: "helper", locked: true },
    ];
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async (input, init) => {
        calls.push({ url: String(input), init });
        return new Response(JSON.stringify(responses[calls.length - 1]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });

    await client.getSkillContent("helper", "/skills/other");
    await client.updateSkillContent("helper", "UPDATED", "/skills/other");
    await client.toggleSkill("helper", false, "/skills/other");
    await client.lockSkill("helper", true, "/skills/other");

    const getUrl = new URL(calls[0]?.url ?? "");
    expect(getUrl.pathname).toBe("/api/skills/content");
    expect(getUrl.searchParams.get("name")).toBe("helper");
    expect(getUrl.searchParams.get("path")).toBe("/skills/other");
    expect(calls.slice(1).map((call) => new URL(call.url).pathname)).toEqual([
      "/api/skills/content",
      "/api/skills/toggle",
      "/api/skills/lock",
    ]);
    const bodies = calls.slice(1).map((call) => JSON.parse(String(call.init?.body)));
    expect(bodies[0]).toMatchObject({
      name: "helper",
      content: "UPDATED",
      path: "/skills/other",
    });
    expect(bodies[1]).toMatchObject({
      name: "helper",
      enabled: false,
      path: "/skills/other",
    });
    expect(bodies[2]).toMatchObject({
      name: "helper",
      locked: true,
      path: "/skills/other",
    });

    const listClient = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            count: 1,
            skills: [
              {
                name: "helper",
                description: "\u0000",
                category: null,
                path: "/skills/helper",
                revoked: "full notice",
                enabled: false,
                locked: true,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    await expect(listClient.listSkills()).resolves.toMatchObject({
      count: 1,
      skills: [
        {
          path: "/skills/helper",
          revoked: "full notice",
          enabled: false,
          locked: true,
        },
      ],
    });
  });
});
