/** Built-in page overrides and add-on tabs from plugin manifests. */

import type { PluginManifest } from "./types";

export interface PluginRoutePartition {
  /** Built-in path -> owning manifest. The first manifest claiming a path owns it. */
  byOverride: Map<string, PluginManifest>;
  /** Manifests that add their own route instead of replacing a built-in page. */
  addons: PluginManifest[];
}

function developmentBuild(): boolean {
  const env = (import.meta as unknown as { readonly env?: { readonly DEV?: boolean } }).env;
  return env?.DEV ?? false;
}

/**
 * Split manifests by role, keeping the first declaration of each `tab.override`.
 *
 * Only one plugin can own a built-in path: later claimants are ignored so route
 * resolution never silently flips between pages. In development the ignored
 * claim is warned about so authors notice the collision.
 */
export function partitionPluginRoutes(
  manifests: readonly PluginManifest[],
  dev: boolean = developmentBuild(),
): PluginRoutePartition {
  const byOverride = new Map<string, PluginManifest>();
  const addons: PluginManifest[] = [];

  for (const manifest of manifests) {
    const override = manifest.tab.override;
    if (!override) {
      addons.push(manifest);
      continue;
    }

    const owner = byOverride.get(override);
    if (owner) {
      if (dev) {
        console.warn(
          `[plugins] Ignoring override "${override}" from plugin "${manifest.name}": already claimed by plugin "${owner.name}". The first plugin wins.`,
        );
      }
      continue;
    }

    byOverride.set(override, manifest);
  }

  return { byOverride, addons };
}
