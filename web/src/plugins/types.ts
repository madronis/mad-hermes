/** Types for dashboard plugin manifests. */

export interface PluginManifest {
  name: string;
  label: string;
  description: string;
  icon: string;
  version: string;
  tab: {
    path: string;
    /** Placement hint relative to another sidebar tab, when the host uses one. */
    position?: string;
    /**
     * When set to a built-in route path, this plugin replaces that page
     * instead of adding a tab.
     */
    override?: string;
    /** When true, the plugin registers without a sidebar tab. */
    hidden?: boolean;
  };
  /** Declared for discovery; actual slots use the plugin bundle's registration call. */
  slots?: string[];
  entry: string;
  css?: string | null;
  has_api: boolean;
  /**
   * Optional Subresource Integrity hash (for example `sha384-...`). When set,
   * the browser refuses to execute the plugin bundle if its hash differs.
   */
  integrity?: string;
  source: string;
}
