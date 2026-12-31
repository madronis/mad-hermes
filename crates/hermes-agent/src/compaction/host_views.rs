//! Typed host facts read by compaction and usage persistence.

#![forbid(unsafe_code)]

/// The provider a caller requested, kept distinct from the runtime provider
/// selected to serve the route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestedProviderHostView<'a> {
    requested: Option<&'a str>,
}

impl<'a> RequestedProviderHostView<'a> {
    /// Build a typed view, treating a blank provider as absent.
    #[must_use]
    pub fn new(requested: &'a str) -> Self {
        let requested = requested.trim();
        Self {
            requested: (!requested.is_empty()).then_some(requested),
        }
    }

    /// Provider requested by the route's caller.
    #[must_use]
    pub const fn requested_provider(self) -> Option<&'a str> {
        self.requested
    }
}

/// Caller-requested and runtime-effective providers bound to one usage anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderBoundView<'a> {
    requested: RequestedProviderHostView<'a>,
    effective: &'a str,
}

impl<'a> ProviderBoundView<'a> {
    /// Bind the requested provider to the provider that served the reading.
    #[must_use]
    pub fn new(requested: &'a str, effective: &'a str) -> Self {
        Self {
            requested: RequestedProviderHostView::new(requested),
            effective,
        }
    }

    /// Provider requested by the route's caller, when explicitly configured.
    #[must_use]
    pub const fn requested_provider(self) -> Option<&'a str> {
        self.requested.requested_provider()
    }

    /// Provider that actually served this reading.
    #[must_use]
    pub const fn effective_provider(self) -> &'a str {
        self.effective
    }

    /// Provider identity persisted with the reading, preferring the caller's
    /// explicit route when one is available.
    #[must_use]
    pub fn persisted_provider(self) -> &'a str {
        self.requested_provider().unwrap_or(self.effective)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requested_provider_is_typed_and_blank_safe() {
        let view = ProviderBoundView::new(" team-relay ", "custom");
        assert_eq!(view.requested_provider(), Some("team-relay"));
        assert_eq!(view.effective_provider(), "custom");
        assert_eq!(view.persisted_provider(), "team-relay");

        let unrequested = ProviderBoundView::new(" ", "custom");
        assert_eq!(unrequested.requested_provider(), None);
        assert_eq!(unrequested.persisted_provider(), "custom");
    }
}
