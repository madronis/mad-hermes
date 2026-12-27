//! Per-turn reply surface helpers shared by the gateway and the agent.

#![forbid(unsafe_code)]

use crate::{HermesError, HermesResult};

/// Surface label of the desktop's floating HUD.
pub const HUD_SURFACE: &str = "hud";

/// Surface label of a live spoken delegation.
pub const VOICE_LIVE_SURFACE: &str = "voice-live";

/// Whether a submitted turn came from the HUD.
#[must_use]
pub fn from_hud(surface: Option<&str>, hud_origin: bool) -> bool {
    surface == Some(HUD_SURFACE) || (surface == Some(VOICE_LIVE_SURFACE) && hud_origin)
}

/// Validate that `hud_origin`, when set, belongs only to `voice-live`.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when `hud_origin` is set elsewhere.
pub fn validate_hud_origin(surface: Option<&str>, hud_origin: bool) -> HermesResult<()> {
    if hud_origin && surface != Some(VOICE_LIVE_SURFACE) {
        return Err(HermesError::Validation(
            "hud_origin requires the voice-live surface".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_hud_or_live_voice_spoken_in_hud_is_a_hud_turn() {
        assert!(from_hud(Some(HUD_SURFACE), false));
        assert!(from_hud(Some(VOICE_LIVE_SURFACE), true));
        assert!(!from_hud(Some(VOICE_LIVE_SURFACE), false));
        assert!(!from_hud(Some("desktop"), true));
        assert!(!from_hud(None, true));
        assert!(validate_hud_origin(Some(VOICE_LIVE_SURFACE), true).is_ok());
        for surface in [None, Some(HUD_SURFACE), Some("desktop")] {
            assert!(validate_hud_origin(surface, true).is_err());
        }
    }
}
