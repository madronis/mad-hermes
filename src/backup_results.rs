//! Re-export of the shared relocated saved-result helpers.
//!
//! The implementation lives in `hermes_storage::saved_results` so the CLI and
//! `read_file` use the same content-digest naming, ancestor validation, and
//! relocation contract.

pub(crate) use hermes_storage::saved_results::SAVED_TOOL_RESULTS;
