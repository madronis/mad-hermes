//! Kitty keyboard-protocol ownership ledger for terminal setup and teardown.
//!
//! Kitty terminals maintain an independent keyboard-mode stack on the main and
//! alternate screens. Popping an entry Hermes did not push can therefore erase
//! the shell's prior mode. This ledger emits pops only for entries still owned
//! by Hermes on the current screen, and pops alternate-screen entries before
//! the caller leaves that screen.

#![forbid(unsafe_code)]

/// Push Hermes' disambiguate-escape-codes keyboard enhancement.
pub const KITTY_KEYBOARD_PUSH: &str = "\x1b[>1u";
/// Pop one keyboard enhancement previously pushed by Hermes.
pub const KITTY_KEYBOARD_POP: &str = "\x1b[<u";
/// Enter the alternate terminal screen.
pub const ALTERNATE_SCREEN_ENTER: &str = "\x1b[?1049h";
/// Leave the alternate terminal screen.
pub const ALTERNATE_SCREEN_LEAVE: &str = "\x1b[?1049l";

/// Tracks only the keyboard-mode entries pushed by this Hermes session.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct KittyKeyboardLedger {
    main_depth: u32,
    alternate_depth: u32,
    on_alternate: bool,
}

impl KittyKeyboardLedger {
    /// Start with no owned pushes on either screen.
    ///
    /// Prior terminal modes are deliberately not represented as owned entries,
    /// so startup and exit backstops cannot pop them.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            main_depth: 0,
            alternate_depth: 0,
            on_alternate: false,
        }
    }

    fn current_depth(&self) -> u32 {
        if self.on_alternate {
            self.alternate_depth
        } else {
            self.main_depth
        }
    }

    fn current_depth_mut(&mut self) -> &mut u32 {
        if self.on_alternate {
            &mut self.alternate_depth
        } else {
            &mut self.main_depth
        }
    }

    /// Push Hermes' flags on the current screen and record ownership.
    ///
    /// If the ownership counter cannot grow, no untracked push is emitted.
    #[must_use]
    pub fn push(&mut self) -> String {
        let depth = self.current_depth_mut();
        let Some(next) = depth.checked_add(1) else {
            return String::new();
        };
        *depth = next;
        KITTY_KEYBOARD_PUSH.to_owned()
    }

    /// Pop one entry Hermes owns on the current screen.
    ///
    /// An empty string is returned when Hermes owns no entry here. No blind
    /// keyboard-mode reset is ever used as a substitute.
    #[must_use]
    pub fn pop(&mut self) -> String {
        let depth = self.current_depth_mut();
        if *depth == 0 {
            return String::new();
        }
        *depth -= 1;
        KITTY_KEYBOARD_POP.to_owned()
    }

    /// Pop every entry Hermes still owns on the current screen.
    #[must_use]
    pub fn pop_all(&mut self) -> String {
        let mut output = String::new();
        while self.current_depth() > 0 {
            output.push_str(&self.pop());
        }
        output
    }

    /// Track entry into the alternate screen before writing its enable code.
    ///
    /// Entry from the main screen starts with no Hermes-owned alternate stack
    /// entries. Main-screen ownership remains recorded independently.
    pub fn enter_alternate(&mut self) {
        if !self.on_alternate {
            self.alternate_depth = 0;
        }
        self.on_alternate = true;
    }

    /// Pop alternate-screen entries and then track the main screen.
    ///
    /// Write the returned sequence immediately before
    /// [`ALTERNATE_SCREEN_LEAVE`]. Calling this while already on the main
    /// screen is a no-op and never touches main-screen ownership.
    #[must_use]
    pub fn leave_alternate(&mut self) -> String {
        if !self.on_alternate {
            return String::new();
        }
        let output = self.pop_all();
        self.on_alternate = false;
        output
    }

    /// Reassert Hermes' flags without growing beyond one owned entry.
    ///
    /// When `skip_kitty_protocol` is true, this only releases an owned entry
    /// and does not push a replacement.
    #[must_use]
    pub fn reassert(&mut self, skip_kitty_protocol: bool) -> String {
        let mut output = self.pop();
        if !skip_kitty_protocol {
            output.push_str(&self.push());
        }
        output
    }

    /// Release keyboard state before an external editor handoff.
    ///
    /// `alternate_screen_active` describes the fullscreen TUI configuration.
    /// An inline session enters the alternate screen for its editor, while a
    /// fullscreen session is already there.
    #[must_use]
    pub fn handoff(&mut self, alternate_screen_active: bool) -> String {
        let output = self.pop();
        if !alternate_screen_active {
            self.enter_alternate();
        }
        output
    }

    /// Track return from an external editor handoff.
    ///
    /// A fullscreen session re-enters the alternate screen. An inline session
    /// releases any remaining alternate entries and returns the sequence that
    /// must precede its alternate-screen disable code.
    #[must_use]
    pub fn resume(&mut self, alternate_screen_active: bool) -> String {
        if alternate_screen_active {
            self.enter_alternate();
            String::new()
        } else {
            let mut output = self.leave_alternate();
            output.push_str(ALTERNATE_SCREEN_LEAVE);
            output
        }
    }

    /// Produce the ordered teardown sequence for all remaining owned entries.
    ///
    /// Alternate entries are popped before `CSI ?1049l`, then entries Hermes
    /// pushed inline are popped from the main screen. Startup backstops can
    /// similarly use [`KittyKeyboardLedger::pop_all`] without affecting a mode
    /// the terminal held before launch.
    #[must_use]
    pub fn terminal_exit_sequence(&mut self) -> String {
        let mut output = self.leave_alternate();
        output.push_str(ALTERNATE_SCREEN_LEAVE);
        output.push_str(&self.pop_all());
        output
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct TerminalModel {
        main: usize,
        alternate: usize,
        on_alternate: bool,
        lost_preexisting: usize,
    }

    impl TerminalModel {
        fn with_preexisting_main_mode() -> Self {
            Self {
                main: 1,
                alternate: 0,
                on_alternate: false,
                lost_preexisting: 0,
            }
        }

        fn feed(&mut self, mut bytes: &str) {
            while !bytes.is_empty() {
                if let Some(rest) = bytes.strip_prefix(KITTY_KEYBOARD_PUSH) {
                    *self.depth_mut() += 1;
                    bytes = rest;
                } else if let Some(rest) = bytes.strip_prefix(KITTY_KEYBOARD_POP) {
                    if !self.on_alternate && self.main == 1 {
                        self.lost_preexisting += 1;
                    }
                    let remaining = self.depth().saturating_sub(1);
                    *self.depth_mut() = remaining;
                    bytes = rest;
                } else if let Some(rest) = bytes.strip_prefix(ALTERNATE_SCREEN_ENTER) {
                    self.on_alternate = true;
                    self.alternate = 0;
                    bytes = rest;
                } else if let Some(rest) = bytes.strip_prefix(ALTERNATE_SCREEN_LEAVE) {
                    self.on_alternate = false;
                    bytes = rest;
                } else {
                    panic!("unexpected terminal bytes: {bytes:?}");
                }
            }
        }

        fn depth(&self) -> usize {
            if self.on_alternate {
                self.alternate
            } else {
                self.main
            }
        }

        fn depth_mut(&mut self) -> &mut usize {
            if self.on_alternate {
                &mut self.alternate
            } else {
                &mut self.main
            }
        }
    }

    #[test]
    fn startup_and_exit_backstops_never_pop_a_preexisting_mode() {
        let mut ledger = KittyKeyboardLedger::new();
        let mut terminal = TerminalModel::with_preexisting_main_mode();
        terminal.feed(&ledger.pop_all());
        terminal.feed(&ledger.terminal_exit_sequence());
        terminal.feed(&ledger.pop_all());
        terminal.feed(&ledger.leave_alternate());

        assert_eq!(terminal.lost_preexisting, 0);
        assert_eq!(terminal.main, 1);
        assert_eq!(terminal.alternate, 0);
    }

    #[test]
    fn alternate_and_editor_round_trips_preserve_the_main_screen_mode() {
        let mut ledger = KittyKeyboardLedger::new();
        let mut terminal = TerminalModel::with_preexisting_main_mode();
        terminal.feed(&ledger.pop_all());
        ledger.enter_alternate();
        terminal.feed(ALTERNATE_SCREEN_ENTER);
        terminal.feed(&ledger.push());
        terminal.feed(&ledger.reassert(false));
        terminal.feed(&ledger.reassert(false));

        terminal.feed(&ledger.handoff(true));
        terminal.feed(&ledger.resume(true));
        terminal.feed(&ledger.reassert(false));
        terminal.feed(&ledger.terminal_exit_sequence());
        assert_eq!(terminal.lost_preexisting, 0);
        assert_eq!(terminal.main, 1);
        assert_eq!(terminal.alternate, 0);

        terminal.feed(&ledger.push());
        terminal.feed(&ledger.handoff(false));
        terminal.feed(ALTERNATE_SCREEN_ENTER);
        terminal.feed(&ledger.resume(false));
        terminal.feed(&ledger.reassert(false));
        terminal.feed(&ledger.terminal_exit_sequence());
        assert_eq!(terminal.lost_preexisting, 0);
        assert_eq!(terminal.main, 1);
        assert_eq!(terminal.alternate, 0);
    }

    #[test]
    fn repeated_reassertion_emits_pop_then_push_without_growing_depth() {
        let mut ledger = KittyKeyboardLedger::new();
        assert_eq!(ledger.reassert(false), KITTY_KEYBOARD_PUSH);
        assert_eq!(
            ledger.reassert(false),
            format!("{KITTY_KEYBOARD_POP}{KITTY_KEYBOARD_PUSH}")
        );
        assert_eq!(ledger.pop_all(), KITTY_KEYBOARD_POP);
        assert_eq!(ledger.pop(), "");
    }

    #[test]
    fn alternate_leave_pops_only_what_hermes_pushed_there() {
        let mut ledger = KittyKeyboardLedger::new();
        terminal_push_inline(&mut ledger);
        ledger.enter_alternate();
        terminal_push_alt_twice(&mut ledger);
        assert_eq!(
            ledger.leave_alternate(),
            format!("{KITTY_KEYBOARD_POP}{KITTY_KEYBOARD_POP}")
        );
        assert_eq!(ledger.pop_all(), KITTY_KEYBOARD_POP);
        assert_eq!(ledger.pop(), "");
    }

    fn terminal_push_inline(ledger: &mut KittyKeyboardLedger) {
        assert_eq!(ledger.push(), KITTY_KEYBOARD_PUSH);
    }

    fn terminal_push_alt_twice(ledger: &mut KittyKeyboardLedger) {
        assert_eq!(ledger.push(), KITTY_KEYBOARD_PUSH);
        assert_eq!(ledger.push(), KITTY_KEYBOARD_PUSH);
    }
}
