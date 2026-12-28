//! Interrupting `a; b` never runs `b`: the process group is frozen around
//! the signal on platforms that signal its members one by one.
//!
//! When a command is stopped (`/stop`, Ctrl+C, a timeout) the local backend
//! signals the shell's process group. Linux delivers a group signal under
//! one lock, so the shell is signalled before it can see its child die.
//! macOS signals the members one by one, so a killed foreground child can
//! wake the waiting shell first, and the shell starts the NEXT command of
//! the line during cancellation: `long_step; rm -rf build` can run the `rm`
//! after the stop.
//!
//! Stopping the group, sending the signal, and continuing it again closes
//! that window: a stopped member keeps the signal pending and takes it on
//! `SIGCONT` before it runs another instruction, so no member can act
//! between the signals. The stop is best-effort: a failure to stop or to
//! continue never blocks the signal itself. The signal bindings belong to
//! the backend that owns the process, so every signal travels through the
//! [`GroupSignaler`] trait; the final `SIGKILL` escalation uses the safe
//! helper the terminal crate already exposes.
//!
//! No unsafe code is involved and no process group `0` or `1` is ever
//! signalled: `0` means the caller's own group and `1` is `init`.

#![forbid(unsafe_code)]

use std::io;

/// A signal a group interrupt sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSignal {
    /// Stop every member.
    Stop,
    /// Continue every stopped member.
    Continue,
    /// Ask the members to terminate.
    Terminate,
    /// Kill the members.
    Kill,
}

/// How the running platform delivers a signal to a process group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalDelivery {
    /// Members are signalled one by one (macOS): the group is frozen around
    /// the signal.
    MemberByMember,
    /// The whole group is signalled under one lock (Linux): nothing has to
    /// be frozen.
    GroupWide,
    /// The platform has no process groups (Windows).
    Unsupported,
}

/// The delivery model of the platform named by `std::env::consts::OS`.
#[must_use]
pub fn signal_delivery(os: &str) -> SignalDelivery {
    match os {
        "macos" => SignalDelivery::MemberByMember,
        "windows" => SignalDelivery::Unsupported,
        _ => SignalDelivery::GroupWide,
    }
}

/// Sends one signal to every process of a process group.
///
/// The backend that owns the processes supplies the bindings. A group that
/// no longer exists is reported as [`io::ErrorKind::NotFound`].
pub trait GroupSignaler {
    /// Deliver `signal` to the group with id `pgid`.
    fn send(&self, pgid: u32, signal: GroupSignal) -> io::Result<()>;
}

/// Signal every member of the group `pgid`.
///
/// Where members are signalled one by one the group is stopped first and
/// continued afterwards; both are best-effort, so their failures are
/// dropped and only the signal's own result is returned. Groups `0` and `1`
/// are refused: `0` is the caller's own group and `1` is `init`.
pub fn signal_group_frozen(
    signaler: &impl GroupSignaler,
    pgid: u32,
    signal: GroupSignal,
    delivery: SignalDelivery,
) -> io::Result<()> {
    if pgid <= 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "process group 0 or 1 is never signalled",
        ));
    }
    if delivery == SignalDelivery::Unsupported {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this platform has no process groups",
        ));
    }
    if delivery == SignalDelivery::MemberByMember {
        let _ = signaler.send(pgid, GroupSignal::Stop);
    }
    let result = signaler.send(pgid, signal);
    if delivery == SignalDelivery::MemberByMember {
        let _ = signaler.send(pgid, GroupSignal::Continue);
    }
    result
}

/// Outcome of the first phase of a group interrupt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupInterrupt {
    /// The group was asked to terminate; a grace wait precedes any kill.
    TerminateSent,
    /// The group is gone already; nothing is running.
    GroupGone,
}

/// Start a group interrupt: `SIGTERM` to every member, with the group
/// frozen around it where that is needed.
///
/// `NotFound` means the group was reaped before the signal landed, which is
/// the outcome the interrupt wanted.
pub fn interrupt_group(
    signaler: &impl GroupSignaler,
    pgid: u32,
    delivery: SignalDelivery,
) -> io::Result<GroupInterrupt> {
    match signal_group_frozen(signaler, pgid, GroupSignal::Terminate, delivery) {
        Ok(()) => Ok(GroupInterrupt::TerminateSent),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(GroupInterrupt::GroupGone),
        Err(error) => Err(error),
    }
}

/// End a group interrupt that outlived its grace period: `SIGKILL` to
/// every member, through the terminal crate's safe helper.
///
/// The helper ignores invalid identifiers and groups that were reaped
/// already, so the escalation is safe to attempt unconditionally.
pub fn escalate_group_kill(pgid: u32) {
    hermes_terminal::kill_optional_process_group((pgid > 1).then_some(pgid));
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Records every signal it is asked for; `fails` names the signals it refuses.
    struct Recorder {
        sent: Mutex<Vec<(u32, GroupSignal)>>,
        fails: &'static [GroupSignal],
    }

    impl Recorder {
        fn new(fails: &'static [GroupSignal]) -> Self {
            Self {
                sent: Mutex::new(Vec::new()),
                fails,
            }
        }

        fn sent(&self) -> Vec<(u32, GroupSignal)> {
            self.sent.lock().unwrap().clone()
        }
    }

    impl GroupSignaler for Recorder {
        fn send(&self, pgid: u32, signal: GroupSignal) -> io::Result<()> {
            self.sent.lock().unwrap().push((pgid, signal));
            if self.fails.contains(&signal) {
                return Err(io::Error::new(io::ErrorKind::NotFound, "gone"));
            }
            Ok(())
        }
    }

    #[test]
    fn a_group_signalled_member_by_member_is_frozen_around_the_signal() {
        let recorder = Recorder::new(&[]);
        signal_group_frozen(
            &recorder,
            42,
            GroupSignal::Terminate,
            SignalDelivery::MemberByMember,
        )
        .unwrap();
        assert_eq!(
            recorder.sent(),
            [
                (42, GroupSignal::Stop),
                (42, GroupSignal::Terminate),
                (42, GroupSignal::Continue),
            ]
        );
    }

    #[test]
    fn a_group_signalled_under_one_lock_needs_no_freeze() {
        let recorder = Recorder::new(&[]);
        signal_group_frozen(
            &recorder,
            42,
            GroupSignal::Terminate,
            SignalDelivery::GroupWide,
        )
        .unwrap();
        assert_eq!(recorder.sent(), [(42, GroupSignal::Terminate)]);
    }

    #[test]
    fn the_freeze_is_best_effort_and_never_blocks_the_signal() {
        let recorder = Recorder::new(&[GroupSignal::Stop, GroupSignal::Continue]);
        signal_group_frozen(
            &recorder,
            42,
            GroupSignal::Terminate,
            SignalDelivery::MemberByMember,
        )
        .unwrap();
        assert_eq!(recorder.sent().len(), 3);
    }

    #[test]
    fn the_signals_own_failure_is_returned() {
        struct Refuses;
        impl GroupSignaler for Refuses {
            fn send(&self, _pgid: u32, signal: GroupSignal) -> io::Result<()> {
                Err(io::Error::new(
                    if signal == GroupSignal::Stop || signal == GroupSignal::Continue {
                        io::ErrorKind::Other
                    } else {
                        io::ErrorKind::PermissionDenied
                    },
                    "refused",
                ))
            }
        }
        let error = signal_group_frozen(
            &Refuses,
            42,
            GroupSignal::Terminate,
            SignalDelivery::MemberByMember,
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert!(interrupt_group(&Refuses, 42, SignalDelivery::GroupWide).is_err());
    }

    #[test]
    fn a_reaped_group_counts_as_interrupted() {
        let recorder = Recorder::new(&[GroupSignal::Terminate]);
        assert_eq!(
            interrupt_group(&recorder, 42, SignalDelivery::GroupWide).unwrap(),
            GroupInterrupt::GroupGone
        );
        let live = Recorder::new(&[]);
        assert_eq!(
            interrupt_group(&live, 42, SignalDelivery::GroupWide).unwrap(),
            GroupInterrupt::TerminateSent
        );
    }

    #[test]
    fn reserved_groups_and_platforms_without_groups_are_refused() {
        let recorder = Recorder::new(&[]);
        for reserved in [0, 1] {
            assert_eq!(
                signal_group_frozen(
                    &recorder,
                    reserved,
                    GroupSignal::Kill,
                    SignalDelivery::GroupWide
                )
                .unwrap_err()
                .kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            signal_group_frozen(
                &recorder,
                42,
                GroupSignal::Kill,
                SignalDelivery::Unsupported
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::Unsupported
        );
        assert!(recorder.sent().is_empty());
        escalate_group_kill(0);
        escalate_group_kill(1);
    }

    #[test]
    fn the_delivery_model_follows_the_platform() {
        assert_eq!(signal_delivery("macos"), SignalDelivery::MemberByMember);
        assert_eq!(signal_delivery("linux"), SignalDelivery::GroupWide);
        assert_eq!(signal_delivery("windows"), SignalDelivery::Unsupported);
        assert_eq!(
            signal_delivery(std::env::consts::OS),
            if cfg!(target_os = "macos") {
                SignalDelivery::MemberByMember
            } else if cfg!(windows) {
                SignalDelivery::Unsupported
            } else {
                SignalDelivery::GroupWide
            }
        );
    }
}
