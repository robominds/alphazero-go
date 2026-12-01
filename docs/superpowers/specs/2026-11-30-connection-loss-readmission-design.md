# Readmission after a lost connection

Mark Castelluccio, 2026-11-30. Written with Claude Code (Claude Opus 5.5).

## Why

Readmission (`2026-11-19-streamed-arena-and-readmission-design.md`) brings
back an engine whose machine was **observed unreachable**. An engine whose
sessions fail twice **while its machine still answers** stays retired for
the phase, so that a crash loop is not retried every `readmit_seconds`.

On 2026-11-29/30 (generation 12's self-play) the PC's network path stalled
four times. Established ssh connections died ("Read from remote host ...:
Operation timed out"), and new connections timed out for a while. The first
two failures were followed by a probe that found the PC unreachable, and it
was readmitted, as designed. The last two were followed by a probe that
found the PC answering: by then new connections worked again. The engine
counted as "failing while its machine answers" and sat out the rest of a
~27 h phase. The PC plays about 47% of self-play.

The instantaneous probe after a failure is the wrong signal for a network
stall. The session's own ssh already says what happened: ssh exits with
255 when the connection fails or dies (its ServerAlive check gives up
after 60 s), and with the remote command's status otherwise. But a remote
command killed by a signal (a segfault, an abort) also makes ssh exit with
255, and silently. When the connection fails, ssh writes its own message
to stderr, which is the session's log (`Read from remote host ...:
Operation timed out`, `client_loop: send disconnect: Broken pipe`).

*Revised 2026-11-30, while implementing it: the first version took ssh's
255 alone as exact. On the cluster, `ssh host 'exec sh -c "kill -SEGV
$$"'` exits with 255 and prints nothing, so a crashing `selfplay` would
have read as a lost connection and cycled every `readmit_seconds`. The
design now also requires ssh's own message.*

## Goals

- A session that ends because **its connection was lost** counts as the
  machine going away, whatever a probe finds right after. After the usual
  second session, an engine whose last failure was a lost connection
  **waits for readmission** instead of retiring for the phase.
- Failures of the engine itself keep today's rule: two failed sessions
  while the machine answers retire it for the phase.
- Both dynamic phases (self-play and dynamic arena waves) get it: they
  share `DynamicPhase`.

## Non-goals

- Finding the network fault itself; monitoring runs separately.
- Static phases (static arena, static self-play slices): untouched.
- Readmitting engines retired for engine failures, after any delay.
- A cap on readmissions: each costs at least `readmit_seconds` idle.
- Classifying failures of scp uploads during a session's setup; scp's exit
  status does not distinguish a lost connection.

## Anti-goals

- A broken engine (a crash, a refused network, a bad frame, a game that
  fails verification, a no-game timeout) cycling every `readmit_seconds`.
- Any change to results, manifests' formats, or `config.cfg` keys.

## Approaches considered

- **Classify by ssh's exit status and its own message (chosen).** 255
  alone is not exact: a remote program that dies of a signal gives 255 too,
  with no message. ssh's client message that its connection failed is what
  only a lost connection writes.
- **Readmit every retired engine after a delay.** Simpler, but a broken
  engine cycles all phase (an anti-goal).
- **More attempts before retiring.** Does not cover an outage of minutes.

## Design

- **What counts as a lost connection.** A session failure is a *lost
  connection* when the session's stream process, ssh, exited with status
  255 **and** wrote its own message that the connection failed into what
  the session's log gained during the session. The log is shared (the
  remote `selfplay`'s stderr, scp, the cleanup's ssh commands, probes), so
  the session notes the log's length as the stream starts and reads only
  what came after, once the process is reaped and before the cleanup
  writes there. Only ssh client lines count, at a line's start: `Read from
  remote host `, `client_loop: `, `Timeout, server `, and `Connection to
  ... closed by remote host`.
  - A remote death by signal also gives 255, with no message. It is
    `selfplay`'s own failure, as is a 255 with a message not in that list.
    Both retire the engine as today, which is the safe direction.
  - A session that failed for another reason first (a bad frame, a
    verification failure, a no-game timeout) is not one, even if ssh later
    exits 255 because it was stopped.
  - Only `SshTransport` sessions can have one; the subprocess and
    in-process transports in practice do not (the code is
    transport-agnostic, but no such transport writes ssh's lines; a test's
    fake remote may imitate one).
- **Seeing the exit status.** Today a failed session stops its process
  before waiting for it, so a stopped ssh reports no exit status. After the
  stream reaches end of file (the process closed its output, so it is
  ending), the session gives the process up to 5 s to exit by itself before
  stopping it, so its status is known. Other failure paths stop it at once,
  as today.
- **Waiting.** In `runRemote`, the outcome of a remote engine's two
  sessions decides what follows:
  - a session ended well: as today;
  - the machine did not answer after a failure: wait for readmission, as
    today;
  - the last failure was a lost connection, and the machine answers: wait
    for readmission (new);
  - otherwise: retired for the phase, as today.

  The wait is today's `awaitMachine`: the first probe after
  `readmit_seconds`, the same build and backend checks, the earlier
  sessions' processes and job files removed before the new session, and
  then two sessions again.
- **Notes.** The retirement note is today's, with the reason "its
  connection to M was lost": "X retired for this generation (its
  connection to M was lost); the other engines play its games; ..." (or
  "wave"). The readmission note is today's.
- **Turned off** with `readmit_seconds = 0`, as readmission is: the engine
  then retires for the phase, as today.
- **Tests.** A test hook makes a session's failure count as a lost
  connection, since the test transports have no ssh. With it, an engine
  whose machine answers is readmitted and finishes games; without it, an
  engine failing twice stays retired (today's test still passes). The
  5 s exit grace is tested on `ChildProcess` with a child that exits with
  255 just after closing its output. Through a real process (the subprocess
  transport's fake remote), a stream that exits with 255 after writing an
  ssh-style message is a lost connection; one that exits with 255 silently
  is not. The message matcher is unit-tested with made-up lines and checked
  against the logs of the 2026-11-29/30 stalls.

## Left to the builder

- How the lost-connection result travels from `session()` to `runRemote`
  (an exception type or a flag on the engine).
- The test hook's name and form.
- How the 5 s grace is expressed on `StreamChannel` (a timed wait, or
  polling for exit).
