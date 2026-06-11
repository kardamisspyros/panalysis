"""
pty_session.py
--------------
Διαπλατφορμική (cross-platform) αφαίρεση ψευδο-τερματικού (pseudo-terminal).

Σκοπός:
    Να τρέχουμε το Claude Code **διαδραστικά** (interactive TUI), σαν να
    βρισκόταν σε πραγματικό τερματικό, ώστε να εμφανίζει τα prompts/ερωτήσεις
    του και να μπορούμε να απαντάμε στο stdin του.

Υλοποίηση ανά πλατφόρμα:
    * POSIX (Linux/Mac): stdlib `pty` (openpty) + `subprocess` + `os.read/write`.
    * Windows: `pywinpty` (ConPTY) μέσω της κλάσης `winpty.PtyProcess`.

Σχεδιασμός:
    Ένα κοινό API (`PtySession`) με μεθόδους `read()/write()/is_alive()/wait()`.
    Η ανάγνωση γίνεται από ΞΕΧΩΡΙΣΤΟ νήμα που τροφοδοτεί μια thread-safe ουρά,
    ώστε ο καλών να κάνει non-blocking reads με timeout — ίδια συμπεριφορά
    και στις δύο πλατφόρμες.
"""

from __future__ import annotations

import os
import queue
import re
import sys
import threading
from typing import Optional

#: True αν τρέχουμε σε Windows (καθορίζει το backend).
IS_WINDOWS: bool = sys.platform.startswith("win")

#: Regex που αφαιρεί ANSI escape sequences (χρώματα, κίνηση δρομέα κ.λπ.).
#: Το interactive TUI του Claude Code εκπέμπει πολλά τέτοια· τα καθαρίζουμε
#: για να γίνεται αξιόπιστη ανίχνευση ερωτήσεων και ευανάγνωστο logging.
#: Καλύπτει: C1 single-char escapes, CSI, OSC (BEL- ή ST-terminated) και
#: charset-designation (ESC ( B κ.λπ.) — το τελευταίο αλλιώς διαρρέει ως «(B».
_ANSI_RE = re.compile(
    r"\x1B(?:"
    r"[@-Z\\-_]"               # C1 single-char escapes
    r"|\[[0-?]*[ -/]*[@-~]"    # CSI sequences (χρώμα, κίνηση δρομέα)
    r"|\][^\x07\x1B]*(?:\x07|\x1B\\)"  # OSC (τίτλος) — BEL ή ST τερματισμός
    r"|[()#][0-9A-Za-z]"       # charset designation (ESC ( B / ESC ) 0 ...)
    r")"
)


def strip_ansi(text: str) -> str:
    """Αφαιρεί όλα τα ANSI escape sequences από ένα string."""
    return _ANSI_RE.sub("", text)


class PtySession:
    """
    Διαδραστική συνεδρία υποδιεργασίας πάνω από ψευδο-τερματικό.

    Παράδειγμα:
        s = PtySession(["claude", "κάνε κάτι"], cwd="/repo")
        while s.is_alive():
            chunk = s.read(timeout=1.0)
            if chunk:
                print(chunk, end="")
        s.wait()
    """

    #: Μέγεθος buffer ανά ανάγνωση από το pty.
    _READ_SIZE = 4096

    def __init__(
        self,
        cmd: list[str],
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        dimensions: tuple[int, int] = (50, 120),
    ) -> None:
        """
        :param cmd:        Λίστα ορισμάτων (argv) προς εκτέλεση.
        :param cwd:        Κατάλογος εργασίας.
        :param env:        Μεταβλητές περιβάλλοντος (default: τρέχον περιβάλλον).
        :param dimensions: (rows, cols) του ψευδο-τερματικού.
        """
        self._cmd = cmd
        self._cwd = cwd
        self._env = env or os.environ.copy()
        self._rows, self._cols = dimensions

        # Ουρά τμημάτων εξόδου· `None` = σήμα EOF (η ροή έκλεισε).
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._eof = False
        self._exit_code: Optional[int] = None

        # Backend-specific αντικείμενα.
        self._win_proc = None       # winpty.PtyProcess (Windows)
        self._master_fd: Optional[int] = None  # POSIX master fd
        self._posix_proc = None     # subprocess.Popen (POSIX)

        if IS_WINDOWS:
            self._spawn_windows()
        else:
            self._spawn_posix()

        # Νήμα ανάγνωσης (κοινό και για τις δύο πλατφόρμες).
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    # ------------------------------------------------------------------ #
    #  Spawning ανά πλατφόρμα
    # ------------------------------------------------------------------ #
    def _spawn_windows(self) -> None:
        """Εκκίνηση μέσω pywinpty (ConPTY)."""
        try:
            from winpty import PtyProcess  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Λείπει το pywinpty. Εγκατέστησέ το: pip install pywinpty"
            ) from exc

        # Το PtyProcess.spawn δέχεται λίστα argv ή string εντολής.
        self._win_proc = PtyProcess.spawn(
            self._cmd,
            cwd=self._cwd,
            env=self._env,
            dimensions=(self._rows, self._cols),
        )

    def _spawn_posix(self) -> None:
        """Εκκίνηση μέσω stdlib pty.openpty() + subprocess."""
        import fcntl
        import struct
        import subprocess
        import termios

        master_fd, slave_fd = os.openpty()
        self._master_fd = master_fd

        # Ορισμός μεγέθους παραθύρου (TIOCSWINSZ) ώστε το TUI να μη σπάει.
        winsize = struct.pack("HHHH", self._rows, self._cols, 0, 0)
        try:
            fcntl.ioctl(master_fd, termios.TIOCSWINSZ, winsize)
        except OSError:
            pass  # best-effort

        self._posix_proc = subprocess.Popen(
            self._cmd,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            cwd=self._cwd,
            env=self._env,
            close_fds=True,
            start_new_session=True,  # δικό του session/controlling tty
        )
        os.close(slave_fd)  # ο γονέας κρατά μόνο το master

    # ------------------------------------------------------------------ #
    #  Νήμα ανάγνωσης
    # ------------------------------------------------------------------ #
    def _backend_read(self) -> str:
        """Μία (πιθανώς blocking) ανάγνωση από το backend. '' ή εξαίρεση = EOF."""
        if IS_WINDOWS:
            assert self._win_proc is not None
            # Το pywinpty.read() επιστρέφει str· σε EOF σηκώνει EOFError.
            return self._win_proc.read(self._READ_SIZE)
        assert self._master_fd is not None
        data = os.read(self._master_fd, self._READ_SIZE)
        return data.decode("utf-8", errors="replace")

    def _reader_loop(self) -> None:
        """Διαβάζει συνεχώς από το pty και τροφοδοτεί την ουρά."""
        while True:
            try:
                chunk = self._backend_read()
            except (EOFError, OSError):
                break  # η ροή έκλεισε
            if not chunk:
                break
            self._queue.put(chunk)
        self._queue.put(None)  # σήμα EOF

    # ------------------------------------------------------------------ #
    #  Δημόσιο API
    # ------------------------------------------------------------------ #
    def read(self, timeout: float = 1.0) -> Optional[str]:
        """
        Επιστρέφει το επόμενο διαθέσιμο τμήμα εξόδου.

        :return: string με έξοδο, '' αν δεν ήρθε τίποτα μέσα στο timeout,
                 ή None αν έφτασε EOF (η διεργασία τερμάτισε τη ροή).
        """
        if self._eof:
            return None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return ""
        if item is None:
            self._eof = True
            return None
        return item

    def write(self, text: str) -> None:
        """Γράφει κείμενο στο stdin του ψευδο-τερματικού."""
        if not self.is_alive():
            return
        try:
            if IS_WINDOWS:
                assert self._win_proc is not None
                self._win_proc.write(text)
            else:
                assert self._master_fd is not None
                os.write(self._master_fd, text.encode("utf-8"))
        except (OSError, EOFError):
            pass  # η διεργασία μπορεί να έκλεισε στο μεταξύ

    def is_alive(self) -> bool:
        """True αν η υποδιεργασία τρέχει ακόμη."""
        if IS_WINDOWS:
            return bool(self._win_proc and self._win_proc.isalive())
        return bool(self._posix_proc and self._posix_proc.poll() is None)

    def wait(self, timeout: Optional[float] = None) -> Optional[int]:
        """Περιμένει τον τερματισμό και επιστρέφει τον κωδικό εξόδου."""
        if IS_WINDOWS:
            assert self._win_proc is not None
            try:
                self._exit_code = self._win_proc.wait(timeout)
            except Exception:  # noqa: BLE001 (timeout/already-dead variants)
                self._exit_code = self._win_proc.exitstatus
        else:
            assert self._posix_proc is not None
            try:
                self._exit_code = self._posix_proc.wait(timeout=timeout)
            except Exception:  # noqa: BLE001 (TimeoutExpired)
                self._exit_code = self._posix_proc.returncode
        return self._exit_code

    @property
    def exit_code(self) -> Optional[int]:
        """Ο κωδικός εξόδου (None αν δεν έχει τερματίσει ακόμη)."""
        return self._exit_code

    def terminate(self) -> None:
        """Βίαιος τερματισμός της υποδιεργασίας και καθαρισμός πόρων."""
        try:
            if IS_WINDOWS:
                if self._win_proc and self._win_proc.isalive():
                    self._win_proc.terminate(force=True)
            else:
                if self._posix_proc and self._posix_proc.poll() is None:
                    self._posix_proc.terminate()
        except (OSError, EOFError):
            pass
        finally:
            if not IS_WINDOWS and self._master_fd is not None:
                try:
                    os.close(self._master_fd)
                except OSError:
                    pass
                self._master_fd = None
