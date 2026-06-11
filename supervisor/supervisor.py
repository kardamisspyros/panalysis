"""
supervisor.py
-------------
AI Supervisor — Αυτόματος επόπτης εκτέλεσης του Claude Code.

Ρόλος:
    * Διαβάζει εργασίες (tasks) από το tasks.json.
    * Εκτελεί κάθε φάση (phase) τρέχοντας το Claude Code **διαδραστικά** μέσα σε
      ψευδο-τερματικό (PTY) — pty στο Linux/Mac, ConPTY/pywinpty στα Windows.
    * Παρακολουθεί σε πραγματικό χρόνο την έξοδο του interactive TUI.
    * Όταν το Claude Code κάνει ερώτηση/ζητά επιβεβαίωση -> ρωτά το DeepSeek
      και γράφει την απάντηση πίσω στο stdin του ψευδο-τερματικού.
    * Σε σφάλμα -> auto-retry έως 3 φορές, με ανάλυση από το DeepSeek.
    * Καταγράφει τα πάντα σε UTF-8 και παράγει τελική αναφορά (report).

Χρήση:
    python supervisor.py                # τρέχει όλες τις εργασίες του tasks.json
    python supervisor.py --tasks x.json # custom αρχείο εργασιών
    python supervisor.py --dry-run      # χωρίς πραγματική κλήση Claude Code
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from deepseek_client import DeepSeekClient
from pty_session import PtySession, strip_ansi

# --------------------------------------------------------------------------- #
#  Σταθερές & διαδρομές
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
DEFAULT_TASKS_FILE = BASE_DIR / "tasks.json"

#: Μέγιστος αριθμός προσπαθειών (retries) ανά φάση σε περίπτωση σφάλματος.
MAX_RETRIES = 3

#: Δευτερόλεπτα σιωπής ΑΦΟΥ εμφανιστεί κάτι που μοιάζει με ερώτηση, πριν
#: στείλουμε απάντηση (αφήνουμε το TUI να «κατασταλάξει»/render-αρει πλήρως).
QUESTION_SETTLE = 2.5

#: Δευτερόλεπτα συνολικής σιωπής χωρίς ερώτηση -> θεωρούμε ότι η φάση
#: ολοκληρώθηκε και το TUI περιμένει στο κενό prompt -> κλείνουμε τη συνεδρία.
COMPLETION_IDLE = 20.0

#: Απόλυτο όριο διάρκειας μιας φάσης (δευτερόλεπτα) για αποφυγή κολλήματος.
PHASE_HARD_TIMEOUT = 900.0

#: TUI glyphs/σύμβολα που αφαιρούνται για «καθαρή» ανίχνευση κατάστασης.
#: Το interactive TUI κάνει redraw χαρακτήρα-χαρακτήρα και σπάει λέξεις με
#: box-drawing/spinner glyphs — δεν φέρουν σημασιολογία ερώτησης.
_TUI_NOISE_RE = re.compile(r"[─╌│┌┐└┘├┤┬┴┼❯●○◆◇✻✶✽✢✳✺✦*⠂⠐⠠⠈⢀⎿‹›←→·]+")

# --------------------------------------------------------------------------- #
#  Markers κατάστασης TUI
#
#  ΣΗΜΑΝΤΙΚΟ: το interactive TUI κάνει redraw χαρακτήρα-χαρακτήρα και ΣΥΧΝΑ ΧΑΝΕΙ
#  ΤΑ ΚΕΝΑ («Entertoselect», «esctointerrupt»). Γι' αυτό ΟΛΑ τα markers είναι
#  regex με προαιρετικά κενά (\s*) — αλλιώς δεν αντιστοιχίζονται.
# --------------------------------------------------------------------------- #

#: «MENU» = κάθε ΕΝΕΡΓΟ prompt που περιμένει ΕΠΙΛΟΓΗ (αριθμό ή yes/no). Καλύπτει
#: ΚΑΙ ΤΟΥΣ 7 τύπους που εμφανίζονται ως μενού: yes/no, numbered MC (οσωνδήποτε
#: επιλογών), trust/permission, conflict (overwrite/merge/skip), error-decision
#: (retry/skip/abort), phase-completion confirm. Φραστικές ενδείξεις:
MENU_PHRASE_PATTERNS = [
    re.compile(r"do\s*you\s*want\s*to", re.I),
    re.compile(r"would\s*you\s*like\s*(?:me\s*)?to", re.I),
    re.compile(r"do\s*you\s*trust", re.I),                 # trust-folder prompt
    re.compile(r"\b(allow|approve|proceed)\s+(?:this|with|the)\b", re.I),
    re.compile(r"\b1\.?\s*yes\b.{0,200}?\bno\b", re.I | re.S),  # numbered yes/no
    re.compile(r"\b(y\s*/\s*n|\[y\s*/\s*n\]|yes\s*/\s*no)\b", re.I),
    re.compile(r"\b(retry|skip|abort)\b.{0,60}?\b(retry|skip|abort|cancel)\b", re.I),
    re.compile(r"\b(overwrite|merge|replace)\b.{0,60}?\b(skip|overwrite|keep\s*both|cancel|merge)\b", re.I),
    re.compile(r"\b(να\s*συνεχίσω|επιβεβαίωσε|έγκριση|εγκρίνεις)\b", re.I),
]

#: Αριθμημένο μενού: τουλάχιστον «1. … 2. …» (όσες επιλογές κι αν ακολουθούν).
_MENU_OPTIONS_RE = re.compile(r"\b1\.\s*\S.{0,200}?\b2\.\s*\S", re.S)
#: Ένδειξη ότι ένα αριθμημένο μενού είναι ΕΝΕΡΓΟ (το ισοδύναμο του «? for
#: shortcuts» για τα AskUserQuestion μενού). Space-insensitive.
_MENU_NAV_RE = re.compile(r"enter\s*to\s*select|esc\s*to\s*cancel|to\s*navigate", re.I)

#: Σημάδι ότι το Claude Code ΔΟΥΛΕΥΕΙ (μην παρεμβαίνεις — περίμενε).
_WORKING_RE = re.compile(r"esc\s*to\s*interrupt", re.I)
#: Live spinner («(3s · ↓ 4 tokens)») — επίσης ένδειξη ενεργής εργασίας.
_WORKING_SPINNER_RE = re.compile(r"\(\d+\s*s\b|[↓↑]\s*\d+\s*tokens", re.I)

#: Σημάδι ότι το Claude Code είναι IDLE και περιμένει ΝΕΑ εντολή (όχι ερώτηση).
#: Όταν αυτό είναι το ΠΙΟ ΠΡΟΣΦΑΤΟ frame -> η φάση θεωρείται ολοκληρωμένη.
_IDLE_RE = re.compile(r"for\s*shortcuts|for\s*agents", re.I)

#: FREE-TEXT διευκρίνιση: το Claude είναι σε idle input box ΑΛΛΑ το τελευταίο
#: του μήνυμα είναι ΕΡΩΤΗΣΗ που ζητά κείμενο (όχι yes/no, όχι αριθμό). Ξεχωρίζει
#: από το idle-completion με βάση το ΠΕΡΙΕΧΟΜΕΝΟ του τελευταίου μηνύματος (●).
#: (Σημ.: στα Ελληνικά το ερωτηματικό είναι «;» — το λαμβάνουμε υπόψη.)
FREE_TEXT_REQUEST_PATTERNS = [
    re.compile(r"\bwhich\b.{0,80}[?;]", re.I),
    re.compile(r"\bcould you (?:please )?(?:specify|clarify|provide|tell me|confirm)\b", re.I),
    re.compile(r"\bplease (?:specify|clarify|provide|confirm|let me know)\b", re.I),
    re.compile(r"\bwhat (?:should|would you like|name|value)\b", re.I),
    re.compile(r"\bdo you mean\b", re.I),
    re.compile(r"(ποια|ποιο|ποιον|ποιες|τι όνομα|διευκρίνισε|να χρησιμοποιήσω|σε ποια)\b.{0,80}[?;]", re.I),
]

#: Idle «filler» του Claude όταν περιμένει ΝΕΑ εντολή (ΟΧΙ διευκρινιστική
#: ερώτηση). Αν το μήνυμα ταιριάζει εδώ -> completion, ΟΧΙ free-text απάντηση.
#: (Αλλιώς θα ξανα-εμφανιζόταν το παλιό loop όπου ο επόπτης «εφεύρισκε» tasks.)
FREE_TEXT_IDLE_FILLERS = (
    "standing by", "send me", "an actual task", "a real instruction",
    "i'll wait", "whenever you're ready", "type out", "describe what you want",
    "what you'd like me to do",
)

#: Ανώτατος αριθμός free-text απαντήσεων ανά φάση — φράγμα κατά του loop: αν το
#: Claude συνεχίζει να ρωτά μετά από τόσες, ολοκληρώνουμε αντί να κολλήσουμε.
MAX_FREE_TEXT = 2

#: Μοτίβα που υποδηλώνουν σφάλμα στην έξοδο.
ERROR_PATTERNS = [
    re.compile(r"\b(error|exception|traceback|failed|fatal)\b", re.I),
    re.compile(r"\b(σφάλμα|απέτυχε)\b", re.I),
]

#: Μοτίβα που υποδηλώνουν ότι το Claude Code σταμάτησε λόγω ορίου context/token.
#: Ανίχνευσή τους -> αυτόματο checkpoint + ομαλό σταμάτημα (όχι retry).
CONTEXT_LIMIT_PATTERNS = [
    re.compile(r"context\s*(?:limit|window)", re.I),
    re.compile(r"token\s*limit", re.I),
    re.compile(r"maximum\s*context", re.I),
    re.compile(r"context\s*(?:length\s*)?(?:exceeded|full)", re.I),
    re.compile(r"out\s*of\s*context", re.I),
    re.compile(r"ran\s*out\s*of\s*(?:context|tokens)", re.I),
    re.compile(r"exceed(?:s|ed)?\s*the\s*(?:context|token)", re.I),
]

#: Μηνύματα auto-compaction του Claude Code (διαχειρίζεται μόνο του το όριο
#: context συμπιέζοντας την ιστορία — μπορεί να χαθεί task context). Τα
#: αντιμετωπίζουμε ως σήμα ορίου -> checkpoint & σταμάτημα (ασφαλέστερο resume).
COMPACTION_PATTERNS = [
    re.compile(r"auto[\s-]*compact", re.I),
    re.compile(r"compact(?:ing|ed)\s*(?:the\s*)?(?:conversation|context|chat|history)", re.I),
    re.compile(r"compacting\s*(?:…|\.\.\.)", re.I),
    re.compile(r"context\s*left\s*until\s*(?:auto[\s-]*)?compact", re.I),
    re.compile(r"running\s*low\s*on\s*context", re.I),
]

#: «Press Enter to continue» κ.λπ. -> απλά στέλνουμε Enter (δεν χρειάζεται DeepSeek).
_PRESS_ENTER_RE = re.compile(
    r"press\s*enter|hit\s*enter|enter\s*to\s*continue|press\s*\[?enter\]?", re.I
)

#: Claude Code rate-limit menu («You've hit your session limit»). Όταν εντοπιστεί,
#: ο supervisor θέτει flag και ξαναστέλνει το phase prompt μετά από RATE_LIMIT_RETRY_INTERVAL
#: αντί να κλείσει τη φάση ως ολοκληρωμένη.
_RATE_LIMIT_RE = re.compile(
    r"you'?ve?\s+hit\s+your\s+(?:session|usage|rate)\s+limit"
    r"|/rate-limit-options"
    r"|resets?\s+\d{1,2}:\d{2}\s*(?:am|pm)",
    re.I,
)

#: Λεπτά αναμονής πριν ξαναστείλουμε το phase prompt μετά από rate limit.
RATE_LIMIT_RETRY_INTERVAL = 300.0  # 5 λεπτά

#: Claude Code permission dialogs that show numbered options and need "2" (Yes, allow
#: during this session). Auto-select without invoking DeepSeek so the session is
#: never interrupted. Covers: VS Code save/overwrite, memory read, tool use, file
#: access, and any future "allow … during this session" dialogs.
_VSCODE_SAVE_RE = re.compile(
    r"save\s*file\s*to\s*continue"
    r"|do\s*you\s*want\s*to\s*(?:save|overwrite)"
    r"|allow\s*all\s*edits\s*during\s*this\s*session"
    r"|allow\s*.{0,60}during\s*this\s*session"
    r"|yes,?\s*allow\s*reading\s*from",
    re.I,
)

#: Prompts που απαιτούν ΑΝΘΡΩΠΟ (login/OAuth/auth) — ΔΕΝ λύνονται από DeepSeek.
#: Όταν εντοπιστούν σε κατάσταση αναμονής -> ομαλό abort φάσης (όχι hang 900s).
AUTH_PROMPT_PATTERNS = [
    re.compile(r"sign\s*in\s*to|log\s*in\s*to|please\s*(?:log|sign)\s*in", re.I),
    re.compile(r"\boauth\b|authoriz(?:e|ation)\s*(?:url|code|required)", re.I),
    re.compile(r"authenticat(?:e|ion)\s*(?:required|needed|failed|to\s*continue)", re.I),
    re.compile(r"paste\s*(?:the\s*)?(?:code|token|url)\s*(?:here|below)?", re.I),
    re.compile(r"(?:open|visit|go\s*to)\s*(?:this\s*)?(?:url|link|page)", re.I),
    re.compile(r"in\s*(?:your\s*)?(?:web\s*)?browser", re.I),
    re.compile(r"enter\s*your\s*api\s*key", re.I),
]

#: Δευτ. «κολλήματος» σε ΑΓΝΩΣΤΗ κατάσταση πριν ενεργοποιηθεί: (a) menu-fallback
#: για μενού χωρίς nav-hint, (b) primary auth-prompt detector. << 900s.
MENU_STALL_TIMEOUT = 45.0

#: ΔΕΥΤΕΡΕΥΩΝ auth detector: keywords που υποδηλώνουν runtime auth blocker
#: (login/authenticate/authorization/token expired/401). Ενεργοποιείται ΑΝΕΞΑΡΤΗΤΑ
#: από working-markers, με ΜΙΚΡΟΤΕΡΟ stall (AUTH_STALL_TIMEOUT). Για να αποφύγουμε
#: false-positives σε εργασίες auth-κώδικα: μετράει μόνο σε state=='working' (όχι
#: idle-completion/menu/question) και ΜΟΝΟ στο tail (περιοχή ενεργού prompt), αφού
#: αφαιρεθούν code/quotes.
AUTH_KEYWORD_PATTERNS = [
    re.compile(r"\blog\s*in\b", re.I),
    re.compile(r"\bauthenticat(?:e|ion|ing|ed)\b", re.I),
    re.compile(r"\bauthoriz(?:e|ation|ing|ed)\b", re.I),
    re.compile(r"\btoken\s*(?:has\s*)?expired\b", re.I),
    re.compile(r"\bsession\s*expired\b", re.I),
    re.compile(r"\b(?:401|unauthorized)\b", re.I),
]
AUTH_STALL_TIMEOUT = 15.0

#: Αρχείο checkpoint — γράφεται όταν χτυπηθεί όριο context/token (ή compaction/
#: auth), ώστε το επόμενο run να συνεχίσει από εκεί που σταμάτησε.
CHECKPOINT_FILE = BASE_DIR / "checkpoint.json"

#: Λέξη-έναυσμα για εκκίνηση από τη γραμμή εντολών (feature 1).
TRIGGER_WORD = "DeepSeek"


# --------------------------------------------------------------------------- #
#  Βοηθητικός Logger (UTF-8)
# --------------------------------------------------------------------------- #
class SessionLogger:
    """Απλός logger που γράφει ταυτόχρονα σε αρχείο (UTF-8) και στην κονσόλα."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        # Άνοιγμα σε λειτουργία append με ρητή κωδικοποίηση UTF-8.
        self._fh = open(log_path, "a", encoding="utf-8", buffering=1)

    def log(self, message: str, *, console: bool = True) -> None:
        """Καταγραφή μηνύματος με χρονοσφραγίδα."""
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        self._fh.write(line + "\n")
        if console:
            # Ασφαλής εκτύπωση ακόμη κι αν η κονσόλα δεν είναι UTF-8.
            try:
                print(line)
            except UnicodeEncodeError:
                print(line.encode("ascii", "replace").decode("ascii"))

    def close(self) -> None:
        self._fh.close()


# --------------------------------------------------------------------------- #
#  Ο κύριος επόπτης
# --------------------------------------------------------------------------- #
class Supervisor:
    """Ορχηστρωτής που τρέχει τις εργασίες και διαχειρίζεται το Claude Code."""

    def __init__(
        self,
        tasks_file: Path,
        dry_run: bool = False,
        claude_cmd: Optional[list[str]] = None,
    ) -> None:
        load_dotenv(BASE_DIR / ".env")

        self.tasks_file = tasks_file
        self.dry_run = dry_run

        # Εντολή εκκίνησης Claude Code (επιτρέπεται override για δοκιμές).
        # ΔΙΑΔΡΑΣΤΙΚΗ λειτουργία: ΧΩΡΙΣ --print, ώστε το Claude Code να τρέχει το
        # interactive TUI και να εμφανίζει τα prompts/ερωτήσεις του — αυτές τις
        # απαντά το DeepSeek μέσω του ψευδο-τερματικού. (Δεν βάζουμε
        # --dangerously-skip-permissions· οι ερωτήσεις έγκρισης ΕΙΝΑΙ το σημείο
        # όπου παρεμβαίνει ο επόπτης.)
        self.claude_cmd = claude_cmd or ["claude"]

        # Στα Windows το `claude` είναι .cmd/.ps1 shim· το subprocess.Popen
        # χρειάζεται την πλήρη διαδρομή (το CreateProcess δεν λύνει το PATHEXT).
        resolved = shutil.which(self.claude_cmd[0])
        if resolved:
            self.claude_cmd[0] = resolved

        # Χρονοσφραγίδα συνεδρίας -> ονόματα αρχείων.
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self.logger = SessionLogger(LOGS_DIR / f"session_{self.timestamp}.log")
        self.report_path = LOGS_DIR / f"report_{self.timestamp}.md"

        # DeepSeek client (παραλείπεται σε dry-run για να μη χρειάζεται κλειδί).
        self.deepseek: Optional[DeepSeekClient] = None
        if not self.dry_run:
            self.deepseek = DeepSeekClient()

        # Συγκέντρωση αποτελεσμάτων για την τελική αναφορά.
        self.report_entries: list[dict[str, Any]] = []

        # Checkpoint state (feature 2).
        self._context_limit_hit = False     # True αν πρέπει να σταματήσουμε (halt)
        self._halt_reason = "context/token limit"  # λόγος halt (για το checkpoint)
        self._tasks: list[dict[str, Any]] = []  # πλήρης λίστα εργασιών (για checkpoint)

    # ------------------------------------------------------------------ #
    #  Φόρτωση εργασιών
    # ------------------------------------------------------------------ #
    def load_tasks(self) -> list[dict[str, Any]]:
        """Διαβάζει και επικυρώνει το tasks.json."""
        with open(self.tasks_file, encoding="utf-8") as fh:
            data = json.load(fh)
        tasks = data.get("tasks", [])
        if not isinstance(tasks, list):
            raise ValueError("Το πεδίο 'tasks' πρέπει να είναι λίστα.")
        self.logger.log(f"Φορτώθηκαν {len(tasks)} εργασίες από {self.tasks_file}")
        return tasks

    # ------------------------------------------------------------------ #
    #  Εκτέλεση μιας φάσης μέσω Claude Code
    # ------------------------------------------------------------------ #
    def run_phase(self, phase_prompt: str, task_context: str) -> tuple[bool, str]:
        """
        Εκτελεί μία φάση ΔΙΑΔΡΑΣΤΙΚΑ μέσα σε ψευδο-τερματικό (PTY).

        Παρακολουθεί την έξοδο του interactive TUI σε πραγματικό χρόνο,
        ανιχνεύει ερωτήσεις/prompts, ζητά απάντηση από το DeepSeek και τη
        γράφει πίσω στο stdin. Όταν η έξοδος μείνει σιωπηλή χωρίς εκκρεμή
        ερώτηση, θεωρεί τη φάση ολοκληρωμένη και κλείνει ομαλά τη συνεδρία.

        Επιστρέφει (success, full_output).
        """
        if self.dry_run:
            self.logger.log(f"[DRY-RUN] Θα έτρεχα τη φάση: {phase_prompt[:80]}...")
            return True, "[dry-run output]"

        # Εκκίνηση του Claude Code σε ψευδο-τερματικό (interactive).
        cmd = self.claude_cmd + [phase_prompt]
        self.logger.log(f"Εκκίνηση Claude Code (PTY): {' '.join(self.claude_cmd)}")
        session = PtySession(cmd, cwd=str(BASE_DIR.parent), env=os.environ.copy())

        output_chunks: list[str] = []
        clean_buffer = ""          # κυλιόμενο καθαρό (χωρίς ANSI) κείμενο
        despaced_tail = ""         # κυλιόμενο ~200-char buffer ΧΩΡΙΣ κενά/glyphs
        partial_line = ""          # ημιτελής γραμμή για ευανάγνωστο logging
        error_detected = False
        answered_sig: Optional[str] = None  # υπογραφή τελευταίας απαντημένης ερώτησης
        free_text_count = 0                  # πλήθος free-text απαντήσεων (cap: MAX_FREE_TEXT)
        rate_limit_waiting = False           # True μετά από rate-limit menu → μην κλείνεις ως idle
        rate_limit_retry_at: float = 0.0    # χρόνος επόμενης επανάληψης phase prompt

        phase_start = time.time()
        last_output_time = time.time()

        while True:
            chunk = session.read(timeout=1.0)
            now = time.time()

            # --- EOF: η διεργασία έκλεισε τη ροή ---
            if chunk is None:
                break

            # --- Ήρθε έξοδος ---
            if chunk:
                output_chunks.append(chunk)
                clean = strip_ansi(chunk)
                # Ανανέωσε τον idle timer ΜΟΝΟ αν το chunk περιέχει ουσιαστικό
                # περιεχόμενο — ΟΧΙ αν είναι μόνο TUI spinner/noise glyphs (●, ✻ κ.λπ.).
                # Χωρίς αυτό, τα spinner glyphs που εκπέμπει το Claude Code ενώ
                # περιμένει είσοδο (π.χ. permission dialog) κρατούν το idle<2.5s
                # και ο supervisor ποτέ δεν στέλνει απάντηση.
                if _TUI_NOISE_RE.sub("", clean).strip():
                    last_output_time = now

                # Καταγραφή ανά ολοκληρωμένη γραμμή για ευανάγνωστο log.
                partial_line += clean
                *full_lines, partial_line = partial_line.split("\n")
                for line in full_lines:
                    text = line.rstrip()
                    if text:
                        self.logger.log(f"  │ {text}")
                        if self._looks_like_error(text):
                            error_detected = True

                clean_buffer = (clean_buffer + clean)[-6000:]

                # Κυλιόμενο despaced buffer (~200 chars): αφαιρεί TUI glyphs ΚΑΙ
                # ΟΛΑ τα κενά, συγκολλώντας λέξεις που το TUI έσπασε ΜΕΣΑ τους σε
                # διαφορετικά render frames -> πιάνει mid-word splits του ορίου.
                frag = re.sub(r"\s+", "", _TUI_NOISE_RE.sub("", clean))
                despaced_tail = (despaced_tail + frag)[-200:]

                # Ανίχνευση ορίου context/token ή auto-compaction στο ΠΛΗΡΕΣ
                # (normalized) buffer ΚΑΙ στο despaced rolling buffer — όχι ανά
                # γραμμή — ώστε να πιάνονται και οι σπασμένες (ακόμη και mid-word)
                # φράσεις του TUI render.
                if not self._context_limit_hit:
                    kind = self._detect_limit_or_compaction(
                        self._normalize_screen(clean_buffer[-2500:])
                    ) or self._detect_limit_or_compaction(despaced_tail)
                    if kind:
                        self._context_limit_hit = True
                        self._halt_reason = (
                            "auto-compaction" if kind == "compaction"
                            else "context/token limit"
                        )
                        self.logger.log(
                            f"  !! Εντοπίστηκε «{self._halt_reason}» — "
                            "θα αποθηκευτεί checkpoint και θα σταματήσουμε."
                        )
                        self._send_exit(session)
                        break

                continue

            # --- Καμία έξοδος μέσα στο timeout (idle κύκλος) ---
            if not session.is_alive():
                break

            idle = now - last_output_time
            recent = clean_buffer[-2000:]
            norm = self._normalize_screen(recent)
            state = self._classify_state(recent)
            sig = norm[-300:]

            # 0) VS Code save/overwrite dialog: numbered options appear in the PTY
            #    (e.g. "1. No  2. Yes, allow all edits during this session").
            #    Auto-select "2" immediately — no DeepSeek call needed.
            if _VSCODE_SAVE_RE.search(norm) and idle >= QUESTION_SETTLE and sig != answered_sig:
                self.logger.log(
                    "  ⮕ VS Code save dialog detected — auto-selecting '2' "
                    "(Yes, allow all edits during this session)."
                )
                session.write("2\r")
                answered_sig = sig
                last_output_time = time.time()
                continue

            # 1) MENU/έγκριση που «κατασταλάξε» -> ο DeepSeek διαλέγει (αριθμό ή
            #    yes/no). Καλύπτει yes/no, MC, trust, conflict, error-decision,
            #    completion-confirm. Το idle prompt (❯ + «? for shortcuts») ΔΕΝ
            #    φτάνει εδώ — ταξινομείται ως 'idle'.
            if state == "menu":
                if idle >= QUESTION_SETTLE and sig != answered_sig:
                    self.logger.log(
                        "  ⮕ Ανιχνεύθηκε μενού/έγκριση. Ρωτάω το DeepSeek..."
                    )
                    answer = self._ask_deepseek_question(recent, task_context)
                    self.logger.log(f"  ⬅ Επιλογή DeepSeek: {answer!r}")
                    # Ανίχνευση rate-limit menu: αν το πρόβλημα είναι όριο session,
                    # μην κλείσουμε αμέσως — περίμενε και ξαναστείλε το phase prompt.
                    if _RATE_LIMIT_RE.search(norm):
                        rate_limit_waiting = True
                        rate_limit_retry_at = time.time() + RATE_LIMIT_RETRY_INTERVAL
                        self.logger.log(
                            f"  !! Rate limit — θα ξαναδοκιμάσω σε "
                            f"{RATE_LIMIT_RETRY_INTERVAL/60:.0f} λεπτά."
                        )
                    # Στο TUI το Enter υποβάλλεται με carriage return.
                    session.write(answer + "\r")
                    answered_sig = sig
                    last_output_time = time.time()
                    continue

            # 2) FREE-TEXT διευκρινιστική ερώτηση -> ο DeepSeek συνθέτει πλήρη
            #    οδηγία βάσει context+constraints. Φράγμα MAX_FREE_TEXT κατά loop.
            elif state == "question":
                if (
                    idle >= QUESTION_SETTLE
                    and sig != answered_sig
                    and free_text_count < MAX_FREE_TEXT
                ):
                    self.logger.log(
                        "  ⮕ Ανιχνεύθηκε διευκρινιστική ερώτηση (free-text). "
                        "Συνθέτω απάντηση με DeepSeek..."
                    )
                    answer = self._compose_free_text(recent, task_context)
                    self.logger.log(f"  ⬅ DeepSeek free-text: {answer!r}")
                    session.write(answer + "\r")
                    answered_sig = sig
                    free_text_count += 1
                    last_output_time = time.time()
                    continue
                # Cap εξαντλήθηκε & σιωπή -> ολοκλήρωσε αντί να κολλήσεις σε loop.
                if free_text_count >= MAX_FREE_TEXT and idle >= COMPLETION_IDLE:
                    self.logger.log(
                        "  ⮕ Εξαντλήθηκαν οι free-text απαντήσεις "
                        f"({MAX_FREE_TEXT}) — κλείσιμο για αποφυγή loop."
                    )
                    self._send_exit(session)
                    break

            # 3) «Press Enter to continue» -> απλά Enter (όχι DeepSeek).
            elif _PRESS_ENTER_RE.search(norm):
                if idle >= QUESTION_SETTLE and sig != answered_sig:
                    self.logger.log("  ⮕ «Press Enter» prompt — στέλνω Enter.")
                    session.write("\r")
                    answered_sig = sig
                    last_output_time = time.time()
                    continue

            # 4) IDLE prompt (το Claude περιμένει ΝΕΑ εντολή) + παρατεταμένη σιωπή.
            #    Αν βρισκόμαστε σε rate-limit wait -> ξαναστείλε το phase prompt
            #    αντί να κλείσεις (η φάση δεν έχει ολοκληρωθεί).
            #    Αλλιώς -> η φάση ολοκληρώθηκε, κλείσε ομαλά.
            elif state == "idle" and idle >= COMPLETION_IDLE:
                if rate_limit_waiting:
                    if now >= rate_limit_retry_at:
                        self.logger.log(
                            "  ⮕ Rate limit retry — ξαναστέλνω phase prompt..."
                        )
                        session.write(phase_prompt + "\r")
                        rate_limit_retry_at = now + RATE_LIMIT_RETRY_INTERVAL
                        rate_limit_waiting = False  # reset: αν χτυπήσει ξανά θα το ξαναπιάσει
                        last_output_time = time.time()
                    # else: δεν ήρθε η ώρα ακόμα, συνέχισε να περιμένεις
                else:
                    self.logger.log(
                        "  ⮕ Το Claude Code είναι idle (περιμένει νέα εντολή) — "
                        "η φάση ολοκληρώθηκε. Κλείσιμο συνεδρίας."
                    )
                    self._send_exit(session)
                    break

            # 5) «Κόλλημα» σε ΑΓΝΩΣΤΗ κατάσταση (state == working χωρίς ενεργό
            #    spinner/esc-to-interrupt) για >= MENU_STALL_TIMEOUT:
            #    (a) αριθμημένο μενού ΧΩΡΙΣ nav-hint -> αντιμετώπισέ το ως menu·
            #    (b) prompt που απαιτεί άνθρωπο (login/OAuth) -> ομαλό abort.
            if (
                state == "working"
                and idle >= MENU_STALL_TIMEOUT
                and sig != answered_sig
                and self._last_match(_WORKING_RE, norm) < 0
                and self._last_match(_WORKING_SPINNER_RE, norm) < 0
            ):
                if _MENU_OPTIONS_RE.search(norm) and "❯" in recent:
                    self.logger.log(
                        "  ⮕ Αριθμημένο μενού χωρίς nav-hint (stalled) — "
                        "ρωτάω το DeepSeek αντί να περιμένω hard-timeout."
                    )
                    answer = self._ask_deepseek_question(recent, task_context)
                    self.logger.log(f"  ⬅ Επιλογή DeepSeek: {answer!r}")
                    session.write(answer + "\r")
                    answered_sig = sig
                    last_output_time = time.time()
                    continue
                if any(p.search(norm) for p in AUTH_PROMPT_PATTERNS):
                    self.logger.log(
                        "  !! Prompt απαιτεί ανθρώπινη πιστοποίηση (login/OAuth) — "
                        "δεν λύνεται από DeepSeek. Ομαλό abort φάσης + checkpoint."
                    )
                    self._context_limit_hit = True
                    self._halt_reason = "requires human authentication"
                    error_detected = True
                    self._send_exit(session)
                    break

            # 5b) ΔΕΥΤΕΡΕΥΩΝ auth detector: keywords (login/authenticate/authoriz/
            #     token expired/401) στο tail, με ΜΙΚΡΟΤΕΡΟ stall (15s), ΑΝΕΞΑΡΤΗΤΑ
            #     από working-markers. Gated σε state=='working' (όχι idle/menu/
            #     question) + scrubbed tail, ώστε να μην χτυπά σε auth-κώδικα.
            if (
                state == "working"
                and idle >= AUTH_STALL_TIMEOUT
                and sig != answered_sig
                and any(
                    p.search(self._strip_code_and_quotes(norm[-300:]))
                    for p in AUTH_KEYWORD_PATTERNS
                )
            ):
                self.logger.log(
                    "  !! Δευτ. auth detector — keyword auth blocker σε stall "
                    f"({AUTH_STALL_TIMEOUT:.0f}s). Ομαλό abort φάσης + checkpoint."
                )
                self._context_limit_hit = True
                self._halt_reason = "requires human authentication"
                error_detected = True
                self._send_exit(session)
                break

            # 6) Απόλυτο όριο διάρκειας -> βίαιος τερματισμός.
            if now - phase_start > PHASE_HARD_TIMEOUT:
                self.logger.log("  !! Phase hard timeout — τερματισμός συνεδρίας.")
                error_detected = True
                session.terminate()
                break

        exit_code = session.wait(timeout=10.0)
        if session.is_alive():
            session.terminate()

        full_output = strip_ansi("".join(output_chunks))
        # Σε διαδραστικό κλείσιμο (/exit) ο κωδικός 0 ή None θεωρείται ομαλός.
        clean_exit = exit_code in (0, None)
        success = clean_exit and not error_detected
        self.logger.log(
            f"Η φάση ολοκληρώθηκε με exit_code={exit_code}, success={success}"
        )
        return success, full_output

    def _send_exit(self, session: PtySession) -> None:
        """Κλείνει ομαλά το interactive TUI (/exit· αλλιώς Ctrl-C, αλλιώς kill)."""
        session.write("/exit\r")
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if not session.is_alive():
                return
            session.read(timeout=0.5)  # καταναλώνει τυχόν υπόλοιπη έξοδο
        # Δεν έκλεισε με /exit -> δοκίμασε Ctrl-C (x2), μετά βίαιο terminate.
        session.write("\x03")
        session.write("\x03")
        time.sleep(1.0)
        if session.is_alive():
            session.terminate()

    # ------------------------------------------------------------------ #
    #  Εκτέλεση μιας φάσης με auto-retry
    # ------------------------------------------------------------------ #
    def run_phase_with_retry(
        self, phase: str, task_context: str
    ) -> tuple[bool, str]:
        """Τρέχει μια φάση με έως MAX_RETRIES προσπάθειες, με ανάλυση DeepSeek."""
        prompt = phase
        for attempt in range(1, MAX_RETRIES + 1):
            self.logger.log(f"--- Φάση, προσπάθεια {attempt}/{MAX_RETRIES} ---")
            success, output = self.run_phase(prompt, task_context)
            if success:
                return True, output

            # Όριο context/token -> ΟΧΙ retry· επιστρέφουμε για checkpoint.
            if self._context_limit_hit:
                self.logger.log("Όριο context/token — παράλειψη retry (checkpoint).")
                return False, output

            # Αποτυχία -> ζητάμε διορθωτική οδηγία από το DeepSeek.
            if attempt < MAX_RETRIES and self.deepseek is not None:
                self.logger.log("Αποτυχία φάσης. Ανάλυση σφάλματος από DeepSeek...")
                fix = self.deepseek.analyze_error(output, task_context)
                self.logger.log(f"Διορθωτική οδηγία: {fix}")
                # Νέο prompt = αρχική φάση + οδηγία διόρθωσης.
                prompt = (
                    f"{phase}\n\n"
                    f"Η προηγούμενη προσπάθεια απέτυχε. "
                    f"Διορθωτική οδηγία: {fix}"
                )
            else:
                self.logger.log("Εξαντλήθηκαν οι προσπάθειες ή λείπει DeepSeek.")

        return False, output

    # ------------------------------------------------------------------ #
    #  Εκτέλεση όλων των εργασιών
    # ------------------------------------------------------------------ #
    def run(
        self,
        start_task: int = 0,
        start_phase: int = 0,
        tasks_override: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Κύριος βρόχος: τρέχει τις εργασίες & φάσεις διαδοχικά.

        :param start_task:     Δείκτης εργασίας από όπου ξεκινάμε (resume).
        :param start_phase:    Δείκτης φάσης μέσα στην `start_task` (resume).
        :param tasks_override: Snapshot εργασιών (από checkpoint). Αν δοθεί,
                               ΧΡΗΣΙΜΟΠΟΙΕΙΤΑΙ ΑΥΤΟ αντί να ξαναδιαβαστεί το αρχείο,
                               ώστε το resume να είναι συνεπές ακόμη κι αν το
                               tasks file άλλαξε στο μεταξύ.
        """
        self.logger.log("=" * 60)
        self.logger.log("AI SUPERVISOR — Έναρξη συνεδρίας")
        if (start_task, start_phase) != (0, 0):
            self.logger.log(f"RESUME από εργασία #{start_task}, φάση #{start_phase}")
        self.logger.log("=" * 60)

        if tasks_override is not None:
            tasks = tasks_override
            self.logger.log(f"RESUME από checkpoint snapshot ({len(tasks)} εργασίες).")
        else:
            try:
                tasks = self.load_tasks()
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                self.logger.log(f"ΣΦΑΛΜΑ φόρτωσης tasks.json: {exc}")
                self._write_report()
                return
        self._tasks = tasks

        for ti in range(start_task, len(tasks)):
            sp = start_phase if ti == start_task else 0
            self._run_single_task(ti, tasks[ti], start_phase=sp)
            if self._context_limit_hit:
                self.logger.log(
                    "Όριο context/token — το checkpoint αποθηκεύτηκε. Σταματάω."
                )
                break
        else:
            # Ολοκληρώθηκαν ΟΛΕΣ οι εργασίες χωρίς όριο -> καθάρισε το checkpoint.
            if CHECKPOINT_FILE.exists():
                try:
                    CHECKPOINT_FILE.unlink()
                    self.logger.log("Όλες οι εργασίες ολοκληρώθηκαν — checkpoint διαγράφηκε.")
                except OSError:
                    pass

        self.logger.log("=" * 60)
        self.logger.log("AI SUPERVISOR — Τέλος συνεδρίας")
        self.logger.log("=" * 60)
        self._write_report()
        self.logger.close()

    def _run_single_task(
        self, task_index: int, task: dict[str, Any], start_phase: int = 0
    ) -> None:
        """Τρέχει τις φάσεις μιας εργασίας, ξεκινώντας από `start_phase`."""
        task_id = task.get("id", "?")
        name = task.get("name", "Χωρίς όνομα")
        phases = task.get("phases", [])
        constraints = task.get("constraints", "")

        self.logger.log(f"\n### ΕΡΓΑΣΙΑ {task_id}: {name}")
        self.logger.log(f"Περιορισμοί: {constraints}")

        # Το πλαίσιο (context) που δίνεται στο DeepSeek για κάθε απόφαση.
        task_context = (
            f"Εργασία: {name}\n"
            f"Περιορισμοί (constraints): {constraints}\n"
            f"Συνολικές φάσεις: {phases}"
        )

        task_result: dict[str, Any] = {
            "id": task_id,
            "name": name,
            "phases": [],
            "success": True,
        }

        for idx in range(start_phase, len(phases)):
            phase = phases[idx]
            self.logger.log(f"\n>> Φάση {idx + 1}/{len(phases)}: {phase}")
            # Ενσωμάτωση των περιορισμών στο prompt κάθε φάσης.
            phase_prompt = (
                f"{phase}\n\n"
                f"ΥΠΟΧΡΕΩΤΙΚΟΙ ΠΕΡΙΟΡΙΣΜΟΙ: {constraints}"
            )
            success, output = self.run_phase_with_retry(phase_prompt, task_context)

            task_result["phases"].append(
                {
                    "phase": phase,
                    "success": success,
                    "output_tail": output[-500:],
                }
            )

            # Όριο context/token -> αποθήκευσε checkpoint (resume από ΑΥΤΗ τη φάση).
            if self._context_limit_hit:
                self._save_checkpoint(task_index, idx)
                task_result["success"] = False
                self.report_entries.append(task_result)
                return

            if not success:
                task_result["success"] = False
                self.logger.log(
                    f"!! Η φάση {idx + 1} απέτυχε οριστικά. "
                    f"Διακοπή εργασίας {task_id}."
                )
                break

        self.report_entries.append(task_result)

    # ------------------------------------------------------------------ #
    #  Checkpoint (feature 2)
    # ------------------------------------------------------------------ #
    def _save_checkpoint(self, task_index: int, phase_index: int) -> None:
        """Γράφει το `checkpoint.json` με τη θέση resume + τις εργασίες/φάσεις
        που απομένουν. Το διακοπτόμενο phase ΞΑΝΑΤΡΕΧΕΙ στο resume (δεν
        ολοκληρώθηκε)."""
        tasks = self._tasks

        # Τι έχει ολοκληρωθεί (το αμέσως προηγούμενο phase).
        if phase_index > 0:
            t = tasks[task_index]
            last_completed: Optional[dict[str, Any]] = {
                "task_index": task_index,
                "task_id": t.get("id"),
                "phase_index": phase_index - 1,
            }
        elif task_index > 0:
            prev = tasks[task_index - 1]
            last_completed = {
                "task_index": task_index - 1,
                "task_id": prev.get("id"),
                "phase_index": len(prev.get("phases", [])) - 1,
            }
        else:
            last_completed = None  # τίποτα δεν ολοκληρώθηκε ακόμη

        # Τι απομένει (από τη θέση resume και μετά).
        remaining: list[dict[str, Any]] = []
        for ti in range(task_index, len(tasks)):
            t = tasks[ti]
            ph = t.get("phases", [])
            rem_ph = ph[phase_index:] if ti == task_index else ph
            remaining.append({"id": t.get("id"), "name": t.get("name"), "phases": rem_ph})

        checkpoint = {
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "reason": self._halt_reason,
            "tasks_file": self.tasks_file.name,
            "resume_task_index": task_index,
            "resume_phase_index": phase_index,
            "last_completed": last_completed,
            "remaining": remaining,
            "tasks": tasks,  # πλήρες snapshot για ακριβές resume
        }
        try:
            CHECKPOINT_FILE.write_text(
                json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.logger.log(f"✔ Checkpoint αποθηκεύτηκε: {CHECKPOINT_FILE.name} "
                            f"(resume: εργασία #{task_index}, φάση #{phase_index})")
        except OSError as exc:
            self.logger.log(f"ΣΦΑΛΜΑ εγγραφής checkpoint: {exc}")

    # ------------------------------------------------------------------ #
    #  Βοηθητικές μέθοδοι
    # ------------------------------------------------------------------ #
    def _normalize_screen(self, text: str) -> str:
        """Καθαρίζει τον TUI θόρυβο (box-drawing/spinner glyphs) και συμπτύσσει
        τα κενά, ώστε η ανίχνευση να γίνεται σε σταθερό κείμενο. Το interactive
        TUI κάνει redraw χαρακτήρα-χαρακτήρα, οπότε χωρίς αυτό λέξεις όπως
        «Do you want to proceed» έρχονται σπασμένες και δεν αντιστοιχίζονται."""
        clean = _TUI_NOISE_RE.sub(" ", text)
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _last_match(pattern: "re.Pattern[str]", text: str) -> int:
        """Θέση έναρξης της ΤΕΛΕΥΤΑΙΑΣ εμφάνισης ενός regex· -1 αν δεν υπάρχει.
        Χρησιμοποιείται για arbitration «ποιο frame είναι το πιο πρόσφατο»."""
        last = None
        for last in pattern.finditer(text):
            pass
        return last.start() if last is not None else -1

    def _extract_last_message(self, recent: str) -> str:
        """Εξάγει το κείμενο του ΤΕΛΕΥΤΑΙΟΥ μηνύματος του Claude (μετά το τελευταίο
        bullet «●»), κανονικοποιημένο και χωρίς το input box / spinner / idle-hint.

        Χρησιμοποιείται για να ξεχωρίσουμε μια διευκρινιστική ΕΡΩΤΗΣΗ (που ζητά
        free-text) από ένα μήνυμα ΟΛΟΚΛΗΡΩΣΗΣ — και τα δύο δείχνουν το ίδιο idle
        input box, οπότε η διάκριση γίνεται ΜΟΝΟ από το περιεχόμενο."""
        idx = recent.rfind("●")
        segment = recent[idx + 1:] if idx != -1 else recent
        norm = self._normalize_screen(segment)
        # Κόψε ό,τι ΔΕΝ είναι μέρος του μηνύματος (input box / spinner / hints).
        norm = re.sub(r"\??\s*for (?:shortcuts|agents).*$", "", norm, flags=re.I)
        norm = re.sub(r"\b\w+….*$", "", norm)            # spinner verb «Verb…»
        norm = re.sub(r"\(\d+s\b.*$", "", norm)           # spinner timer «(3s …»
        norm = re.sub(r"\bTip:.*$", "", norm, flags=re.I)
        norm = re.sub(r"\besc to interrupt.*$", "", norm, flags=re.I)
        return norm.strip()

    def _is_free_text_question(self, msg: str) -> bool:
        """True αν το (τελευταίο) μήνυμα του Claude είναι διευκρινιστική ερώτηση
        που απαιτεί ΕΛΕΥΘΕΡΟ ΚΕΙΜΕΝΟ. Εξαιρεί ρητά το idle-filler (Claude που
        απλώς περιμένει νέα εντολή), ώστε να μην αναβιώσει το παλιό loop."""
        if not msg:
            return False
        low = msg.lower()
        if any(f in low for f in FREE_TEXT_IDLE_FILLERS):
            return False
        if msg.rstrip().endswith("?"):
            return True
        return any(p.search(msg) for p in FREE_TEXT_REQUEST_PATTERNS)

    def _menu_position(self, norm: str) -> int:
        """Θέση του ΤΕΛΕΥΤΑΙΟΥ ΕΝΕΡΓΟΥ μενού/permission prompt· -1 αν δεν υπάρχει.

        «Ενεργό μενού» = είτε φραστικό prompt (do you want / trust / y-n / retry-
        skip-abort / overwrite-merge-skip), είτε αριθμημένο «1. … 2. …» που
        συνοδεύεται από nav-hint (Enter to select / ↑↓ to navigate / Esc to
        cancel). Το nav-hint αποτρέπει false-positive σε απλές αριθμημένες λίστες
        μέσα σε κανονική απάντηση του Claude."""
        pos = -1
        for pat in MENU_PHRASE_PATTERNS:
            pos = max(pos, self._last_match(pat, norm))
        # Αριθμημένο μενού — μετράει ΜΟΝΟ αν είναι ενεργό (υπάρχει nav-hint).
        if self._last_match(_MENU_NAV_RE, norm) >= 0:
            pos = max(pos, self._last_match(_MENU_OPTIONS_RE, norm))
        return pos

    def _classify_state(self, recent: str) -> str:
        """Ταξινομεί το ΠΙΟ ΠΡΟΣΦΑΤΟ frame του TUI σε 'menu' | 'question' |
        'idle' | 'working'.

        Το buffer περιέχει αλληλοκαλυπτόμενα frames (redraws), οπότε κρίνουμε με
        βάση το ποιο σημάδι εμφανίζεται ΤΕΛΕΥΤΑΙΟ στο κανονικοποιημένο κείμενο:
          * menu     -> ενεργό prompt που περιμένει ΕΠΙΛΟΓΗ (αριθμό/yes-no):
                        καλύπτει yes/no, MC, trust, conflict, error-decision,
                        completion-confirm. -> DeepSeek διαλέγει.
          * question -> idle input box ΑΛΛΑ το τελευταίο μήνυμα ζητά free-text.
          * idle     -> «? for shortcuts» = περιμένει νέα εντολή (φάση τέλος).
          * working  -> «esc to interrupt»/live spinner ή άγνωστο (περίμενε).
        """
        norm = self._normalize_screen(recent)

        menu_pos = self._menu_position(norm)
        idle_pos = self._last_match(_IDLE_RE, norm)
        work_pos = max(
            self._last_match(_WORKING_RE, norm),
            self._last_match(_WORKING_SPINNER_RE, norm),
        )

        winner = max(menu_pos, idle_pos, work_pos)
        if winner < 0:
            return "working"          # τίποτα γνωστό -> ασφαλές: περίμενε
        if winner == menu_pos:
            return "menu"
        if winner == idle_pos:
            # idle input box: completion Ή διευκρινιστική ερώτηση; κρίνε από το
            # περιεχόμενο του τελευταίου μηνύματος του Claude.
            if self._is_free_text_question(self._extract_last_message(recent)):
                return "question"
            return "idle"
        return "working"

    def _looks_like_error(self, line: str) -> bool:
        """Επιστρέφει True αν η γραμμή υποδηλώνει σφάλμα."""
        return any(p.search(line) for p in ERROR_PATTERNS)

    def _looks_like_context_limit(self, line: str) -> bool:
        """True αν η γραμμή υποδηλώνει όριο context/token (το Claude σταμάτησε)."""
        return any(p.search(line) for p in CONTEXT_LIMIT_PATTERNS)

    @staticmethod
    def _strip_code_and_quotes(text: str) -> str:
        """Αφαιρεί code blocks / inline code / quoted strings, ώστε η ανίχνευση
        ορίου να ΜΗΝ ενεργοποιείται από φράσεις μέσα σε κώδικα ή εισαγωγικά (π.χ.
        μια εργασία που απλώς ΑΝΑΦΕΡΕΙ «context limit» σε snippet ή σε quote)."""
        text = re.sub(r"```.*?```", " ", text, flags=re.S)   # fenced code blocks
        text = re.sub(r"`[^`]*`", " ", text)                  # inline code
        text = re.sub(r'"[^"]*"', " ", text)                  # double-quoted
        text = re.sub(r"'[^']*'", " ", text)                  # single-quoted
        return text

    def _detect_limit_or_compaction(self, text: str) -> Optional[str]:
        """Επιστρέφει 'context-limit' ή 'compaction' αν το κείμενο (αφού
        αφαιρεθούν code/quotes) υποδηλώνει αντίστοιχα όριο context/token ή
        auto-compaction· αλλιώς None.

        Ελέγχει ΔΥΟ εκδοχές: (a) το κανονικό κείμενο και (b) μια **despaced**
        εκδοχή (όλα τα κενά αφαιρεμένα). Το (b) πιάνει φράσεις που το TUI κάνει
        render σπασμένες ΜΕΣΑ σε λέξη («cont ext lim it» -> «contextlimit») —
        τα patterns έχουν `\\s*` οπότε ταιριάζουν και χωρίς κενά."""
        scrubbed = self._strip_code_and_quotes(text)
        for variant in (scrubbed, re.sub(r"\s+", "", scrubbed)):
            if any(p.search(variant) for p in CONTEXT_LIMIT_PATTERNS):
                return "context-limit"
            if any(p.search(variant) for p in COMPACTION_PATTERNS):
                return "compaction"
        return None

    def _menu_fallback(self, question: str) -> str:
        """Ασφαλές fallback όταν το DeepSeek δεν είναι διαθέσιμο/αποτυγχάνει:
        '1' αν υπάρχει αριθμημένο μενού (η '1' = συνήθως proceed), αλλιώς 'yes'."""
        return "1" if _MENU_OPTIONS_RE.search(self._normalize_screen(question)) else "yes"

    def _ask_deepseek_question(self, question: str, task_context: str) -> str:
        """Ζητά από το DeepSeek απάντηση σε menu/permission prompt. Σε
        αποτυχία/dry-run -> menu-aware fallback ('1' για αριθμημένο, αλλιώς 'yes')."""
        fallback = self._menu_fallback(question)
        if self.deepseek is None:
            return fallback  # dry-run
        try:
            return self.deepseek.answer_question(question, task_context)
        except Exception as exc:  # noqa: BLE001  (θέλουμε resilience εδώ)
            self.logger.log(f"Σφάλμα κλήσης DeepSeek: {exc}. Fallback -> {fallback!r}")
            return fallback

    def _compose_free_text(self, question: str, task_context: str) -> str:
        """Συνθέτει πλήρη free-text απάντηση μέσω DeepSeek σε διευκρ. ερώτηση."""
        if self.deepseek is None:
            return "Proceed with the task exactly as originally specified."
        try:
            return self.deepseek.compose_free_text(question, task_context)
        except Exception as exc:  # noqa: BLE001  (θέλουμε resilience εδώ)
            self.logger.log(f"Σφάλμα DeepSeek (free-text): {exc}. Fallback.")
            return "Proceed with the task exactly as originally specified."

    # ------------------------------------------------------------------ #
    #  Τελική αναφορά (Markdown)
    # ------------------------------------------------------------------ #
    def _write_report(self) -> None:
        """Δημιουργεί το report_{timestamp}.md με σύνοψη της συνεδρίας."""
        lines: list[str] = [
            f"# Αναφορά Συνεδρίας AI Supervisor",
            "",
            f"**Χρονοσφραγίδα:** {self.timestamp}",
            f"**Αρχείο εργασιών:** `{self.tasks_file.name}`",
            f"**Σύνολο εργασιών:** {len(self.report_entries)}",
            "",
            "---",
            "",
        ]

        total_ok = sum(1 for e in self.report_entries if e["success"])
        lines.append(f"## Σύνοψη: {total_ok}/{len(self.report_entries)} επιτυχείς")
        lines.append("")

        for entry in self.report_entries:
            status = "✅ ΕΠΙΤΥΧΙΑ" if entry["success"] else "❌ ΑΠΟΤΥΧΙΑ"
            lines.append(f"### Εργασία {entry['id']}: {entry['name']} — {status}")
            lines.append("")
            for ph in entry["phases"]:
                ph_status = "✅" if ph["success"] else "❌"
                lines.append(f"- {ph_status} **Φάση:** {ph['phase']}")
                tail = ph["output_tail"].strip()
                if tail:
                    lines.append("  ```")
                    for out_line in tail.splitlines():
                        lines.append(f"  {out_line}")
                    lines.append("  ```")
            lines.append("")

        report_text = "\n".join(lines)
        with open(self.report_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)
        self.logger.log(f"Η αναφορά γράφτηκε: {self.report_path}")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Ανάλυση ορισμάτων γραμμής εντολών."""
    parser = argparse.ArgumentParser(
        description="AI Supervisor — αυτόματη εκτέλεση Claude Code με DeepSeek."
    )
    # Feature 1: λέξη-έναυσμα -> `python supervisor.py DeepSeek`. Προαιρετική.
    parser.add_argument(
        "trigger",
        nargs="?",
        default=None,
        help=f"Λέξη-έναυσμα εκκίνησης (π.χ. {TRIGGER_WORD}).",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=DEFAULT_TASKS_FILE,
        help="Διαδρομή προς το αρχείο tasks.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Δοκιμαστική εκτέλεση χωρίς κλήση Claude Code / DeepSeek.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Αγνόησε τυχόν checkpoint.json και ξεκίνα από την αρχή.",
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Αυτόματο resume από checkpoint χωρίς ερώτηση (χρησιμοποιείται στο self-restart).",
    )
    return parser.parse_args(argv)


def _ask_resume(checkpoint: dict[str, Any], auto: bool = False) -> bool:
    """Ρωτά τον χρήστη αν θα κάνει resume από checkpoint ή θα ξεκινήσει από την
    αρχή. Επιστρέφει True για resume. Σε auto=True ή μη-διαδραστικό stdin -> default resume."""
    saved = checkpoint.get("saved_at", "?")
    rt = checkpoint.get("resume_task_index", 0)
    rp = checkpoint.get("resume_phase_index", 0)
    n_remaining = sum(len(t.get("phases", [])) for t in checkpoint.get("remaining", []))
    print("-" * 60)
    print(f"Found checkpoint.json (saved {saved}).")
    print(f"  Reason : {checkpoint.get('reason', '?')}")
    print(f"  Resume : task #{rt}, phase #{rp}  ({n_remaining} phase(s) remaining)")
    print("-" * 60)
    if auto:
        print("(--auto-resume) -> αυτόματο RESUME χωρίς ερώτηση.")
        return True
    while True:
        try:
            ans = input("Resume from checkpoint or start fresh? [r/f]: ").strip().lower()
        except EOFError:
            print("(non-interactive stdin) -> defaulting to RESUME")
            return True
        if ans in ("", "r", "resume", "y", "yes"):
            return True
        if ans in ("f", "fresh", "n", "no"):
            return False
        print("Please type 'r' (resume) or 'f' (fresh).")


def main() -> None:
    """Σημείο εισόδου."""
    args = parse_args()

    # Feature 1: αν δόθηκε λέξη-έναυσμα, απλώς το επιβεβαιώνουμε (δεν αλλάζει ροή).
    if args.trigger and args.trigger.lower() != TRIGGER_WORD.lower():
        print(f"(Σημείωση: έναυσμα '{args.trigger}' — αναμενόταν '{TRIGGER_WORD}'· συνεχίζω.)")

    # Feature 2: αν υπάρχει checkpoint, ρώτα resume ή fresh (εκτός dry-run/--fresh).
    start_task, start_phase = 0, 0
    tasks_file = args.tasks
    tasks_override: Optional[list[dict[str, Any]]] = None
    if CHECKPOINT_FILE.exists() and not args.dry_run:
        if args.fresh:
            CHECKPOINT_FILE.unlink()
            print("--fresh: το checkpoint.json διαγράφηκε· ξεκινώ από την αρχή.")
        else:
            try:
                checkpoint = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Δεν διαβάστηκε το checkpoint ({exc}) — ξεκινώ από την αρχή.")
                checkpoint = None
            if checkpoint and _ask_resume(checkpoint, auto=args.auto_resume):
                start_task = checkpoint.get("resume_task_index", 0)
                start_phase = checkpoint.get("resume_phase_index", 0)
                # Χρησιμοποίησε το snapshot εργασιών του checkpoint (συνεπές resume
                # ακόμη κι αν το tasks file άλλαξε)· fallback στο αρχείο.
                tasks_override = checkpoint.get("tasks")
                cp_file = checkpoint.get("tasks_file")
                if cp_file:
                    tasks_file = BASE_DIR / cp_file
            else:
                CHECKPOINT_FILE.unlink(missing_ok=True)
                print("Ξεκινώ από την αρχή (το checkpoint διαγράφηκε).")

    supervisor = Supervisor(tasks_file=tasks_file, dry_run=args.dry_run)
    supervisor.run(
        start_task=start_task, start_phase=start_phase, tasks_override=tasks_override
    )

    # Self-restart: αν χτυπήθηκε context/token limit και υπάρχει checkpoint,
    # επανεκκίνησε αυτόματα με --auto-resume ώστε να μη χρειαστεί ανθρώπινη παρέμβαση.
    if supervisor._context_limit_hit and CHECKPOINT_FILE.exists() and not args.dry_run:
        print("-" * 60)
        print("Auto-restarting supervisor to resume from checkpoint...")
        print("-" * 60)
        time.sleep(2)
        new_argv = [sys.executable, str(BASE_DIR / "supervisor.py")]
        # Διατήρησε τα αρχικά ορίσματα (trigger, --tasks κ.λπ.) + πρόσθεσε --auto-resume.
        for arg in sys.argv[1:]:
            if arg != "--auto-resume":
                new_argv.append(arg)
        new_argv.append("--auto-resume")
        subprocess.run(new_argv, cwd=str(BASE_DIR))


if __name__ == "__main__":
    main()
