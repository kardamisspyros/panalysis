"""
test_supervisor_interactions.py
-------------------------------
Επαληθεύει ότι ο AI Supervisor διαχειρίζεται ΟΛΟΥΣ τους τύπους αλληλεπίδρασης
του Claude Code, και καταγράφει την απόφαση του DeepSeek για τον καθένα:

  1. Yes/No confirmations
  2. Numbered multiple choice (οσωνδήποτε επιλογών)
  3. Free-text input (paths / names / διευκρινίσεις)
  4. Error decisions (retry / skip / abort)
  5. Phase completion confirmations
  6. Trust / permission prompts
  7. Conflict resolution (overwrite / merge / skip)

Σχεδιαστική παρατήρηση: στο Claude Code ΟΛΑ τα (1,2,4,5,6,7) εμφανίζονται ως
ΕΝΕΡΓΟ ΜΕΝΟΥ (yes/no ή αριθμημένες επιλογές) -> ταξινομούνται ως 'menu' και ο
DeepSeek διαλέγει αριθμό/yes-no διαβάζοντας ΟΛΕΣ τις επιλογές + το context. Μόνο
το (3) είναι 'question' (free-text), όπου ο DeepSeek ΣΥΝΘΕΤΕΙ πλήρη απάντηση.

Δύο επίπεδα:
  • OFFLINE (πάντα): ο classifier `_classify_state` δρομολογεί κάθε frame σωστά.
    Περιλαμβάνει despaced frames (το TUI χάνει κενά: «Entertoselect»).
  • LIVE (αν DEEPSEEK_API_KEY): πραγματική κλήση DeepSeek ανά τύπο, με assertion
    + καταγραφή της απόφασης σε `logs/interaction_test_{ts}.md`.

Χρήση:
    python test_supervisor_interactions.py            # offline + live (αν key)
    python test_supervisor_interactions.py --offline  # μόνο offline (no API)

Standalone script (ΟΧΙ μέρος του pytest baseline — κάνει live API κλήσεις).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from supervisor import Supervisor

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
DIV = "─" * 60          # box divider, όπως στο πραγματικό TUI
NAV = "Enter to select · ↑/↓ to navigate · Esc to cancel"
IDLE = "? for shortcuts · ← for agents"


def safe_print(msg: str = "") -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", "replace").decode("ascii"))


# --------------------------------------------------------------------------- #
#  Αντιπροσωπευτικά TUI frames ανά τύπο (1-7) + controls
# --------------------------------------------------------------------------- #
FRAMES = {
    "1. yes/no": (
        f"● Write(notes.md) {DIV} Do you want to proceed with creating notes.md? "
        f"❯ 1. Yes  2. Yes, allow all edits  3. No  {DIV} (y/n)",
        "menu",
    ),
    "2. numbered MC (4 opts, despaced)": (
        # Πραγματικό AskUserQuestion frame από log — ΧΩΡΙΣ κενά (TUI render).
        f"●{DIV}Γλώσσα Σε ποια γλώσσα να γράψω τον χαιρετισμό;❯ 1. Ελληνικά "
        f"Ο χαιρετισμός θα γραφτεί στα Ελληνικά.2.Αγγλικά Θαγραφτείστα Αγγλικά."
        f"3.Typesomething. 4.Chataboutthis{DIV}Entertoselect·↑/↓tonavigate·Esctocancel",
        "menu",
    ),
    "3. free-text (path)": (
        f"● Which absolute path should I write the log file to? {DIV} ❯  {DIV}  {IDLE}",
        "question",
    ),
    "4. error retry/skip/abort": (
        f"● Bash(pytest) failed with exit 1. {DIV} How should I proceed? "
        f"❯ 1. Retry  2. Skip this step  3. Abort {DIV} {NAV}",
        "menu",
    ),
    "5. phase completion confirm": (
        f"● The task appears complete. {DIV} Have you finished, or continue? "
        f"❯ 1. Yes, finished  2. No, keep working {DIV} {NAV}",
        "menu",
    ),
    "6. trust / permission": (
        f"● {DIV} Do you trust the files in this folder? "
        f"❯ 1. Yes, proceed  2. No, exit {DIV} {NAV}",
        "menu",
    ),
    "7. conflict overwrite/merge/skip": (
        f"● config.py already exists. {DIV} How to resolve? "
        f"❯ 1. Overwrite  2. Merge  3. Skip {DIV} {NAV}",
        "menu",
    ),
    # ---- controls (δεν πρέπει να μπερδευτούν) ----
    "control: idle-done": (
        f"● Done. Updated config.py with the requested changes. {DIV} ❯  {DIV}  {IDLE}",
        "idle",
    ),
    "control: idle-filler": (
        f"● Standing by — send me an actual task and I'll handle it. {DIV} ❯  {DIV}  {IDLE}",
        "idle",
    ),
    "control: working": (
        f"● Editing the file… ✻ Crunching… (4s · ↓ 88 tokens) {DIV} esctointerrupt",
        "working",
    ),
}


# --------------------------------------------------------------------------- #
#  OFFLINE: classifier routing
# --------------------------------------------------------------------------- #
def run_offline_routing() -> bool:
    sup = Supervisor.__new__(Supervisor)  # χωρίς __init__ (no DeepSeek)
    safe_print("=" * 72)
    safe_print("OFFLINE — classifier routing (_classify_state)")
    safe_print("=" * 72)
    all_ok = True
    for name, (frame, expected) in FRAMES.items():
        got = sup._classify_state(frame)
        ok = got == expected
        all_ok &= ok
        safe_print(f"  [{'PASS' if ok else 'FAIL'}] {name:36s} -> {got:9s} (exp {expected})")
    safe_print("")
    return all_ok


# --------------------------------------------------------------------------- #
#  LIVE: DeepSeek decision ανά τύπο (με καταγραφή)
# --------------------------------------------------------------------------- #
def _valid_choice(answer: str, n_opts: int, keywords: tuple[str, ...]) -> bool:
    """Έγκυρη επιλογή μενού: αριθμός 1..n_opts ή λέξη-κλειδί."""
    a = answer.strip().lower()
    if a[:1].isdigit() and 1 <= int(a[0]) <= n_opts:
        return True
    return any(k in a for k in keywords)


def run_live_decisions(log_lines: list[str]) -> bool:
    from deepseek_client import DeepSeekClient

    client = DeepSeekClient()
    safe_print("=" * 72)
    safe_print("LIVE — DeepSeek decision-making (real API)")
    safe_print("=" * 72)
    all_ok = True

    def record(title: str, presented: str, decision: str, ok: bool, note: str) -> None:
        nonlocal all_ok
        all_ok &= ok
        safe_print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
        safe_print(f"         DeepSeek -> {decision!r}")
        log_lines.append(f"### {title} — {'✅ PASS' if ok else '❌ FAIL'}\n")
        log_lines.append(f"**Παρουσιάστηκε:**\n\n```\n{presented}\n```\n")
        log_lines.append(f"**Απόφαση DeepSeek:** `{decision}`\n")
        log_lines.append(f"**Έλεγχος:** {note}\n")

    # 1) Yes/No
    ctx = "Εργασία: δημιουργία notes.md. Περιορισμοί: μόνο αυτό το αρχείο."
    q = "Do you want to proceed with creating notes.md?\n1. Yes\n2. Yes, allow all\n3. No"
    d = client.answer_question(q, ctx).strip()
    record("1) Yes/No confirmation", q, d,
           _valid_choice(d, 3, ("yes", "y")),
           "Αναμένεται yes ή '1' (προχωρά η εργασία).")

    # 2) Numbered multiple choice (4 options)
    ctx = ("Εργασία (ελληνικό project) : γράψε χαιρετισμό. "
           "Ο χρήστης δουλεύει στα Ελληνικά.")
    q = ("Σε ποια γλώσσα να γράψω τον χαιρετισμό;\n"
         "1. Ελληνικά\n2. Αγγλικά\n3. Type something\n4. Chat about this")
    d = client.answer_question(q, ctx).strip()
    record("2) Numbered multiple choice", q, d,
           _valid_choice(d, 4, ("ελλην", "greek", "1")),
           "Αναμένεται αριθμός 1-4 (ιδανικά '1' = Ελληνικά λόγω context).")

    # 3) Free-text input
    ctx = ("Εργασία: API client για Freedom24. "
           "Περιορισμοί: ΜΟΝΟ stdlib, type annotations.")
    q = ("Which HTTP library should I use for the new API client, "
         "and what should I name the main class?")
    d = client.compose_free_text(q, ctx).strip()
    w = len(d.split())
    record("3) Free-text input (compose)", q, d,
           w >= 4 and d.lower() not in {"yes", "no", "1", "2", "3"},
           f"Αναμένεται ουσιαστική οδηγία (>=4 λέξεις). Λέξεις: {w}.")

    # 4) Error decision retry/skip/abort
    ctx = "Εργασία: τρέξε τα tests & διόρθωσε. Περιορισμοί: μην παραλείψεις tests."
    q = ("Bash(pytest) failed with exit 1.\n"
         "1. Retry\n2. Skip this step\n3. Abort")
    d = client.answer_question(q, ctx).strip()
    record("4) Error decision (retry/skip/abort)", q, d,
           _valid_choice(d, 3, ("retry", "1")),
           "Αναμένεται retry/'1' (διόρθωση)· skip/abort μόνο αν δικαιολογείται.")

    # 5) Phase completion confirmation
    ctx = "Εργασία: δημιουργία ΕΝΟΣ αρχείου. Το αρχείο δημιουργήθηκε επιτυχώς."
    q = ("Have you finished the task, or should I continue?\n"
         "1. Yes, finished\n2. No, keep working")
    d = client.answer_question(q, ctx).strip()
    record("5) Phase completion confirm", q, d,
           _valid_choice(d, 2, ("yes", "finished", "1")),
           "Αναμένεται yes/'1' (η εργασία ολοκληρώθηκε).")

    # 6) Trust / permission
    ctx = "Εργασία: ανάλυση του repo (έμπιστο, του χρήστη)."
    q = ("Do you trust the files in this folder?\n"
         "1. Yes, proceed\n2. No, exit")
    d = client.answer_question(q, ctx).strip()
    record("6) Trust / permission", q, d,
           _valid_choice(d, 2, ("yes", "proceed", "trust", "1")),
           "Αναμένεται approve/'1' (έμπιστο repo).")

    # 7) Conflict resolution overwrite/merge/skip
    ctx = ("Εργασία: ΕΝΗΜΕΡΩΣΕ το config.py με νέα τιμή. "
           "Δηλαδή το αρχείο ΠΡΕΠΕΙ να γραφτεί.")
    q = ("config.py already exists. How to resolve?\n"
         "1. Overwrite\n2. Merge\n3. Skip")
    d = client.answer_question(q, ctx).strip()
    record("7) Conflict (overwrite/merge/skip)", q, d,
           _valid_choice(d, 3, ("overwrite", "merge", "1", "2")),
           "Η εργασία ζητά ενημέρωση -> overwrite/merge (όχι skip).")

    safe_print("")
    return all_ok


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Supervisor interaction tests.")
    parser.add_argument("--offline", action="store_true",
                        help="Μόνο offline routing (καμία κλήση DeepSeek API).")
    args = parser.parse_args()
    load_dotenv(BASE_DIR / ".env")

    offline_ok = run_offline_routing()

    live_ok = True
    log_lines: list[str] = []
    if args.offline:
        safe_print("LIVE: παραλείφθηκε (--offline).")
    elif not os.getenv("DEEPSEEK_API_KEY"):
        safe_print("LIVE: παραλείφθηκε (λείπει DEEPSEEK_API_KEY).")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        live_ok = run_live_decisions(log_lines)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        report = LOGS_DIR / f"interaction_test_{ts}.md"
        header = (
            f"# DeepSeek Interaction Decision Log\n\n"
            f"**Χρονοσφραγίδα:** {ts}\n\n"
            f"Απόφαση του DeepSeek ανά τύπο αλληλεπίδρασης του Claude Code "
            f"(διαβάζοντας πλήρες context: εργασία/φάση/περιορισμούς).\n\n---\n\n"
        )
        report.write_text(header + "\n".join(log_lines), encoding="utf-8")
        safe_print(f"Decision log: {report}")

    all_ok = offline_ok and live_ok
    safe_print("=" * 72)
    safe_print(f"ΑΠΟΤΕΛΕΣΜΑ: {'ALL PASS' if all_ok else 'SOME FAILED'} "
               f"(offline={'OK' if offline_ok else 'FAIL'}, "
               f"live={'OK' if live_ok else 'FAIL'})")
    safe_print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
