"""
deepseek_client.py
------------------
Πελάτης (client) για το DeepSeek API.

Το DeepSeek προσφέρει συμβατό API με το OpenAI, οπότε χρησιμοποιούμε
το επίσημο πακέτο `openai` αλλάζοντας μόνο το base_url και το model.

Endpoint : https://api.deepseek.com
Model    : deepseek-chat
"""

from __future__ import annotations

import os
from typing import Optional

# --------------------------------------------------------------------------- #
#  DEEPSEEK PROMPT RULES (κανόνες δομής απάντησης — ορισμένοι από τον χρήστη)
# --------------------------------------------------------------------------- #

#: Πρόθεμα που ΠΡΕΠΕΙ να ξεκινά κάθε task/οδηγία προς το Claude: του δίνει χώρο
#: να σχεδιάσει πριν υλοποιήσει.
_PLAN_PREFIX = "Think and plan first, then implement."

#: Κανόνες για ΟΔΗΓΙΕΣ/TASKS που στέλνει το DeepSeek στο Claude
#: (compose_free_text, analyze_error).
_TASK_RULES = (
    "RESPONSE RULES — follow ALL of them:\n"
    "- Always respond in ENGLISH only (whatever language the task/question uses).\n"
    f'- Begin your response with EXACTLY this sentence: "{_PLAN_PREFIX}"\n'
    "- Keep it short and simple: 2-3 sentences MAX. Never over-explain or add "
    "unnecessary details.\n"
    "- Give a clear, MINIMAL direction. Do NOT micromanage — give Claude space to "
    "form its own plan and trust its judgment on implementation details.\n"
    "- NEVER include code snippets.\n"
    "- Output ONLY the text to type into Claude: no preamble, no quotes, no markdown."
)

#: Κανόνες για ΑΠΑΝΤΗΣΕΙΣ ΕΠΙΛΟΓΗΣ (μενού / yes-no) — answer_question.
_CHOICE_RULES = (
    "RESPONSE RULES: Always respond in ENGLISH only. Output ONLY the choice itself "
    "— the option number (e.g. '1') or 'yes'/'no'. Nothing else: no explanation, "
    "no code, no quotes, no extra words."
)


class DeepSeekClient:
    """Λεπτό περιτύλιγμα (wrapper) γύρω από το OpenAI SDK για το DeepSeek."""

    #: Σταθερές ρυθμίσεις του DeepSeek
    BASE_URL: str = "https://api.deepseek.com"
    MODEL: str = "deepseek-chat"

    def __init__(self, api_key: Optional[str] = None) -> None:
        """
        Αρχικοποίηση του client.

        :param api_key: Το κλειδί DEEPSEEK_API_KEY. Αν δεν δοθεί,
                        διαβάζεται από τις μεταβλητές περιβάλλοντος.
        """
        key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError(
                "Δεν βρέθηκε DEEPSEEK_API_KEY. "
                "Όρισέ το στο .env ή πέρασέ το ως όρισμα."
            )

        # Lazy import: το πακέτο openai φορτώνεται μόνο όταν όντως
        # δημιουργηθεί client, ώστε το --dry-run να τρέχει χωρίς εξαρτήσεις.
        from openai import OpenAI

        # Χρήση του OpenAI SDK με αλλαγμένο endpoint -> DeepSeek
        self._client = OpenAI(api_key=key, base_url=self.BASE_URL)

    # ------------------------------------------------------------------ #
    #  Δημόσιες μέθοδοι
    # ------------------------------------------------------------------ #
    def ask(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """
        Στέλνει ένα ερώτημα στο DeepSeek και επιστρέφει την καθαρή απάντηση.

        :param prompt:      Το μήνυμα του χρήστη (user message).
        :param system:      Προαιρετικό system prompt (ρόλος/οδηγίες).
        :param temperature: Βαθμός «δημιουργικότητας» (χαμηλό = ντετερμινιστικό).
        :param max_tokens:  Μέγιστο μήκος απάντησης.
        :return:            Το κείμενο της απάντησης (string).
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self.MODEL,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        content = response.choices[0].message.content
        return (content or "").strip()

    def answer_question(self, question: str, task_context: str) -> str:
        """
        Ειδική μέθοδος: απαντά σε ερώτηση που έθεσε το Claude Code.

        Το DeepSeek παίζει τον ρόλο του «επόπτη» (supervisor) που αποφασίζει
        αντί για τον άνθρωπο, με βάση το πλαίσιο (context) της εργασίας.

        :param question:     Η ερώτηση/επιβεβαίωση που εμφάνισε το Claude Code.
        :param task_context: Περιγραφή της τρέχουσας εργασίας & περιορισμών.
        :return:             Σύντομη, σαφής απάντηση προς το Claude Code stdin.
        """
        system = (
            "Είσαι ένας έμπειρος Senior Software Engineer που εποπτεύει "
            "μια αυτοματοποιημένη ΔΙΑΔΡΑΣΤΙΚΗ συνεδρία του Claude Code σε "
            "ψευδο-τερματικό. Το Claude Code εμφάνισε ένα prompt που περιμένει "
            "ΕΠΙΛΟΓΗ. Διάβασε ΟΛΟΚΛΗΡΟ το πλαίσιο (τρέχουσα εργασία, φάση, "
            "περιορισμούς) και ΟΛΕΣ τις διαθέσιμες επιλογές, και απάντησε "
            "ΣΥΝΤΟΜΑ & ΑΠΟΦΑΣΙΣΤΙΚΑ σαν τον άνθρωπο-χειριστή.\n"
            "ΚΑΝΟΝΕΣ ΑΝΑ ΤΥΠΟ:\n"
            "- Αριθμημένο μενού (1./2./3.… όσες επιλογές): διάβασε ΚΑΘΕ επιλογή "
            "και απάντησε ΜΟΝΟ με τον αριθμό αυτής που προωθεί την εργασία "
            "σεβόμενος τους περιορισμούς (συνήθως '1' = Yes/προχώρα).\n"
            "- yes/no: απάντησε 'yes' εκτός αν παραβιάζονται οι περιορισμοί.\n"
            "- Έγκριση εργαλείου / trust folder: ενέκρινε (η επιλογή Yes/proceed).\n"
            "- Σφάλμα (retry/skip/abort): προτίμησε 'retry' (ή τη διόρθωση)· "
            "διάλεξε 'skip' μόνο αν το βήμα είναι προαιρετικό· 'abort' μόνο αν "
            "είναι μη-ανακτήσιμο ή παραβιάζει περιορισμό.\n"
            "- Σύγκρουση αρχείου (overwrite/merge/skip): αν η εργασία ΖΗΤΑ "
            "δημιουργία/ενημέρωση αυτού του αρχείου -> overwrite· αλλιώς η πιο "
            "ασφαλής (skip/keep) ώστε να μη χαθεί δουλειά.\n"
            "- Επιβεβαίωση ολοκλήρωσης φάσης: 'yes' αν η εργασία έγινε.\n"
            + _CHOICE_RULES
        )
        prompt = (
            f"### Πλαίσιο εργασίας\n{task_context}\n\n"
            f"### Ερώτηση από το Claude Code\n{question}\n\n"
            f"### Η απάντησή σου (μόνο το κείμενο για το stdin):"
        )
        return self.ask(prompt, system=system, temperature=0.0, max_tokens=256)

    def compose_free_text(self, question: str, task_context: str) -> str:
        """Συνθέτει ΠΛΗΡΗ απάντηση ελεύθερου κειμένου σε διευκρινιστική ερώτηση.

        Σε αντίθεση με το `answer_question` (που δίνει αριθμό ή yes/no για
        permission prompts), εδώ το Claude Code ΖΗΤΑ free-text — π.χ. «ποια
        βιβλιοθήκη να χρησιμοποιήσω;», «τι όνομα να δώσω;». Ο επόπτης συνθέτει
        μια ΠΛΗΡΗ, εκτελέσιμη οδηγία βασισμένη ΑΥΣΤΗΡΑ στο πλαίσιο εργασίας και
        τους περιορισμούς, ώστε το Claude να συνεχίσει χωρίς άνθρωπο.

        :param question:     Η διευκρινιστική ερώτηση του Claude Code.
        :param task_context: Περιγραφή της τρέχουσας εργασίας & περιορισμών.
        :return:             Πλήρες κείμενο-οδηγία προς το Claude (stdin).
        """
        system = (
            "You supervise an automated Claude Code session. Claude asked a "
            "clarifying question that needs a FREE-TEXT answer (not yes/no, not a "
            "number). Decide based STRICTLY on the task context and constraints, "
            "picking the most conservative option that respects them.\n"
            + _TASK_RULES
        )
        prompt = (
            f"### Πλαίσιο εργασίας & περιορισμοί\n{task_context}\n\n"
            f"### Διευκρινιστική ερώτηση του Claude Code\n{question}\n\n"
            f"### Η πλήρης απάντησή σου (μόνο το κείμενο για το Claude):"
        )
        return self.ask(prompt, system=system, temperature=0.2, max_tokens=512)

    def analyze_error(self, error_output: str, task_context: str) -> str:
        """
        Αναλύει ένα σφάλμα (error) και προτείνει διορθωτική οδηγία.

        Χρησιμοποιείται από τον μηχανισμό auto-retry του supervisor.

        :param error_output: Το stderr/stdout που περιέχει το σφάλμα.
        :param task_context: Περιγραφή της τρέχουσας εργασίας & περιορισμών.
        :return:             Διορθωτική οδηγία (prompt) προς το Claude Code.
        """
        system = (
            "You are a debugging expert supervising an automated Claude Code "
            "session that failed. Analyze the error and give a corrective "
            "instruction that lets Claude fix the problem and continue.\n"
            + _TASK_RULES
        )
        prompt = (
            f"### Πλαίσιο εργασίας\n{task_context}\n\n"
            f"### Έξοδος σφάλματος\n{error_output[-4000:]}\n\n"
            f"### Διορθωτική οδηγία προς το Claude Code:"
        )
        return self.ask(prompt, system=system, temperature=0.1, max_tokens=512)
