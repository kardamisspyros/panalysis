# AI Supervisor 🤖

Αυτόματος **επόπτης (supervisor)** που τρέχει το **Claude Code** χωρίς ανθρώπινη
παρέμβαση. Όταν το Claude Code κάνει ερώτηση ή ζητά επιβεβαίωση, ο επόπτης
ρωτά το **DeepSeek** και απαντά αυτόματα. Σε περίπτωση σφάλματος, κάνει
αυτόματη επανάληψη (auto-retry) έως 3 φορές με ανάλυση από το DeepSeek.

---

## 📁 Δομή

```
supervisor/
├── supervisor.py       # Κύριος ορχηστρωτής
├── deepseek_client.py  # Πελάτης DeepSeek API (OpenAI-compatible)
├── tasks.json          # Πρότυπο εργασιών
├── requirements.txt    # Εξαρτήσεις
├── .env.example        # Πρότυπο για τα κλειδιά API
├── README.md           # Αυτό το αρχείο
└── logs/               # session_{timestamp}.log & report_{timestamp}.md
```

---

## ⚙️ Πώς δουλεύει

1. Διαβάζει τις εργασίες από το `tasks.json`.
2. Για κάθε εργασία, εκτελεί τις **φάσεις (phases)** διαδοχικά μέσω
   υποδιεργασίας Claude Code (`claude --yes ...`).
3. Παρακολουθεί **σε πραγματικό χρόνο** το `stdout` του Claude Code.
4. Όταν ανιχνεύσει **ερώτηση/επιβεβαίωση**, στέλνει το ερώτημα μαζί με το
   πλαίσιο (context) της εργασίας στο **DeepSeek** και γράφει την απάντηση
   πίσω στο `stdin` του Claude Code.
5. Αν εμφανιστεί **σφάλμα**, ζητά διορθωτική οδηγία από το DeepSeek και
   ξανατρέχει τη φάση (έως `MAX_RETRIES = 3`).
6. Καταγράφει τα πάντα σε **UTF-8** και παράγει **τελική αναφορά** Markdown.

---

## 🚀 Εγκατάσταση

Απαιτείται **Python 3.10+**.

```bash
cd supervisor
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

Επίσης πρέπει να έχεις εγκατεστημένο το **Claude Code CLI** (`claude`) και
να είναι διαθέσιμο στο `PATH`.

---

## 🔑 Ρύθμιση κλειδιών

Αντίγραψε το `.env.example` σε `.env` και συμπλήρωσε το κλειδί:

```env
DEEPSEEK_API_KEY=sk-...
```

> Δεν χρειάζεται `ANTHROPIC_API_KEY`. Το Claude Code τρέχει ως υποδιεργασία
> μέσω του τοπικού `claude` CLI, το οποίο διαχειρίζεται μόνο του την
> πιστοποίηση (κάνε `claude login` μία φορά στο τερματικό).

---

## 📝 Ορισμός εργασιών (`tasks.json`)

```json
{
  "tasks": [
    {
      "id": 1,
      "name": "Όνομα εργασίας",
      "phases": ["Φάση 1", "Φάση 2"],
      "constraints": "Κανόνες που πρέπει να τηρήσει το Claude Code"
    }
  ]
}
```

| Πεδίο        | Περιγραφή                                                |
|--------------|----------------------------------------------------------|
| `id`         | Μοναδικό αναγνωριστικό εργασίας                           |
| `name`       | Περιγραφικό όνομα                                         |
| `phases`     | Λίστα από βήματα που εκτελούνται διαδοχικά                |
| `constraints`| Περιορισμοί/κανόνες που ενσωματώνονται σε κάθε prompt     |

---

## ▶️ Εκτέλεση

```bash
# Λέξη-έναυσμα (feature 1) — ξεκινά κανονικά
python supervisor.py DeepSeek

# Τρέχει όλες τις εργασίες του tasks.json
python supervisor.py

# Custom αρχείο εργασιών
python supervisor.py --tasks my_tasks.json

# Δοκιμή χωρίς πραγματικές κλήσεις (χωρίς API κλειδιά)
python supervisor.py --dry-run

# Αγνόησε τυχόν checkpoint και ξεκίνα από την αρχή
python supervisor.py --fresh
```

---

## 🆕 Features

### 1. Λέξη-έναυσμα (trigger word)
`python supervisor.py DeepSeek` — προαιρετικό positional όρισμα. Ξεκινά κανονικά
(η σταθερά `TRIGGER_WORD` ορίζει την αναμενόμενη λέξη).

### 2. Checkpoint / Resume σε όριο context-token
Αν το Claude Code σταματήσει λόγω ορίου context/token (ανίχνευση φράσεων:
`context limit`, `token limit`, `maximum context`, `out of context`, …), ο επόπτης
**δεν** κάνει retry — αποθηκεύει αυτόματα `supervisor/checkpoint.json` με:
- `resume_task_index` / `resume_phase_index` (η διακοπτόμενη φάση ξανατρέχει)
- `last_completed` (task id + phase index που ολοκληρώθηκε τελευταίο)
- `remaining` (εργασίες/φάσεις που απομένουν) + πλήρες `tasks` snapshot

Στο **επόμενο run**, αν υπάρχει `checkpoint.json`, ρωτά: `Resume from checkpoint or
start fresh? [r/f]`. Στο **resume** παραλείπει τις ολοκληρωμένες φάσεις και συνεχίζει
από την αποθηκευμένη θέση. Με ολοκλήρωση όλων των εργασιών το checkpoint διαγράφεται.

### 3. Κανόνες δομής απάντησης DeepSeek
Στο `deepseek_client.py` (`_TASK_RULES` / `_CHOICE_RULES` / `_PLAN_PREFIX`):
- **Πάντα Αγγλικά**, ανεξάρτητα από τη γλώσσα Claude/εργασίας.
- **Σύντομα** (2-3 προτάσεις max), χωρίς over-explain, **χωρίς code snippets**.
- Κάθε **task/οδηγία** προς το Claude (`compose_free_text`, `analyze_error`) ξεκινά με
  `"Think and plan first, then implement."` — δίνει χώρο να σχεδιάσει· minimal direction,
  no micromanaging, trust Claude's judgment.
- **Confirmations/μενού** (`answer_question`) → μόνο η επιλογή (αριθμός ή `yes`/`no`).

---

## 📊 Έξοδος / Logs

Μετά την εκτέλεση, στο φάκελο `logs/` θα βρεις:

- `session_{timestamp}.log` — πλήρες ημερολόγιο της συνεδρίας (UTF-8).
- `report_{timestamp}.md` — συνοπτική αναφορά με επιτυχίες/αποτυχίες ανά φάση.

---

## 🔧 Παραμετροποίηση

Στο `supervisor.py`:

| Σταθερά                  | Προεπιλογή | Περιγραφή                                              |
|--------------------------|------------|--------------------------------------------------------|
| `MAX_RETRIES`            | `3`        | Μέγιστες προσπάθειες ανά φάση σε σφάλμα                 |
| `MAX_FREE_TEXT`          | `2`        | Μέγιστες free-text απαντήσεις ανά φάση (φράγμα loop)    |
| `QUESTION_SETTLE`        | `2.5`      | Δευτ. αναμονής πριν απαντηθεί ένα prompt (settle)       |
| `COMPLETION_IDLE`        | `20.0`     | Δευτ. idle χωρίς prompt -> η φάση ολοκληρώθηκε          |
| `PHASE_HARD_TIMEOUT`     | `900.0`    | Απόλυτο όριο διάρκειας φάσης                            |
| `MENU_PHRASE_PATTERNS`   | —          | Regex για menu/permission prompts (7 τύποι)            |
| `CONTEXT_LIMIT_PATTERNS` | —          | Regex ανίχνευσης ορίου context/token -> checkpoint     |
| `ERROR_PATTERNS`         | —          | Regex μοτίβα ανίχνευσης σφαλμάτων                       |
| `TRIGGER_WORD`           | `DeepSeek` | Λέξη-έναυσμα CLI                                        |
| `CHECKPOINT_FILE`        | `checkpoint.json` | Αρχείο checkpoint/resume                         |

---

## ⚠️ Σημειώσεις ασφαλείας

- Το Claude Code τρέχει με `--yes`, δηλαδή **χωρίς prompts επιβεβαίωσης**.
  Χρησιμοποίησέ το **μόνο σε ελεγχόμενο περιβάλλον / repo που εμπιστεύεσαι**.
- Όρισε σαφείς `constraints` σε κάθε εργασία ώστε ο επόπτης να μην εγκρίνει
  ανεπιθύμητες ενέργειες.
- Το `.env` **δεν** πρέπει ποτέ να μπει στο git.
```
