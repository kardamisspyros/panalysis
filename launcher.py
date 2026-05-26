"""
launcher.py
===========
Startup mode selector — εμφανίζεται πρώτο κάθε φορά που ανοίγει το πρόγραμμα.
Ο χρήστης επιλέγει Analysis Studio ή Live Trading.
"""

import customtkinter as ctk

# ── Χρώματα launcher ──────────────────────────────────────────────────────────
_BG       = "#0d0d1a"
_CARD     = "#12122a"
_BORDER   = "#1e1e3a"
_TEXT     = "#e8e8f8"
_DIM      = "#6868a0"
_ANALYSIS = "#4a9eff"   # μπλε  — Analysis
_TRADING  = "#26de81"   # πράσινο — Live Trading


class LauncherWindow(ctk.CTk):
    """
    Παράθυρο επιλογής mode.
    Μετά το destroy(), το attribute .choice είναι:
        "analysis"  — ο χρήστης πάτησε Analysis Studio
        "trading"   — ο χρήστης πάτησε Live Trading
        None        — ο χρήστης έκλεισε με το X
    """

    def __init__(self) -> None:
        super().__init__()

        self.choice: str | None = None
        ctk.set_appearance_mode("dark")

        self.title("No-Code Quant Bot")
        self.geometry("820x520")
        self.resizable(False, False)
        self.configure(fg_color=_BG)

        # Κεντράρισμα στην οθόνη
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"820x520+{(sw - 820) // 2}+{(sh - 520) // 2}")

        self._build()

    # ── Κατασκευή UI ──────────────────────────────────────────────────────────

    def _build(self) -> None:
        # Τίτλος
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(pady=(48, 4))

        ctk.CTkLabel(
            header,
            text="⚡  No-Code Quant Bot",
            font=("Arial", 34, "bold"),
            text_color=_TEXT,
        ).pack()

        ctk.CTkLabel(
            header,
            text="Επίλεξε workspace για να συνεχίσεις",
            font=("Arial", 13),
            text_color=_DIM,
        ).pack(pady=(4, 0))

        # Κάρτες
        cards_frame = ctk.CTkFrame(self, fg_color="transparent")
        cards_frame.pack(expand=True, pady=8)

        self._card(
            parent   = cards_frame,
            icon     = "📊",
            title    = "Analysis Studio",
            subtitle = "Strategy Builder · Backtest · ML Training",
            lines    = [
                "Δημιουργία και βελτιστοποίηση στρατηγικών",
                "Backtest, optimize TP/SL, train ML models",
                "Χωρίς σύνδεση σε exchange",
            ],
            btn_text  = "Άνοιγμα  →",
            accent    = _ANALYSIS,
            choice    = "analysis",
            side      = "left",
        )

        # Διαχωριστική γραμμή
        ctk.CTkFrame(cards_frame, width=1, fg_color=_BORDER).pack(
            side="left", fill="y", padx=18, pady=24)

        self._card(
            parent   = cards_frame,
            icon     = "🔴",
            title    = "Live Trading",
            subtitle = "Bybit API v5 · Execution · Risk Management",
            lines    = [
                "Real-time σύνδεση με Bybit testnet / mainnet",
                "Order management, positions, P&L monitor",
                "Risk controls, circuit breakers, kill switch",
            ],
            btn_text  = "Άνοιγμα  →",
            accent    = _TRADING,
            choice    = "trading",
            side      = "left",
        )

        # Footer
        ctk.CTkLabel(
            self,
            text="v3.6  ·  Testnet by default  ·  Κλείσε το παράθυρο για έξοδο",
            font=("Arial", 10),
            text_color=_DIM,
        ).pack(side="bottom", pady=16)

    def _card(
        self, parent, icon, title, subtitle, lines,
        btn_text, accent, choice, side,
    ) -> None:
        card = ctk.CTkFrame(
            parent, fg_color=_CARD, corner_radius=16,
            width=320, height=330, border_width=1, border_color=_BORDER,
        )
        card.pack(side=side, padx=8)
        card.pack_propagate(False)

        ctk.CTkLabel(card, text=icon, font=("Arial", 44)).pack(pady=(28, 0))

        ctk.CTkLabel(
            card, text=title,
            font=("Arial", 20, "bold"), text_color=_TEXT,
        ).pack(pady=(6, 0))

        ctk.CTkLabel(
            card, text=subtitle,
            font=("Arial", 10), text_color=accent, wraplength=280,
        ).pack(pady=(2, 10))

        for line in lines:
            ctk.CTkLabel(
                card, text=f"· {line}",
                font=("Arial", 11), text_color=_DIM,
                anchor="w", wraplength=280,
            ).pack(padx=24, anchor="w")

        ctk.CTkButton(
            card,
            text        = btn_text,
            fg_color    = accent,
            text_color  = "#000000",
            hover_color = _lighten(accent),
            font        = ("Arial", 13, "bold"),
            corner_radius = 8,
            height      = 38,
            command     = lambda c=choice: self._pick(c),
        ).pack(side="bottom", pady=20, padx=24, fill="x")

    # ── Ενέργεια ──────────────────────────────────────────────────────────────

    def _pick(self, choice: str) -> None:
        self.choice = choice
        self.destroy()


# ── Βοηθητική συνάρτηση χρώματος ─────────────────────────────────────────────

def _lighten(hex_clr: str, amount: int = 35) -> str:
    r = min(255, int(hex_clr[1:3], 16) + amount)
    g = min(255, int(hex_clr[3:5], 16) + amount)
    b = min(255, int(hex_clr[5:7], 16) + amount)
    return f"#{r:02x}{g:02x}{b:02x}"
