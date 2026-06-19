import subprocess
import sys
import os

PROJECT_PATH = r"C:\Users\Family\Desktop\Trading Journal"

PROMPTS = [
    # ── Prompt 0 — Context ──────────────────────────────────────────────────
    """
You are working inside an existing Trading Journal desktop application.
Before writing any code, read app.py and scan the full project structure.

PROJECT CONTEXT:
- Entry point: app.py (CustomTkinter, already has tabs)
- Optional Streamlit view already partially wired in
- Existing components: ML engine, kill switch, Telegram notifier, paper trading engine, tests
- Own git repo at C:\\Users\\Family\\Desktop\\Trading Journal

GOAL — Add a Portfolio & Risk Tab as a new CTk tab inside the existing app window:
- Single active portfolio at a time
- Two switchable data sources: paper (yfinance) and live (IBKR)
- Three position types: stocks, ETFs, options
- Options: Greeks via py_vollib + Black-Scholes using IV from yfinance
- All positions: P&L, weight, beta, VaR 95%, Sharpe, Sortino, max drawdown, correlation matrix, sector concentration
- Paper trade entry via a form inside the tab → saves to portfolios/paper_portfolio.json
- Strict separation: connectors → analytics → UI (risk engine is source-agnostic)

ARCHITECTURE TO BUILD (do not build yet — just confirm understanding):
portfolios/
    paper_portfolio.json
    archived/
connectors/
    base_connector.py
    yfinance_connector.py
    ibkr_connector.py
analytics/
    portfolio_schema.py
    risk_engine.py
    greeks_engine.py
ui/
    tabs/
        portfolio_risk_tab.py

Read app.py and the project structure now, then confirm:
1. How tabs are currently structured in app.py
2. Any naming conflicts with the planned file structure
3. Any existing portfolio or risk related files already present
4. Confirmation that you are ready to proceed to Task 1

Do NOT write any code yet.
""",

    # ── Prompt 1 — Schema ───────────────────────────────────────────────────
    """
Task 1 of 8 — Create analytics/portfolio_schema.py

Using Pydantic, define the following models:

StockPosition:
    ticker: str
    position_type: Literal["stock", "etf"]
    shares: float
    avg_cost: float
    entry_date: date
    currency: str = "USD"

OptionPosition:
    ticker: str
    position_type: Literal["option"]
    option_type: Literal["call", "put"]
    strike: float
    expiry: date
    contracts: int          # 1 contract = 100 shares
    avg_cost: float         # premium paid per share
    entry_date: date
    currency: str = "USD"

Position: Union[StockPosition, OptionPosition]  # discriminated union on position_type

Portfolio:
    portfolio_id: str
    capital: float
    currency: str = "USD"
    created_at: date
    positions: List[Position]

Requirements:
- Use Pydantic v2
- Add a validator on Portfolio that rejects duplicate tickers only if they are
  the same position_type (you can hold stock + option on same ticker)
- Add a method on Portfolio: open_positions() → List[Position] (placeholder,
  returns all for now — will filter closed positions later)
- No logic beyond schema and validation

After writing the file, run: python -c "from analytics.portfolio_schema import Portfolio; print('Schema OK')"
Confirm it passes before marking done.
""",

    # ── Prompt 2 — Dummy Data ───────────────────────────────────────────────
    """
Task 2 of 8 — Create portfolios/paper_portfolio.json

Create the portfolios/ directory if it does not exist.
Create portfolios/archived/ as well.

Write paper_portfolio.json with this exact structure, using the schema
defined in analytics/portfolio_schema.py:

- portfolio_id: "paper_v1"
- capital: 10000
- currency: "USD"
- created_at: today's date
- positions:
    1. Stock: AAPL, 10 shares, avg_cost 175.00, entry_date 2025-01-15
    2. ETF: SPY, 5 shares, avg_cost 480.00, entry_date 2025-01-20
    3. Option: AAPL call, strike 180, expiry 2025-06-20, 2 contracts,
       avg_cost 3.50 (premium per share), entry_date 2025-01-15

After writing the file, validate it loads correctly:
python -c "
from analytics.portfolio_schema import Portfolio
import json
with open('portfolios/paper_portfolio.json') as f:
    data = json.load(f)
p = Portfolio(**data)
print(f'Portfolio loaded OK: {len(p.positions)} positions')
"
Confirm it passes before marking done.
""",

    # ── Prompt 3 — Connectors ───────────────────────────────────────────────
    """
Task 3 of 8 — Create base_connector.py and yfinance_connector.py

connectors/base_connector.py:
- Abstract base class BaseConnector
- Single abstract method: get_portfolio() -> Portfolio
- Single abstract property: source_name -> str

connectors/yfinance_connector.py:
- Implements BaseConnector
- source_name = "yfinance (paper)"
- get_portfolio():
    1. Reads portfolios/paper_portfolio.json
    2. For each StockPosition/ETF: fetches current price via yfinance,
       adds current_price and market_value as extra fields on the object
       (use model_extra or a result dataclass — do not mutate the schema)
    3. For each OptionPosition: fetches the option chain for that ticker
       and expiry, finds the matching strike and option_type row,
       extracts lastPrice and impliedVolatility
    4. Returns the Portfolio object plus a dict of enriched market data
       keyed by ticker+position_type

Return type: tuple[Portfolio, dict] where dict contains the live market data.

Handle these failure cases explicitly:
- Ticker not found in yfinance → log warning, skip position, do not crash
- Option chain not available for that expiry → log warning, mark IV as None
- Network error → raise ConnectionError with a clear message

After writing, run a quick smoke test:
python -c "
from connectors.yfinance_connector import YFinanceConnector
c = YFinanceConnector()
portfolio, market_data = c.get_portfolio()
print(f'Fetched {len(market_data)} positions from yfinance')
"
Confirm it passes before marking done.
""",

    # ── Prompt 4 — Greeks Engine ────────────────────────────────────────────
    """
Task 4 of 8 — Create analytics/greeks_engine.py

Install py_vollib if not already installed (pip install py_vollib).

This module takes:
- A list of OptionPosition objects
- A dict of market data (from yfinance_connector) containing current
  underlying price and impliedVolatility per option position

And returns per position and portfolio aggregates.

OptionGreeks dataclass:
    ticker: str
    strike: float
    expiry: date
    option_type: str
    delta: float
    gamma: float
    theta: float        # per day
    vega: float         # per 1% move in IV
    iv: float

PortfolioGreeks dataclass:
    net_delta: float            # sum of delta * contracts * 100
    net_gamma: float
    total_theta: float          # total daily decay in $
    net_vega: float
    positions: List[OptionGreeks]

Implementation:
- Risk-free rate: fetch from yfinance ticker ^IRX, divide by 100
- Use py_vollib.black_scholes.greeks.analytical for all Greeks
- time_to_expiry in years: (expiry - today).days / 365
- Skip positions where IV is None (from failed yfinance fetch), log warning
- Dollar-adjust theta and vega by contracts * 100

After writing, run:
python -c "
from analytics.greeks_engine import GreeksEngine
print('GreeksEngine import OK')
"
Confirm import works before marking done.
""",

    # ── Prompt 5 — Risk Engine ──────────────────────────────────────────────
    """
Task 5 of 8 — Create analytics/risk_engine.py

This is the core analytics module. It is source-agnostic — it only receives
a Portfolio object and market data dict, never calls yfinance or IBKR directly.

RiskReport dataclass (what this module returns):

Portfolio level:
    total_market_value: float
    total_unrealized_pnl: float
    total_unrealized_pnl_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    var_95_1day: float              # parametric VaR
    beta_weighted_delta: float      # stocks + options combined
    sector_weights: dict            # {sector: weight%}
    correlation_matrix: pd.DataFrame

Per stock/ETF position:
    ticker, shares, avg_cost, current_price,
    market_value, weight_pct, unrealized_pnl, unrealized_pnl_pct, beta

Per option position:
    ticker, option_type, strike, expiry, contracts,
    avg_cost, current_premium, market_value, unrealized_pnl,
    unrealized_pnl_pct, delta, gamma, theta, vega, iv

Implementation notes:
- Beta: fetch 1y daily returns for each ticker and SPY, compute regression slope
- Sharpe/Sortino: use portfolio-level daily returns (weighted sum), annualize
- Max drawdown: on portfolio equity curve from 1y history
- VaR 95%: parametric — use portfolio daily return std * 1.645 * total_market_value
- Sector data: yfinance Ticker.info["sector"] — cache it, it's slow
- Correlation matrix: 30d daily returns across all stock/ETF tickers
- Greeks: call GreeksEngine, pass results through to RiskReport
- All calculations must work with minimum 2 positions; handle edge cases
  (single position portfolio, all options, no options)

After writing, run:
python -c "
from analytics.risk_engine import RiskEngine
print('RiskEngine import OK')
"
Confirm before marking done.
""",

    # ── Prompt 6 — CTk Tab ──────────────────────────────────────────────────
    """
Task 6 of 8 — Create ui/tabs/portfolio_risk_tab.py

Create ui/ and ui/tabs/ directories if they do not exist.
Add __init__.py to both.

This is a CustomTkinter CTkFrame that will be inserted as a tab.
It must match the visual style of the existing app (read app.py for
fonts, colors, and CTk theme before writing anything).

LAYOUT — three sections:

1. TOP BAR (single row):
   - CTkSegmentedButton: [Paper (yfinance)] [Live (IBKR)]
   - CTkButton: Refresh
   - CTkLabel: "Last updated: {timestamp}"
   - Summary metrics (CTkLabels): Total Value | Total P&L | Net Delta | Daily Theta

2. MIDDLE — Positions Table:
   - Use CTkScrollableFrame containing a grid of CTkLabels (no external table widget)
   - Header row + data rows
   - Columns for stocks/ETFs: Ticker | Type | Shares | Avg Cost | Price | P&L $ | P&L % | Weight | Beta
   - Columns for options: Ticker | Type | Strike | Expiry | Contracts | Avg Prem | Curr Prem | P&L $ | Delta | Theta | Vega | IV
   - Mixed portfolios show both row types with their respective columns
   - Color code P&L: green if positive, red if negative

3. BOTTOM — Risk Panels (CTkTabview with 3 sub-tabs):
   - "Greeks": table of per-option Greeks + portfolio aggregates (net delta, total theta, net vega)
   - "Risk Metrics": VaR, Sharpe, Sortino, max drawdown, beta-weighted delta, sector weights bar chart
   - "Correlation": heatmap using matplotlib FigureCanvasTkAgg embedded in CTk

4. TRADE ENTRY FORM (CTkToplevel, opened by a CTkButton "Add Position"):
   - CTkSegmentedButton: [Stock] [ETF] [Option]
   - Dynamic fields based on selection (stock/ETF: ticker, shares, price, date;
     option: ticker, call/put, strike, expiry, contracts, premium, date)
   - Submit writes to portfolios/paper_portfolio.json via a method on YFinanceConnector
   - Only enabled when source is Paper — disabled/greyed out for IBKR mode

Wire the source selector to swap between YFinanceConnector and a stub
IBKRConnector (just raises NotImplementedError with message
"IBKR connector not yet implemented — see Task 8") for now.

On Refresh: call connector.get_portfolio(), then risk_engine.calculate(portfolio, market_data),
then re-render all three sections.

Do not load data on __init__ — only on explicit Refresh click or when tab is first selected.
""",

    # ── Prompt 7 — Wire into app.py ─────────────────────────────────────────
    """
Task 7 of 8 — Wire PortfolioRiskTab into app.py

Read app.py carefully first.

Add the Portfolio & Risk tab to the existing CTkTabview:
- Import PortfolioRiskTab from ui.tabs.portfolio_risk_tab
- Add it as a new tab named "Portfolio & Risk"
- Instantiate it correctly, passing any required parent/theme arguments
  consistent with how other tabs are instantiated

Do not change anything else in app.py.
Do not change the layout, theme, or any existing tab.

After editing, run:
python app.py
Confirm the app opens without errors and the new tab is visible before marking done.
""",

    # ── Prompt 8 — IBKR Connector ───────────────────────────────────────────
    """
Task 8 of 8 — Create connectors/ibkr_connector.py

Install ib_insync if not already installed (pip install ib_insync).

Implements BaseConnector.
source_name = "Interactive Brokers (live)"

Connection settings (make these constants at top of file):
    HOST = "127.0.0.1"
    PORT = 4002          # IB Gateway default (not TWS)
    CLIENT_ID = 1

get_portfolio():
1. Connect to IB Gateway via ib_insync IB()
2. Pull ib.portfolio() → list of PortfolioItem
3. For each PortfolioItem:
   - If secType == "STK": map to StockPosition
   - If secType == "OPT": map to OptionPosition
     (strike, expiry, right=C/P → call/put, multiplier=100)
   - Skip any other secType (log it)
4. avgCost from IBKR is per share for stocks, per share for options
5. entry_date: IBKR does not provide this — use today's date as fallback,
   log a warning that entry dates are unavailable from IBKR
6. Return tuple[Portfolio, dict] matching the same signature as YFinanceConnector
   (market data dict: use IBKR's marketPrice and marketValue directly,
   no yfinance calls needed for live mode)

Error handling:
- Connection refused (IB Gateway not running) → raise ConnectionError with
  message "IB Gateway not running on port 4002. Start IB Gateway first."
- Authentication error → raise PermissionError with clear message
- Always disconnect cleanly in a finally block

After writing, run:
python -c "
from connectors.ibkr_connector import IBKRConnector
print('IBKRConnector import OK')
"
Confirm import works (connection to IBKR not required for import test).

Then update ui/tabs/portfolio_risk_tab.py to replace the IBKRConnector stub
with the real IBKRConnector. The UI already handles ConnectionError —
it should display the error message in the tab instead of crashing.
"""
]


def run_prompt(index: int, prompt: str) -> bool:
    label = f"Prompt {index}" if index > 0 else "Prompt 0 (Context)"
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")

    result = subprocess.run(
        [
            "claude",
            "-p", prompt.strip(),
            "--allowedTools", "Edit,Write,Read,Bash",
            "--verbose"
        ],
        cwd=PROJECT_PATH,
    )

    if result.returncode != 0:
        print(f"\n[ERROR] {label} exited with code {result.returncode}.")
        return False

    print(f"\n[DONE] {label} completed.")
    return True


def main():
    print("\nPortfolio & Risk Tab — Automated Build")
    print(f"Project: {PROJECT_PATH}")
    print(f"Total prompts: {len(PROMPTS)}")

    if not os.path.exists(PROJECT_PATH):
        print(f"\n[ERROR] Project path not found: {PROJECT_PATH}")
        print("Update PROJECT_PATH at the top of this script and retry.")
        sys.exit(1)

    for i, prompt in enumerate(PROMPTS):
        success = run_prompt(i, prompt)

        if not success:
            print(f"\nBuild stopped at Prompt {i} due to an error.")
            print("Fix the issue manually, then re-run from this prompt.")
            sys.exit(1)

        if i < len(PROMPTS) - 1:
            print(f"\n--- Review the output above before continuing ---")
            try:
                user_input = input("Press Enter to continue to next prompt, or type 'stop' to exit: ").strip().lower()
            except KeyboardInterrupt:
                print("\n\nStopped by user.")
                sys.exit(0)

            if user_input == "stop":
                print(f"\nStopped after Prompt {i}. Resume by running from Prompt {i+1}.")
                sys.exit(0)

    print(f"\n{'='*60}")
    print("  All 8 prompts completed.")
    print("  Portfolio & Risk Tab build finished.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
