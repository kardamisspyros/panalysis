# =============================================================================
# portfolio_analytics.R
# R Analytics Layer — Advanced Backtest Tear Sheet & Monte Carlo Simulation
#
# Layer    : R Analytics (offline research engine)
# Input    : trades_export.csv  — produced by export_trades_for_r() in Python
# Outputs  : tearsheet.pdf      — equity curve, drawdown, MC histograms
#            r_analytics_output.json — metrics for Python to ingest on startup
#
# Usage    : Rscript portfolio_analytics.R
#            — or interactively: source("portfolio_analytics.R")
#            — or with custom paths:
#              run_analytics("my_trades.csv", series_type = "daily", scale = 365)
# =============================================================================


# ── 0. Dependencies ───────────────────────────────────────────────────────────

required_packages <- c("PerformanceAnalytics", "xts", "zoo", "jsonlite")

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message(sprintf("Installing missing package: %s", pkg))
    install.packages(pkg, repos = "https://cloud.r-project.org", quiet = TRUE)
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}


# ── 1. Configuration ──────────────────────────────────────────────────────────

CSV_PATH    <- "trades_export.csv"     # default input path
OUTPUT_JSON <- "r_analytics_output.json"
PDF_OUTPUT  <- "tearsheet.pdf"

MC_SIMS    <- 1000L   # bootstrap iterations — increase to 5000 for publication
CVAR_LEVEL <- 0.95    # confidence level for CVaR and worst-case drawdown


# ── 2. Data loading & validation ──────────────────────────────────────────────

load_trades <- function(path) {
  if (!file.exists(path)) {
    stop(paste0(
      "CSV not found: ", path, "\n",
      "Run export_trades_for_r() in Python first and place the file here."
    ))
  }

  df <- read.csv(path, stringsAsFactors = FALSE)

  # Minimum required columns — R will error clearly if Python export is wrong
  required_cols <- c(
    "trade_id", "symbol", "direction",
    "entry_time", "exit_time",
    "result",
    "net_pnl_pct", "gross_pnl_pct", "pnl_pct",
    "fee_cost_pct", "fund_cost_pct",
    "leverage", "tp_pct", "sl_pct"
  )

  missing <- setdiff(required_cols, colnames(df))
  if (length(missing) > 0) {
    stop(sprintf(
      "Missing columns in CSV: %s\nCheck export_trades_for_r() schema.",
      paste(missing, collapse = ", ")
    ))
  }

  # Parse timestamps — Python exports ISO8601: "YYYY-MM-DD HH:MM:SS"
  df$entry_time <- as.POSIXct(df$entry_time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  df$exit_time  <- as.POSIXct(df$exit_time,  format = "%Y-%m-%d %H:%M:%S", tz = "UTC")

  # Guard: Python should already exclude OPEN trades, but double-check here
  n_before <- nrow(df)
  df <- df[df$result != "OPEN", ]
  if (nrow(df) < n_before) {
    message(sprintf("Dropped %d OPEN (unresolved) trades.", n_before - nrow(df)))
  }

  if (nrow(df) < 10) {
    stop("Fewer than 10 closed trades — not enough data for meaningful analytics.")
  }

  message(sprintf(
    "Loaded %d closed trades | Symbol: %s | Leverage: %.1fx | TP: %.1f%% / SL: %.1f%%",
    nrow(df),
    paste(unique(df$symbol), collapse = "+"),
    df$leverage[1],
    df$tp_pct[1],
    df$sl_pct[1]
  ))
  message(sprintf(
    "Period: %s  →  %s",
    format(min(df$entry_time), "%Y-%m-%d %H:%M UTC"),
    format(max(df$exit_time),  "%Y-%m-%d %H:%M UTC")
  ))

  return(df)
}


# ── 3. Build xts return series ────────────────────────────────────────────────

# net_pnl_pct in the CSV is the return on deposited margin per trade (in %).
# PerformanceAnalytics expects decimal returns, so we divide by 100.
#
# Two series types:
#   "trade"  — one xts observation per trade, indexed by exit_time.
#              Best for trade-level statistics (win rate, EV).
#              Annualisation scale = actual trades/year (computed below).
#   "daily"  — trades aggregated into daily bucket returns.
#              Better for Sharpe / Sortino (standard denominator).
#              Annualisation scale = 365 for crypto, 252 for equities.

build_return_series <- function(df, series_type = c("trade", "daily")) {
  series_type    <- match.arg(series_type)
  ret_decimal    <- df$net_pnl_pct / 100.0

  if (series_type == "trade") {
    ret_xts        <- xts(ret_decimal, order.by = df$exit_time)
    colnames(ret_xts) <- "Strategy"

  } else {
    # Aggregate trade returns to calendar-day buckets
    day_bucket <- as.Date(df$exit_time, tz = "UTC")
    daily_df   <- aggregate(net_pnl_pct ~ day_bucket,
                             data = data.frame(day_bucket, net_pnl_pct = ret_decimal),
                             FUN  = sum)
    daily_df   <- daily_df[order(daily_df$day_bucket), ]
    ret_xts    <- xts(daily_df$net_pnl_pct, order.by = daily_df$day_bucket)
    colnames(ret_xts) <- "Strategy"
  }

  return(ret_xts)
}

# Compute the correct annualisation scale for a trade-level series.
# Returns actual trades-per-year based on the observed data window.
infer_scale <- function(df) {
  days_span  <- as.numeric(difftime(max(df$exit_time), min(df$entry_time), units = "days"))
  if (days_span < 1) return(252)
  trades_per_year <- nrow(df) / (days_span / 365.25)
  return(max(1, round(trades_per_year)))
}


# ── 4. Performance metrics ────────────────────────────────────────────────────

compute_metrics <- function(ret_xts, scale) {
  # PerformanceAnalytics functions all accept an xts and a scale (annualisation factor).
  # CVaR (Expected Shortfall) uses historical method — no distribution assumption.

  metrics <- list(
    sharpe_annualized = as.numeric(SharpeRatio.annualized(ret_xts, scale = scale,
                                                           Rf = 0)),
    sortino_ratio     = as.numeric(SortinoRatio(ret_xts, MAR = 0, scale = scale)),
    calmar_ratio      = as.numeric(CalmarRatio(ret_xts,  scale = scale)),
    omega_ratio       = as.numeric(OmegaRatio(ret_xts,   MAR = 0)),
    max_drawdown      = as.numeric(maxDrawdown(ret_xts)),
    cvar_95           = as.numeric(CVaR(ret_xts, p = CVAR_LEVEL, method = "historical")),
    var_95            = as.numeric(VaR(ret_xts,  p = CVAR_LEVEL, method = "historical")),
    ann_return        = as.numeric(Return.annualized(ret_xts, scale = scale)),
    ann_std_dev       = as.numeric(StdDev.annualized(ret_xts, scale = scale)),
    total_return      = as.numeric(Return.cumulative(ret_xts)),
    n_obs             = nrow(ret_xts),
    n_positive        = sum(as.numeric(ret_xts) > 0),
    n_negative        = sum(as.numeric(ret_xts) < 0),
    annualisation     = scale
  )

  metrics$win_rate_pct <- round(metrics$n_positive / metrics$n_obs * 100, 2)
  metrics$avg_win      <- mean(as.numeric(ret_xts)[as.numeric(ret_xts) > 0])
  metrics$avg_loss     <- mean(as.numeric(ret_xts)[as.numeric(ret_xts) < 0])

  # Expected Value per trade (decimal)
  wr  <- metrics$win_rate_pct / 100
  aw  <- ifelse(is.nan(metrics$avg_win),  0, metrics$avg_win)
  al  <- ifelse(is.nan(metrics$avg_loss), 0, metrics$avg_loss)
  metrics$expected_value_per_trade <- wr * aw + (1 - wr) * al

  return(metrics)
}

print_metrics <- function(metrics, symbol = "Strategy") {
  sep <- strrep("─", 56)
  cat("\n", sep, "\n", sep = "")
  cat(sprintf("  PERFORMANCE TEAR SHEET  |  %s\n", symbol))
  cat(sep, "\n", sep = "")
  cat(sprintf("  Annualised Return     : %+7.2f%%\n",  metrics$ann_return  * 100))
  cat(sprintf("  Annualised Std Dev    : %7.2f%%\n",   metrics$ann_std_dev * 100))
  cat(sprintf("  Total Return          : %+7.2f%%\n",  metrics$total_return * 100))
  cat(sep, "\n", sep = "")
  cat(sprintf("  Sharpe Ratio (ann.)   : %7.3f\n",    metrics$sharpe_annualized))
  cat(sprintf("  Sortino Ratio (ann.)  : %7.3f\n",    metrics$sortino_ratio))
  cat(sprintf("  Calmar Ratio          : %7.3f\n",    metrics$calmar_ratio))
  cat(sprintf("  Omega Ratio           : %7.3f\n",    metrics$omega_ratio))
  cat(sep, "\n", sep = "")
  cat(sprintf("  Max Drawdown          : %7.2f%%\n",   metrics$max_drawdown * 100))
  cat(sprintf("  CVaR 95%%  (hist.)     : %7.2f%%\n",  metrics$cvar_95      * 100))
  cat(sprintf("  VaR  95%%  (hist.)     : %7.2f%%\n",  metrics$var_95       * 100))
  cat(sep, "\n", sep = "")
  cat(sprintf("  # Trades              : %7d\n",       metrics$n_obs))
  cat(sprintf("  Win Rate              : %7.1f%%\n",   metrics$win_rate_pct))
  cat(sprintf("  Avg Win               : %+7.3f%%\n",  metrics$avg_win  * 100))
  cat(sprintf("  Avg Loss              : %+7.3f%%\n",  metrics$avg_loss * 100))
  cat(sprintf("  Expected Value/trade  : %+7.4f%%\n",  metrics$expected_value_per_trade * 100))
  cat(sprintf("  Scale (ann. factor)   : %7d\n",       metrics$annualisation))
  cat(sep, "\n\n", sep = "")
}


# ── 5. Monte Carlo bootstrap simulation ──────────────────────────────────────
#
# Method: non-parametric bootstrap (sampling with replacement).
# Preserves the marginal return distribution; breaks serial correlation.
# Each of the n_sims paths resamples the same number of trades as the original.
#
# This answers: "what would our drawdown and total return have been if the
# trade sequence had been shuffled?" — i.e., luck vs. skill decomposition.

monte_carlo_drawdown <- function(ret_xts,
                                  n_sims     = MC_SIMS,
                                  conf_level = CVAR_LEVEL) {
  ret_vec  <- as.numeric(ret_xts)
  n_trades <- length(ret_vec)

  set.seed(42)  # reproducibility

  sim_max_dd    <- numeric(n_sims)
  sim_total_ret <- numeric(n_sims)
  sim_sharpe    <- numeric(n_sims)

  for (i in seq_len(n_sims)) {
    boot <- sample(ret_vec, size = n_trades, replace = TRUE)

    # Equity curve via cumulative product — correct for compound growth
    equity       <- cumprod(1.0 + boot)
    running_peak <- cummax(c(1.0, equity))[-length(c(1.0, equity)) - 1]
    # Recompute peak correctly: max equity seen up to (and including) each point
    running_peak <- cummax(c(1.0, equity[seq_len(n_trades - 1)]))
    drawdowns    <- (equity - cummax(equity)) / cummax(equity)

    sim_max_dd[i]    <- abs(min(drawdowns))
    sim_total_ret[i] <- equity[n_trades] - 1.0

    mu  <- mean(boot)
    sig <- sd(boot)
    sim_sharpe[i] <- if (sig > 0) mu / sig * sqrt(n_trades) else 0.0
  }

  # Expected Shortfall on total return:
  # Mean of the worst (1 - conf_level) × n_sims outcomes
  sorted_ret <- sort(sim_total_ret)
  tail_n     <- max(1L, floor((1.0 - conf_level) * n_sims))
  es_return  <- mean(sorted_ret[seq_len(tail_n)])

  list(
    # Drawdown statistics
    dd_mean    = mean(sim_max_dd),
    dd_median  = median(sim_max_dd),
    dd_p95     = unname(quantile(sim_max_dd, conf_level)),
    dd_p99     = unname(quantile(sim_max_dd, 0.99)),
    dd_worst   = max(sim_max_dd),

    # Return statistics
    ret_mean   = mean(sim_total_ret),
    ret_p05    = unname(quantile(sim_total_ret, 1.0 - conf_level)),
    ret_p01    = unname(quantile(sim_total_ret, 0.01)),
    es_return  = es_return,

    # Sharpe distribution
    sharpe_mean = mean(sim_sharpe),
    sharpe_p05  = unname(quantile(sim_sharpe, 1.0 - conf_level)),

    # Metadata
    n_sims     = n_sims,
    n_trades   = n_trades,
    conf_level = conf_level,

    # Full vectors kept for charting; stripped before JSON export
    .sim_dd  = sim_max_dd,
    .sim_ret = sim_total_ret
  )
}

print_monte_carlo <- function(mc) {
  pct <- mc$conf_level * 100
  sep <- strrep("─", 56)
  cat("\n", sep, "\n", sep = "")
  cat(sprintf("  MONTE CARLO  |  %d simulations  |  %.0f%% confidence\n",
              mc$n_sims, pct))
  cat(sep, "\n", sep = "")
  cat("  DRAWDOWN DISTRIBUTION\n")
  cat(sprintf("    Mean  Max DD       : %6.2f%%\n",  mc$dd_mean   * 100))
  cat(sprintf("    Median Max DD      : %6.2f%%\n",  mc$dd_median * 100))
  cat(sprintf("    p%.0f  Max DD (worst %.0f%%): %6.2f%%\n",
              pct, 100 - pct, mc$dd_p95 * 100))
  cat(sprintf("    p99   Max DD       : %6.2f%%\n",  mc$dd_p99    * 100))
  cat(sprintf("    Absolute Worst DD  : %6.2f%%\n",  mc$dd_worst  * 100))
  cat(sep, "\n", sep = "")
  cat("  RETURN DISTRIBUTION\n")
  cat(sprintf("    Mean Total Return  : %+6.2f%%\n",  mc$ret_mean  * 100))
  cat(sprintf("    Expected Shortfall : %+6.2f%%\n",  mc$es_return * 100))
  cat(sprintf("    p%.0f  (worst %.0f%%)    : %+6.2f%%\n",
              100 - pct, 100 - pct, mc$ret_p05 * 100))
  cat(sep, "\n", sep = "")
  cat("  INTERPRETATION\n")
  cat(sprintf("    In the worst %.0f%% of all simulated paths:\n", 100 - pct))
  cat(sprintf("      Max drawdown  >= %.1f%%\n", mc$dd_p95   * 100))
  cat(sprintf("      Total return  <= %.1f%%\n", mc$ret_p05  * 100))
  cat(sprintf("    Expected Shortfall (avg of worst %.0f%% paths): %.1f%%\n",
              100 - pct, mc$es_return * 100))
  cat(sep, "\n\n", sep = "")
}


# ── 6. Chart output ───────────────────────────────────────────────────────────

generate_charts <- function(ret_xts, mc, df, pdf_path = PDF_OUTPUT) {
  pdf(pdf_path, width = 13, height = 9)
  on.exit(dev.off(), add = TRUE)

  symbol_label <- paste(unique(df$symbol), collapse = "+")

  # ── Page 1: PerformanceAnalytics standard tear sheet ───────────────────────
  charts.PerformanceSummary(
    ret_xts,
    main      = sprintf("Strategy Performance Summary  |  %s", symbol_label),
    colorset  = "#2196F3",
    lwd       = 1.8,
    ylog      = FALSE,
    wealth.index = TRUE,
    begin     = "first"
  )

  # ── Page 2: Return distribution + drawdown distribution ────────────────────
  par(mfrow = c(1, 2), mar = c(5, 4, 4, 2), oma = c(0, 0, 2, 0))

  # Left: MC max drawdown histogram
  hist(
    mc$.sim_dd * 100,
    breaks = 60,
    col    = "#EF535088",
    border = "white",
    main   = sprintf("MC Max Drawdown Distribution\n(n = %d simulations)", mc$n_sims),
    xlab   = "Max Drawdown (%)",
    ylab   = "Frequency",
    las    = 1
  )
  abline(v = mc$dd_p95 * 100,  col = "#B71C1C", lwd = 2, lty = 2)
  abline(v = mc$dd_mean * 100, col = "#E57373", lwd = 1.5, lty = 3)
  legend("topright",
         legend = c(sprintf("p95 = %.1f%%", mc$dd_p95 * 100),
                    sprintf("mean = %.1f%%", mc$dd_mean * 100)),
         col  = c("#B71C1C", "#E57373"),
         lwd  = c(2, 1.5), lty = c(2, 3), bty = "n", cex = 0.85)

  # Right: MC total return histogram
  hist(
    mc$.sim_ret * 100,
    breaks = 60,
    col    = "#42A5F588",
    border = "white",
    main   = sprintf("MC Total Return Distribution\n(n = %d simulations)", mc$n_sims),
    xlab   = "Total Return (%)",
    ylab   = "Frequency",
    las    = 1
  )
  abline(v = mc$ret_p05 * 100,   col = "#0D47A1", lwd = 2, lty = 2)
  abline(v = mc$es_return * 100, col = "#1565C0", lwd = 1.5, lty = 3)
  abline(v = 0,                  col = "gray50",  lwd = 1,   lty = 1)
  legend("topleft",
         legend = c(sprintf("p5  = %.1f%%", mc$ret_p05  * 100),
                    sprintf("ES  = %.1f%%", mc$es_return * 100)),
         col  = c("#0D47A1", "#1565C0"),
         lwd  = c(2, 1.5), lty = c(2, 3), bty = "n", cex = 0.85)

  mtext(sprintf("Monte Carlo Bootstrap  |  %s", symbol_label),
        outer = TRUE, cex = 1.1)

  # ── Page 3: Sample MC equity paths vs actual path ──────────────────────────
  par(mfrow = c(1, 1), mar = c(5, 4, 4, 2), oma = c(0, 0, 0, 0))

  n_sample <- min(80L, mc$n_sims)
  ret_vec  <- as.numeric(ret_xts)
  n_trades <- length(ret_vec)

  set.seed(42)
  equity_matrix <- vapply(
    seq_len(n_sample),
    function(k) c(1.0, cumprod(1.0 + sample(ret_vec, size = n_trades, replace = TRUE))),
    numeric(n_trades + 1)
  )

  y_lim <- range(equity_matrix, na.rm = TRUE)
  # Actual equity curve for Y-range inclusion
  actual_eq <- c(1.0, cumprod(1.0 + ret_vec))
  y_lim     <- range(c(y_lim, actual_eq), na.rm = TRUE)

  plot(
    0:n_trades, equity_matrix[, 1],
    type = "n", ylim = y_lim,
    main = sprintf("MC Equity Paths  |  %s  (n = %d sample paths shown)",
                   symbol_label, n_sample),
    xlab = "Trade #",
    ylab = "Equity (starting capital = 1.0)",
    las  = 1
  )
  abline(h = 1.0, col = "gray70", lty = 3, lwd = 1)
  grid(lty = 3, col = "gray90")

  # Bootstrap paths (semi-transparent)
  for (k in seq_len(n_sample)) {
    lines(0:n_trades, equity_matrix[, k],
          col = adjustcolor("#42A5F5", alpha.f = 0.25), lwd = 0.7)
  }
  # Actual path on top in bold red
  lines(0:n_trades, actual_eq, col = "#F44336", lwd = 2.5)

  legend("topleft",
         legend = c("Actual equity path", sprintf("%d bootstrap paths", n_sample)),
         col    = c("#F44336", adjustcolor("#42A5F5", alpha.f = 0.7)),
         lwd    = c(2.5, 1.2), bty = "n")

  message(sprintf("Charts saved to: %s", normalizePath(pdf_path, mustWork = FALSE)))
}


# ── 7. JSON output for Python handoff ────────────────────────────────────────
#
# Python reads this on startup to update risk limits or display analytics.
# All numeric values are plain scalars (no named vector wrappers from quantile()).

export_json <- function(metrics, mc, df, output_path = OUTPUT_JSON) {
  # Strip the large simulation vectors — not needed in the config file
  mc_export <- mc[!names(mc) %in% c(".sim_dd", ".sim_ret")]

  # Flatten any residual named numeric vectors to plain scalars
  mc_export <- lapply(mc_export, function(x) {
    if (is.numeric(x) && length(x) == 1) unname(as.numeric(x))
    else if (is.numeric(x))              as.numeric(x)
    else                                 x
  })

  metrics_export <- lapply(metrics, function(x) {
    if (is.numeric(x) && length(x) == 1) unname(as.numeric(x))
    else if (is.numeric(x))              as.numeric(x)
    else                                 x
  })

  output <- list(
    generated_at  = format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"),
    symbol        = paste(unique(df$symbol), collapse = "+"),
    leverage      = df$leverage[1],
    tp_pct        = df$tp_pct[1],
    sl_pct        = df$sl_pct[1],
    n_trades      = nrow(df),
    period_start  = format(min(df$entry_time), "%Y-%m-%d", tz = "UTC"),
    period_end    = format(max(df$exit_time),  "%Y-%m-%d", tz = "UTC"),
    performance   = metrics_export,
    monte_carlo   = mc_export
  )

  jsonlite::write_json(output, output_path, pretty = TRUE, auto_unbox = TRUE)
  message(sprintf("JSON output  → %s", normalizePath(output_path, mustWork = FALSE)))
}


# ── 8. Main entry point ───────────────────────────────────────────────────────
#
# series_type : "trade"  — one obs per trade (default, better for crypto)
#               "daily"  — aggregate to daily buckets (better Sharpe denominator)
# scale       : annualisation factor; NULL = auto-computed from data
# pdf_path    : output chart file; set to NULL to skip charts

run_analytics <- function(csv_path    = CSV_PATH,
                           series_type = "trade",
                           scale       = NULL,
                           pdf_path    = PDF_OUTPUT,
                           json_path   = OUTPUT_JSON) {

  # 1. Load and validate
  df <- load_trades(csv_path)

  # 2. Annualisation factor
  if (is.null(scale)) {
    if (series_type == "daily") {
      scale <- 365L   # crypto trades 365 days/year
    } else {
      scale <- infer_scale(df)
      message(sprintf("Auto-computed annualisation scale: %d trades/year", scale))
    }
  }

  # 3. Build xts return series
  ret_xts <- build_return_series(df, series_type = series_type)

  # 4. Performance metrics + print
  metrics <- compute_metrics(ret_xts, scale = scale)
  print_metrics(metrics, symbol = paste(unique(df$symbol), collapse = "+"))

  # 5. Monte Carlo + print
  mc <- monte_carlo_drawdown(ret_xts, n_sims = MC_SIMS, conf_level = CVAR_LEVEL)
  print_monte_carlo(mc)

  # 6. Charts → PDF
  if (!is.null(pdf_path)) {
    generate_charts(ret_xts, mc, df, pdf_path = pdf_path)
  }

  # 7. JSON export for Python ingestion
  export_json(metrics, mc, df, output_path = json_path)

  # Return everything invisibly for interactive / source() use
  invisible(list(
    df      = df,
    ret     = ret_xts,
    metrics = metrics,
    mc      = mc
  ))
}


# ── Run when executed as a script ─────────────────────────────────────────────
if (!interactive()) {
  run_analytics()
}
