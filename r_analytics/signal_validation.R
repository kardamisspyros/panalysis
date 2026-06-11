# =============================================================================
# signal_validation.R
# R Analytics Layer — Signal Predictive Power (Forward Returns Analysis)
#
# Layer    : R Analytics (offline research engine)
# Question : Do our BULL/BEAR signals actually predict future price movement
#            better than random chance — or are we just seeing noise?
#
# Method   : Compute N-bar forward returns for every candle, then compare the
#            distribution of forward returns on BULL/BEAR signal candles against
#            the full-history baseline using:
#              1. Welch's T-test   (parametric,   tests the mean)
#              2. Kolmogorov-Smirnov test (non-parametric, tests the full
#                 distribution shape — more sensitive to tail differences)
#
# Input    : signals_history.csv — produced by export_signals_for_r() in Python
# Outputs  : signal_edge_report.pdf — violin/density charts (ggplot2)
#            signal_validity.json   — p-values, medians, has_edge per horizon
#
# Usage    : Rscript signal_validation.R
#            — or: source("signal_validation.R")
#            — or: run_signal_validation("signals_history.csv")
# =============================================================================


# ── 0. Dependencies ───────────────────────────────────────────────────────────

required_packages <- c("ggplot2", "scales", "jsonlite", "gridExtra")

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message(sprintf("Installing: %s", pkg))
    install.packages(pkg, repos = "https://cloud.r-project.org", quiet = TRUE)
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}


# ── 1. Configuration ──────────────────────────────────────────────────────────

CSV_PATH   <- "signals_history.csv"
PDF_OUTPUT <- "signal_edge_report.pdf"
JSON_OUTPUT <- "signal_validity.json"

HORIZONS    <- c(1L, 5L, 15L, 30L)   # bars ahead to measure forward return
MIN_SIGNALS <- 10L                    # minimum signal count for valid testing
P_THRESHOLD <- 0.05                   # significance level (α)

# has_edge requires ALL three criteria to be met for a given direction+horizon:
#   1. Welch t-test p-value < P_THRESHOLD (mean is directionally better)
#   2. KS test p-value     < P_THRESHOLD (full distribution is different)
#   3. At least MIN_SIGNALS signal candles in this direction


# ── 2. Data loading & validation ──────────────────────────────────────────────

load_signals <- function(path) {
  if (!file.exists(path)) {
    stop(paste0("CSV not found: ", path, "\nRun export_signals_for_r() in Python first."))
  }

  df <- read.csv(path, stringsAsFactors = FALSE)

  required_cols <- c("timestamp", "close_price", "mtf_score", "stf_score", "signal")
  missing <- setdiff(required_cols, colnames(df))
  if (length(missing) > 0) {
    stop(sprintf("Missing columns: %s", paste(missing, collapse = ", ")))
  }

  df$timestamp  <- as.POSIXct(df$timestamp, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  df$signal     <- toupper(trimws(df$signal))

  # Ensure chronological order — critical for forward return computation
  df <- df[order(df$timestamp), ]
  rownames(df) <- NULL

  n_bull <- sum(df$signal == "BULL", na.rm = TRUE)
  n_bear <- sum(df$signal == "BEAR", na.rm = TRUE)
  n_none <- sum(df$signal == "NONE", na.rm = TRUE)

  symbol_label <- if ("symbol" %in% colnames(df)) unique(df$symbol)[1] else "Unknown"

  message(sprintf(
    "Loaded %d candles | %s | BULL: %d  BEAR: %d  NONE: %d | Period: %s → %s",
    nrow(df), symbol_label, n_bull, n_bear, n_none,
    format(min(df$timestamp), "%Y-%m-%d"),
    format(max(df$timestamp), "%Y-%m-%d")
  ))

  if (n_bull < MIN_SIGNALS && n_bear < MIN_SIGNALS) {
    stop(sprintf(
      "Fewer than %d signals in both directions (BULL=%d, BEAR=%d). Not enough data.",
      MIN_SIGNALS, n_bull, n_bear
    ))
  }

  return(df)
}


# ── 3. Forward return computation ─────────────────────────────────────────────
#
# For candle at row t:  fwd_ret_N = (close[t+N] - close[t]) / close[t] × 100
#
# Rows within N of the end get NA (no future data available).
# These are excluded from all statistical tests and visualisations.

compute_forward_returns <- function(df, horizons = HORIZONS) {
  n        <- nrow(df)
  close    <- df$close_price

  for (h in horizons) {
    col_name <- paste0("fwd_ret_", h)
    fwd_close <- c(close[(h + 1):n], rep(NA_real_, h))
    df[[col_name]] <- round((fwd_close - close) / close * 100, 6)
  }

  return(df)
}


# ── 4. Statistical tests ──────────────────────────────────────────────────────
#
# For each (direction, horizon) pair we run:
#
#   Welch's T-test  — parametric, tests the MEAN.
#     BULL: H1: mean(fwd_ret | BULL) > mean(fwd_ret | ALL)  → alternative="greater"
#     BEAR: H1: mean(fwd_ret | BEAR) < mean(fwd_ret | ALL)  → alternative="less"
#   Interpretation: if p < α, the signal's mean return is significantly
#   better (for BULL) or significantly lower (for BEAR) than the baseline.
#
#   Kolmogorov-Smirnov test — non-parametric, tests the full DISTRIBUTION.
#     Two-sided: does the signal's return distribution differ from the baseline?
#     Catches edge differences that the T-test (mean-focused) can miss.
#
#   has_edge: BOTH tests pass AND enough signals AND correct median direction.

run_tests_one <- function(signal_returns, all_returns, direction) {
  n_sig <- sum(!is.na(signal_returns))

  if (n_sig < MIN_SIGNALS) {
    return(list(
      n            = n_sig,
      mean         = NA_real_,
      median       = NA_real_,
      sd           = NA_real_,
      t_stat       = NA_real_,
      t_pvalue     = NA_real_,
      ks_stat      = NA_real_,
      ks_pvalue    = NA_real_,
      has_edge     = FALSE,
      skip_reason  = sprintf("Only %d signals (need %d)", n_sig, MIN_SIGNALS)
    ))
  }

  s <- signal_returns[!is.na(signal_returns)]
  b <- all_returns[!is.na(all_returns)]

  # Welch's T-test (unequal variances — appropriate since group sizes differ greatly)
  alt <- if (direction == "BULL") "greater" else "less"
  tt  <- tryCatch(
    t.test(s, b, alternative = alt, var.equal = FALSE),
    error = function(e) NULL
  )

  # KS test (two-sided — does the distribution shape differ at all?)
  ks  <- tryCatch(
    suppressWarnings(ks.test(s, b)),
    error = function(e) NULL
  )

  t_p  <- if (!is.null(tt)) tt$p.value  else NA_real_
  ks_p <- if (!is.null(ks)) ks$p.value  else NA_real_
  t_st <- if (!is.null(tt)) tt$statistic else NA_real_
  ks_s <- if (!is.null(ks)) ks$statistic else NA_real_

  med <- median(s, na.rm = TRUE)

  # Direction check: BULL needs positive median, BEAR needs negative median
  correct_direction <- if (direction == "BULL") (med > 0) else (med < 0)

  has_edge <- (
    isTRUE(!is.na(t_p))  && t_p  < P_THRESHOLD &&
    isTRUE(!is.na(ks_p)) && ks_p < P_THRESHOLD &&
    correct_direction &&
    n_sig >= MIN_SIGNALS
  )

  list(
    n           = n_sig,
    mean        = round(mean(s, na.rm = TRUE), 4),
    median      = round(med,                   4),
    sd          = round(sd(s, na.rm = TRUE),   4),
    t_stat      = round(unname(t_st),          4),
    t_pvalue    = round(t_p,                   6),
    ks_stat     = round(unname(ks_s),          4),
    ks_pvalue   = round(ks_p,                  6),
    has_edge    = has_edge,
    skip_reason = NULL
  )
}

run_all_tests <- function(df, horizons = HORIZONS) {
  directions <- c("BULL", "BEAR")
  results    <- list()

  for (h in horizons) {
    col     <- paste0("fwd_ret_", h)
    all_ret <- df[[col]]
    results[[as.character(h)]] <- list()

    for (dir in directions) {
      sig_idx <- df$signal == dir
      sig_ret <- df[[col]][sig_idx]
      results[[as.character(h)]][[dir]] <- run_tests_one(sig_ret, all_ret, dir)
    }
  }

  return(results)
}

print_test_summary <- function(results, symbol = "") {
  sep <- strrep("─", 72)
  cat("\n", sep, "\n", sep = "")
  cat(sprintf("  SIGNAL PREDICTIVE POWER TEST  |  %s\n", symbol))
  cat(sep, "\n", sep = "")
  cat(sprintf("  %-6s  %-5s  %7s  %8s  %8s  %8s  %7s  %s\n",
              "Horizon", "Dir", "N", "Median%", "T-p", "KS-p", "Calmar?", "Edge?"))
  cat(sep, "\n", sep = "")

  for (h in names(results)) {
    for (dir in names(results[[h]])) {
      r <- results[[h]][[dir]]
      if (!is.null(r$skip_reason)) {
        cat(sprintf("  %-6s  %-5s  %7s  %8s  %8s  %8s  %7s  SKIP (%s)\n",
                    paste0(h, "b"), dir, r$n, "—", "—", "—", "—", r$skip_reason))
      } else {
        edge_lbl <- if (r$has_edge) "*** YES ***" else "no"
        cat(sprintf("  %-6s  %-5s  %7d  %+7.3f%%  %8.4f  %8.4f  %7s  %s\n",
                    paste0(h, "b"), dir,
                    r$n, r$median,
                    r$t_pvalue, r$ks_pvalue,
                    if (dir == "BULL") ifelse(r$median > 0, "✓", "✗")
                    else               ifelse(r$median < 0, "✓", "✗"),
                    edge_lbl))
      }
    }
  }
  cat(sep, "\n", sep = "")
  cat(sprintf("  α = %.2f | T-test: one-sided | KS-test: two-sided\n", P_THRESHOLD))
  cat("  'Edge' requires: both tests pass AND correct median direction\n")
  cat(sep, "\n\n", sep = "")
}


# ── 5. Visualisation ──────────────────────────────────────────────────────────
#
# Page 1: Forward return violin + box plots, faceted by horizon.
#         Groups: BULL (green) / BEAR (red) / ALL (grey) for each horizon.
#
# Page 2: Density curves — BULL vs ALL and BEAR vs ALL side-by-side.
#         Shaded area highlights the distribution shift (or lack thereof).
#
# Page 3: MTF Score vs 5-bar forward return scatter.
#         Colour by signal, regression line per group.
#
# Page 4: P-value summary table rendered as ggplot2 annotation.

# ── 5a. Violin / box ──────────────────────────────────────────────────────────

make_violin_page <- function(df, horizons, symbol) {
  # Build long-format data with group labels
  rows <- list()
  for (h in horizons) {
    col <- paste0("fwd_ret_", h)
    rows[[length(rows) + 1]] <- data.frame(
      horizon   = paste0(h, " bars"),
      group     = df$signal,
      fwd_ret   = df[[col]],
      stringsAsFactors = FALSE
    )
    # ALL group: duplicate entire series
    rows[[length(rows) + 1]] <- data.frame(
      horizon   = paste0(h, " bars"),
      group     = "ALL",
      fwd_ret   = df[[col]],
      stringsAsFactors = FALSE
    )
  }
  long <- do.call(rbind, rows)
  long <- long[!is.na(long$fwd_ret), ]
  long <- long[long$group %in% c("BULL", "BEAR", "ALL"), ]

  # Clip extreme outliers for visualisation clarity (data still used for tests)
  q_lo <- quantile(long$fwd_ret, 0.01, na.rm = TRUE)
  q_hi <- quantile(long$fwd_ret, 0.99, na.rm = TRUE)
  long$fwd_ret_clip <- pmin(pmax(long$fwd_ret, q_lo), q_hi)

  long$group   <- factor(long$group,   levels = c("BULL", "BEAR", "ALL"))
  long$horizon <- factor(long$horizon, levels = paste0(horizons, " bars"))

  group_colors  <- c("BULL" = "#4CAF50", "BEAR" = "#F44336", "ALL" = "#90A4AE")
  group_fills   <- c("BULL" = "#A5D6A7", "BEAR" = "#FFCDD2", "ALL" = "#ECEFF1")

  ggplot(long, aes(x = group, y = fwd_ret_clip, colour = group, fill = group)) +
    geom_violin(trim = TRUE, alpha = 0.5, linewidth = 0.6) +
    geom_boxplot(width = 0.15, outlier.shape = NA, alpha = 0.8, colour = "grey30") +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.5) +
    facet_wrap(~ horizon, nrow = 1, scales = "free_y") +
    scale_colour_manual(values = group_colors, guide = "none") +
    scale_fill_manual(values   = group_fills,  guide = "none") +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    labs(
      title    = sprintf("Forward Return Distributions by Signal  |  %s", symbol),
      subtitle = "Violin = full distribution  |  Box = IQR + median  |  Dashed = 0% return",
      caption  = "Outliers clipped to 1st–99th percentile for readability. Full data used for tests.",
      x = NULL,
      y = "Forward Return (%)"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title    = element_text(face = "bold"),
      strip.text    = element_text(face = "bold"),
      axis.text.x   = element_text(face = "bold")
    )
}


# ── 5b. Density page ──────────────────────────────────────────────────────────

make_density_page <- function(df, horizons, symbol) {
  # Two columns: BULL vs ALL  |  BEAR vs ALL; rows = horizons
  # Each facet shows density curves for the signal group vs ALL

  make_density_facets <- function(direction, color_sig, color_all = "grey60") {
    rows <- list()
    for (h in horizons) {
      col <- paste0("fwd_ret_", h)
      sig_mask <- df$signal == direction
      rows[[length(rows) + 1]] <- data.frame(
        horizon   = paste0(h, " bars"),
        group     = direction,
        fwd_ret   = df[[col]][sig_mask],
        stringsAsFactors = FALSE
      )
      rows[[length(rows) + 1]] <- data.frame(
        horizon   = paste0(h, " bars"),
        group     = "ALL",
        fwd_ret   = df[[col]],
        stringsAsFactors = FALSE
      )
    }
    long    <- do.call(rbind, rows)
    long    <- long[!is.na(long$fwd_ret), ]
    long$horizon <- factor(long$horizon, levels = paste0(horizons, " bars"))
    long$group   <- factor(long$group,   levels = c(direction, "ALL"))

    colors <- setNames(c(color_sig, color_all), c(direction, "ALL"))

    ggplot(long, aes(x = fwd_ret, colour = group, fill = group)) +
      geom_density(alpha = 0.25, linewidth = 0.8) +
      geom_vline(xintercept = 0, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
      facet_wrap(~ horizon, ncol = 2, scales = "free") +
      scale_colour_manual(values = colors) +
      scale_fill_manual(values   = colors) +
      scale_x_continuous(labels = scales::label_number(suffix = "%")) +
      labs(
        title    = sprintf("%s Signals vs Baseline  |  %s", direction, symbol),
        subtitle = "Shaded area = return density | Dashed = 0%",
        x = "Forward Return (%)", y = "Density",
        colour = "Group", fill = "Group"
      ) +
      theme_minimal(base_size = 11) +
      theme(plot.title  = element_text(face = "bold"),
            strip.text  = element_text(face = "bold"),
            legend.position = "top")
  }

  list(
    bull = make_density_facets("BULL", "#4CAF50"),
    bear = make_density_facets("BEAR", "#F44336")
  )
}


# ── 5c. Score vs return scatter ───────────────────────────────────────────────

make_scatter_page <- function(df, symbol) {
  col <- "fwd_ret_5"
  if (!col %in% colnames(df)) return(NULL)

  sig_df <- df[df$signal %in% c("BULL", "BEAR") & !is.na(df[[col]]), ]
  if (nrow(sig_df) < 5) return(NULL)

  # Clip for visual clarity
  q_lo <- quantile(sig_df[[col]], 0.02, na.rm = TRUE)
  q_hi <- quantile(sig_df[[col]], 0.98, na.rm = TRUE)
  sig_df$fwd_clip <- pmin(pmax(sig_df[[col]], q_lo), q_hi)

  sig_df$signal <- factor(sig_df$signal, levels = c("BULL", "BEAR"))
  colors <- c("BULL" = "#4CAF50", "BEAR" = "#F44336")

  ggplot(sig_df, aes(x = mtf_score, y = fwd_clip, colour = signal)) +
    geom_point(alpha = 0.55, size = 1.8) +
    geom_smooth(method = "lm", formula = y ~ x, se = TRUE, linewidth = 1.2,
                alpha = 0.15) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
    geom_vline(xintercept = 0, linetype = "dotted", colour = "grey70") +
    scale_colour_manual(values = colors) +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    facet_wrap(~ signal, scales = "fixed") +
    labs(
      title    = sprintf("MTF Score vs 5-Bar Forward Return  |  %s", symbol),
      subtitle = "Regression line with 95% CI | Stronger scores should predict larger moves",
      x = "MTF Score at Entry", y = "5-Bar Forward Return (%)",
      colour = "Signal"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          legend.position = "none",
          strip.text = element_text(face = "bold"))
}


# ── 5d. P-value summary table ─────────────────────────────────────────────────

make_pvalue_table <- function(results, symbol) {
  rows <- list()
  for (h in names(results)) {
    for (dir in names(results[[h]])) {
      r <- results[[h]][[dir]]
      skip <- !is.null(r$skip_reason)
      rows[[length(rows) + 1]] <- data.frame(
        Horizon = paste0(h, " bars"),
        Dir     = dir,
        N       = if (skip) r$n else r$n,
        Median  = if (skip) "—" else sprintf("%+.3f%%", r$median),
        T_p     = if (skip) "—" else sprintf("%.4f%s", r$t_pvalue,
                                               ifelse(r$t_pvalue < P_THRESHOLD, " *", "")),
        KS_p    = if (skip) "—" else sprintf("%.4f%s", r$ks_pvalue,
                                               ifelse(r$ks_pvalue < P_THRESHOLD, " *", "")),
        Edge    = if (skip) "SKIP" else if (r$has_edge) "YES ★" else "no",
        stringsAsFactors = FALSE
      )
    }
  }
  tbl <- do.call(rbind, rows)
  colnames(tbl) <- c("Horizon", "Dir", "N", "Median Return", "T-test p", "KS p", "Has Edge")

  # Render as a ggplot2 table annotation (no external packages)
  tbl_long <- tbl
  tbl_long$row_id <- seq_len(nrow(tbl_long))

  header_df <- data.frame(
    x = seq_along(colnames(tbl_long)[-ncol(tbl_long)]),
    y = nrow(tbl_long) + 1.5,
    label = colnames(tbl_long)[-ncol(tbl_long)],
    bold = TRUE,
    stringsAsFactors = FALSE
  )

  ggplot() +
    annotate("text",
             x = rep(seq_len(ncol(tbl)), each = nrow(tbl)),
             y = rep(rev(seq_len(nrow(tbl))), times = ncol(tbl)),
             label = unlist(lapply(tbl, as.character)),
             hjust = 0.5, size = 3.2,
             colour = ifelse(
               rep(tbl$`Has Edge`, times = ncol(tbl)) %in% c("YES ★"), "#2E7D32", "grey20"
             )) +
    annotate("text",
             x = seq_len(ncol(tbl)),
             y = nrow(tbl) + 1.2,
             label = colnames(tbl),
             hjust = 0.5, size = 3.5, fontface = "bold") +
    annotate("segment",
             x = 0.4, xend = ncol(tbl) + 0.5,
             y = nrow(tbl) + 0.7, yend = nrow(tbl) + 0.7,
             colour = "grey50", linewidth = 0.6) +
    scale_x_continuous(limits = c(0.3, ncol(tbl) + 0.5), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.3, nrow(tbl) + 1.8),  expand = c(0, 0)) +
    labs(
      title    = sprintf("Statistical Test Summary  |  %s", symbol),
      subtitle = sprintf("α = %.2f  |  * = significant  |  ★ = has_edge  |  T-test: one-sided, KS: two-sided",
                         P_THRESHOLD)
    ) +
    theme_void(base_size = 11) +
    theme(plot.title    = element_text(face = "bold", hjust = 0.5, margin = margin(b = 4)),
          plot.subtitle = element_text(size = 9,     hjust = 0.5, colour = "grey40"))
}


# ── 5e. PDF writer ────────────────────────────────────────────────────────────

generate_charts <- function(df, results, symbol,
                             horizons  = HORIZONS,
                             pdf_path  = PDF_OUTPUT) {
  pdf(pdf_path, width = 14, height = 8)
  on.exit(dev.off(), add = TRUE)

  # Page 1: Violin + box
  print(make_violin_page(df, horizons, symbol))

  # Page 2: Density — BULL page
  dens <- make_density_page(df, horizons, symbol)
  print(dens$bull)

  # Page 3: Density — BEAR page
  print(dens$bear)

  # Page 4: MTF Score vs 5-bar return scatter
  scatter <- make_scatter_page(df, symbol)
  if (!is.null(scatter)) print(scatter)

  # Page 5: P-value summary table
  print(make_pvalue_table(results, symbol))

  message(sprintf("Report saved → %s", normalizePath(pdf_path, mustWork = FALSE)))
}


# ── 6. JSON export ────────────────────────────────────────────────────────────
#
# Python reads signal_validity.json to decide whether to:
#   - Enable / disable a rule in the live engine
#   - Require ML confidence boosting before firing
#   - Alert the researcher that a signal has lost its edge

export_json <- function(results, df, symbol, output_path = JSON_OUTPUT) {
  # Summarise has_edge across all horizons for each direction
  overall_bull <- any(sapply(results, function(h) {
    r <- h[["BULL"]]; !is.null(r) && isTRUE(r$has_edge)
  }))
  overall_bear <- any(sapply(results, function(h) {
    r <- h[["BEAR"]]; !is.null(r) && isTRUE(r$has_edge)
  }))

  clean_r <- function(r) {
    r$skip_reason <- NULL
    lapply(r, function(x) if (is.numeric(x)) unname(as.numeric(x)) else x)
  }

  horizons_out <- lapply(results, function(h) {
    lapply(h, clean_r)
  })

  output <- list(
    generated_at   = format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"),
    symbol         = symbol,
    n_candles      = nrow(df),
    n_bull_signals = sum(df$signal == "BULL"),
    n_bear_signals = sum(df$signal == "BEAR"),
    period_start   = format(min(df$timestamp), "%Y-%m-%d", tz = "UTC"),
    period_end     = format(max(df$timestamp), "%Y-%m-%d", tz = "UTC"),
    parameters     = list(
      horizons      = HORIZONS,
      p_threshold   = P_THRESHOLD,
      min_signals   = MIN_SIGNALS
    ),
    horizons       = horizons_out,
    overall        = list(
      bull_has_edge = overall_bull,
      bear_has_edge = overall_bear,
      any_edge      = overall_bull || overall_bear
    )
  )

  jsonlite::write_json(output, output_path, pretty = TRUE, auto_unbox = TRUE)
  message(sprintf("JSON output  → %s", normalizePath(output_path, mustWork = FALSE)))
}


# ── 7. Main entry point ───────────────────────────────────────────────────────

run_signal_validation <- function(csv_path   = CSV_PATH,
                                   horizons   = HORIZONS,
                                   pdf_path   = PDF_OUTPUT,
                                   json_path  = JSON_OUTPUT) {
  # 1. Load
  df <- load_signals(csv_path)
  symbol <- if ("symbol" %in% colnames(df)) unique(df$symbol)[1] else "Unknown"

  # 2. Forward returns
  df <- compute_forward_returns(df, horizons = horizons)

  # 3. Statistical tests
  results <- run_all_tests(df, horizons = horizons)
  print_test_summary(results, symbol = symbol)

  # 4. Charts → PDF
  if (!is.null(pdf_path)) {
    generate_charts(df, results, symbol, horizons  = horizons, pdf_path = pdf_path)
  }

  # 5. JSON export
  export_json(results, df, symbol, output_path = json_path)

  invisible(list(df = df, results = results))
}


# ── Run when executed as a script ─────────────────────────────────────────────
if (!interactive()) {
  run_signal_validation()
}
