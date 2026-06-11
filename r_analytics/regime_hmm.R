# =============================================================================
# regime_hmm.R
# R Analytics Layer — Market Regime Classification via Hidden Markov Models
#
# Layer    : R Analytics (offline research engine)
# Question : Do our signals have a statistical edge IN EVERY market condition,
#            or only in specific regimes (e.g., low-volatility uptrends)?
#
# Method   : 3-State Hidden Markov Model (HMM) fitted with depmixS4.
#            Features: log_return (drift) + rolling_volatility_14 (noise).
#            State sequence decoded via the Viterbi algorithm (MAP path).
#            Signal performance is then broken down PER REGIME so Python knows
#            when to trade aggressively and when to stand aside.
#
# Inputs   : ohlcv_export.csv       — export_ohlcv_for_r() in Python
#            signals_history.csv    — export_signals_for_r() in Python (optional)
# Outputs  : regime_analysis.pdf    — price chart + signal performance charts
#            regime_state.json      — current regime, transition matrix, per-regime
#                                     performance (Python reads on startup)
#
# Usage    : Rscript regime_hmm.R
#            — or: source("regime_hmm.R")
#            — or: run_regime_analysis("ohlcv_export.csv", "signals_history.csv")
# =============================================================================


# ── 0. Dependencies ───────────────────────────────────────────────────────────

required_packages <- c("depmixS4", "ggplot2", "scales", "jsonlite", "gridExtra")

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message(sprintf("Installing: %s", pkg))
    install.packages(pkg, repos = "https://cloud.r-project.org", quiet = TRUE)
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}


# ── 1. Configuration ──────────────────────────────────────────────────────────

OHLCV_CSV    <- "ohlcv_export.csv"
SIGNALS_CSV  <- "signals_history.csv"    # optional — skip signal perf if absent
PDF_OUTPUT   <- "regime_analysis.pdf"
JSON_OUTPUT  <- "regime_state.json"

N_STATES     <- 3L      # number of HMM hidden states
N_RESTARTS   <- 8L      # random restarts to avoid local optima
FWD_HORIZON  <- 5L      # bars ahead for signal win-rate calculation
MIN_CANDLES  <- 200L    # minimum candles required for reliable HMM fitting
MIN_OBS_PER_STATE <- 20L  # minimum observations per state after Viterbi

# Regime colour palette (used consistently across all charts)
REGIME_COLORS  <- c("1" = "#4CAF50", "2" = "#FFC107", "3" = "#F44336")
REGIME_FILLS   <- c("1" = "#C8E6C9", "2" = "#FFF9C4", "3" = "#FFCDD2")
SIGNAL_COLORS  <- c("BULL" = "#1565C0", "BEAR" = "#B71C1C")


# ── 2. Data loading ───────────────────────────────────────────────────────────

load_ohlcv <- function(path) {
  if (!file.exists(path)) {
    stop(paste0("OHLCV CSV not found: ", path,
                "\nRun export_ohlcv_for_r() in Python first."))
  }

  df <- read.csv(path, stringsAsFactors = FALSE)

  required_cols <- c("timestamp", "close_price", "volume",
                     "log_return", "rolling_volatility_14")
  missing <- setdiff(required_cols, colnames(df))
  if (length(missing) > 0) {
    stop(sprintf("Missing columns in OHLCV CSV: %s", paste(missing, collapse = ", ")))
  }

  df$timestamp <- as.POSIXct(df$timestamp, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  df           <- df[order(df$timestamp), ]
  rownames(df) <- NULL

  # Drop warmup rows that have NA features (first ~14 candles)
  df_clean <- df[!is.na(df$log_return) & !is.na(df$rolling_volatility_14), ]

  if (nrow(df_clean) < MIN_CANDLES) {
    stop(sprintf("Only %d clean candles (need %d). Fetch more history.",
                 nrow(df_clean), MIN_CANDLES))
  }

  symbol <- if ("symbol" %in% colnames(df)) unique(df$symbol)[1] else "Unknown"
  message(sprintf(
    "OHLCV loaded: %d candles (%d after warmup drop) | %s | %s → %s",
    nrow(df), nrow(df_clean), symbol,
    format(min(df_clean$timestamp), "%Y-%m-%d"),
    format(max(df_clean$timestamp), "%Y-%m-%d")
  ))

  # Return both: full df (for plotting gap) and clean df (for HMM)
  list(full = df, clean = df_clean, symbol = symbol)
}


# ── 3. HMM fitting ────────────────────────────────────────────────────────────
#
# We model two observed Gaussian responses per hidden state:
#   (1) log_return            — captures the drift (trend direction)
#   (2) rolling_volatility_14 — captures the noise level (volatility regime)
#
# Multiple random restarts avoid local optima in the EM algorithm.
# Best fit = highest log-likelihood across all converged starts.

fit_hmm <- function(df_clean, n_states = N_STATES, n_restarts = N_RESTARTS) {
  message(sprintf("Fitting %d-state HMM (%d restarts) ...", n_states, n_restarts))

  model_template <- depmixS4::depmix(
    response = list(log_return ~ 1, rolling_volatility_14 ~ 1),
    data     = df_clean,
    nstates  = n_states,
    family   = list(gaussian(), gaussian())
  )

  best_fit    <- NULL
  best_loglik <- -Inf
  seeds       <- c(42L, 123L, 456L, 789L, 1234L, 9999L, 31415L, 27182L)[seq_len(n_restarts)]

  for (seed in seeds) {
    set.seed(seed)
    fit_attempt <- tryCatch(
      depmixS4::fit(
        model_template,
        verbose    = FALSE,
        emcontrol  = depmixS4::em.control(maxit = 1000, tol = 1e-8, random.start = TRUE)
      ),
      error   = function(e) NULL,
      warning = function(w) invokeRestart("muffleWarning")
    )
    if (!is.null(fit_attempt)) {
      ll <- tryCatch(fit_attempt@logLik, error = function(e) -Inf)
      if (is.finite(ll) && ll > best_loglik) {
        best_loglik <- ll
        best_fit    <- fit_attempt
        message(sprintf("  seed=%d  log-lik=%.2f  [new best]", seed, ll))
      } else {
        message(sprintf("  seed=%d  log-lik=%s", seed,
                        if (is.finite(ll)) sprintf("%.2f", ll) else "failed"))
      }
    }
  }

  if (is.null(best_fit)) {
    stop("HMM failed to converge on all restarts. Try more data or fewer states.")
  }

  message(sprintf("Best fit: log-likelihood = %.4f  (AIC=%.1f)",
                  best_loglik, -2 * best_loglik + 2 * length(depmixS4::getpars(best_fit))))
  return(best_fit)
}


# ── 4. Viterbi decoding ───────────────────────────────────────────────────────
#
# posterior() returns the MAP (most probable) state sequence — this is the
# Viterbi path.  We attach it back to df_clean and also flag candles where
# the model is uncertain (max posterior probability < 0.70).

decode_states <- function(fit, df_clean) {
  post     <- depmixS4::posterior(fit)
  df_out   <- df_clean
  df_out$regime           <- post$state
  df_out$regime_prob_max  <- apply(post[, -1, drop = FALSE], 1, max)
  df_out$regime_uncertain <- df_out$regime_prob_max < 0.70

  # Store per-state posterior columns as post_S1, post_S2, ... post_Sn.
  # depmixS4::posterior() names these columns "S1", "S2", etc.
  post_state_cols <- colnames(post)[colnames(post) != "state"]
  for (col in post_state_cols) {
    df_out[[paste0("post_", col)]] <- post[[col]]
  }

  # Sanity check: each state must have at least MIN_OBS_PER_STATE observations
  state_counts <- table(df_out$regime)
  small_states <- names(state_counts[state_counts < MIN_OBS_PER_STATE])
  if (length(small_states) > 0) {
    message(sprintf(
      "Warning: state(s) %s have fewer than %d observations — consider N_STATES=2.",
      paste(small_states, collapse = ", "), MIN_OBS_PER_STATE
    ))
  }

  return(df_out)
}


# ── 5. Auto-label states ──────────────────────────────────────────────────────
#
# The HMM assigns states 1..N without inherent meaning.  We auto-label them
# by ranking their empirical characteristics:
#
#   Highest mean log_return              → "Bull Trend"
#   Lowest  mean log_return              → "Bear Trend"
#   Remaining (highest mean volatility)  → "High Volatility / Chop"
#
# All downstream code uses the ORIGINAL state numbers (1/2/3); labels are
# purely cosmetic for charts and JSON output.

label_states <- function(df_hmm, n_states = N_STATES) {
  # Empirical means per state (more robust than extracting model parameters)
  state_stats <- aggregate(
    cbind(log_return, rolling_volatility_14) ~ regime,
    data = df_hmm,
    FUN  = mean, na.rm = TRUE
  )
  colnames(state_stats) <- c("state", "mean_return", "mean_volatility")
  state_stats$state <- as.integer(state_stats$state)

  # Sort: first assign Bull (max return) and Bear (min return)
  sorted_by_ret <- state_stats[order(state_stats$mean_return, decreasing = TRUE), ]

  label_map <- rep("Sideways / Chop", n_states)
  names(label_map) <- as.character(sorted_by_ret$state)
  label_map[as.character(sorted_by_ret$state[1])]         <- "Bull Trend"
  label_map[as.character(sorted_by_ret$state[n_states])]  <- "Bear Trend"
  # Middle states (if any) keep "Sideways / Chop"

  list(label_map = label_map, state_stats = state_stats)
}


# ── 6. Empirical transition matrix ────────────────────────────────────────────
#
# Computed from the Viterbi path rather than from model internals.
# Rows = "from" state, columns = "to" state.  Row sums = 1.

compute_transition_matrix <- function(df_hmm, n_states = N_STATES) {
  seq_  <- df_hmm$regime
  n     <- length(seq_)
  mat   <- matrix(0L, nrow = n_states, ncol = n_states,
                  dimnames = list(as.character(1:n_states),
                                  as.character(1:n_states)))
  for (t in seq_len(n - 1)) {
    mat[seq_[t], seq_[t + 1]] <- mat[seq_[t], seq_[t + 1]] + 1L
  }
  # Normalise rows to probabilities; handle all-zero rows (degenerate)
  row_sums <- rowSums(mat)
  trans_prob <- sweep(mat, 1, pmax(row_sums, 1L), FUN = "/")
  return(round(trans_prob, 4))
}


# ── 7. Signal performance per regime ─────────────────────────────────────────
#
# Merges the signals_history.csv (all candles with BULL/BEAR/NONE labels)
# with the HMM-labelled OHLCV, then computes for each (regime, direction):
#   win_rate       : fraction of signals where directional return > 0
#   mean_fwd_ret   : mean N-bar forward return (BULL: raw; BEAR: negated)
#   median_fwd_ret : median forward return
#   n              : number of signal candles in this regime

compute_signal_performance <- function(df_hmm, signals_path, horizon = FWD_HORIZON) {
  if (!file.exists(signals_path)) {
    message(sprintf("signals_history.csv not found at '%s' — skipping signal performance.",
                    signals_path))
    return(NULL)
  }

  sig_df <- read.csv(signals_path, stringsAsFactors = FALSE)
  sig_df$timestamp <- as.POSIXct(sig_df$timestamp,
                                  format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  sig_df <- sig_df[order(sig_df$timestamp), ]

  # Compute N-bar forward return on the signal df (uses Close price series)
  n       <- nrow(sig_df)
  fwd_col <- paste0("fwd_ret_", horizon)
  fwd_cls <- c(sig_df$close_price[(horizon + 1):n], rep(NA_real_, horizon))
  sig_df[[fwd_col]] <- (fwd_cls - sig_df$close_price) / sig_df$close_price * 100

  # Merge: attach HMM regime to each candle by nearest timestamp (tolerance = 1 min)
  # Use a simple nearest-match merge on sorted timestamps
  hmm_sub <- df_hmm[, c("timestamp", "regime")]

  merged <- merge(sig_df, hmm_sub, by = "timestamp", all.x = TRUE)

  # Fill any unmatched rows by forward-filling the regime (covers slight timestamp drift)
  merged <- merged[order(merged$timestamp), ]
  regime_vals <- merged$regime
  for (i in which(is.na(regime_vals))) {
    if (i > 1) regime_vals[i] <- regime_vals[i - 1]
  }
  merged$regime <- regime_vals

  # Filter to BULL and BEAR signal candles only
  signal_df <- merged[merged$signal %in% c("BULL", "BEAR") &
                        !is.na(merged[[fwd_col]]) &
                        !is.na(merged$regime), ]

  if (nrow(signal_df) == 0) {
    message("No matched signal candles found after merge.")
    return(NULL)
  }

  # Compute directional forward return:
  #   BULL: positive direction is UP  → fwd_ret as-is
  #   BEAR: positive direction is DOWN → negate fwd_ret
  signal_df$dir_fwd_ret <- ifelse(signal_df$signal == "BULL",
                                   signal_df[[fwd_col]],
                                   -signal_df[[fwd_col]])

  # Summarise per (regime, signal)
  perf <- do.call(rbind, lapply(split(signal_df,
                                      list(signal_df$regime, signal_df$signal),
                                      drop = TRUE), function(sub) {
    dir <- sub$signal[1]
    reg <- sub$regime[1]
    fwd <- sub$dir_fwd_ret
    n   <- sum(!is.na(fwd))
    if (n == 0) return(NULL)
    data.frame(
      regime         = reg,
      direction      = dir,
      n              = n,
      win_rate       = round(mean(fwd > 0, na.rm = TRUE), 4),
      mean_fwd_ret   = round(mean(fwd, na.rm = TRUE),     4),
      median_fwd_ret = round(median(fwd, na.rm = TRUE),   4),
      sd_fwd_ret     = round(sd(fwd, na.rm = TRUE),       4),
      stringsAsFactors = FALSE
    )
  }))

  rownames(perf) <- NULL
  return(perf)
}


# ── 8. Visualisations ─────────────────────────────────────────────────────────

# Helper: compute consecutive regime segments for geom_rect() shading
get_regime_segments <- function(df) {
  n   <- nrow(df)
  rle_reg <- rle(df$regime)
  ends   <- cumsum(rle_reg$lengths)
  starts <- c(1L, ends[-length(ends)] + 1L)
  data.frame(
    xmin   = df$timestamp[starts],
    xmax   = df$timestamp[ends],
    regime = as.character(rle_reg$values),
    stringsAsFactors = FALSE
  )
}

# Page 1: Price chart with regime background shading ─────────────────────────
make_price_chart <- function(df_hmm, label_map, symbol) {
  segs <- get_regime_segments(df_hmm)
  segs$label <- label_map[segs$regime]

  ggplot() +
    geom_rect(data = segs,
              aes(xmin = xmin, xmax = xmax,
                  ymin = -Inf, ymax = Inf,
                  fill = regime),
              alpha = 0.20) +
    geom_line(data = df_hmm,
              aes(x = timestamp, y = close_price),
              colour = "grey20", linewidth = 0.5) +
    scale_fill_manual(
      values = REGIME_FILLS,
      labels = label_map,
      name   = "Regime"
    ) +
    scale_y_continuous(labels = scales::label_number()) +
    scale_x_datetime(date_labels = "%b %Y", date_breaks = "3 months") +
    labs(
      title    = sprintf("Price History with HMM Regime Background  |  %s", symbol),
      subtitle = sprintf("%d-state HMM  |  features: log_return + rolling_volatility_14",
                         N_STATES),
      x = NULL, y = "Close Price"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          legend.position = "bottom",
          axis.text.x = element_text(angle = 30, hjust = 1))
}

# Page 2: Rolling volatility with regime colouring ───────────────────────────
make_volatility_chart <- function(df_hmm, label_map, symbol) {
  df_hmm$regime_label <- label_map[as.character(df_hmm$regime)]

  ggplot(df_hmm, aes(x = timestamp, y = rolling_volatility_14, colour = as.character(regime))) +
    geom_line(linewidth = 0.5, alpha = 0.85) +
    scale_colour_manual(values = REGIME_COLORS, labels = label_map, name = "Regime") +
    scale_x_datetime(date_labels = "%b %Y", date_breaks = "3 months") +
    scale_y_continuous(labels = scales::label_number()) +
    labs(
      title    = sprintf("Rolling Volatility (14-bar σ of log-returns)  |  %s", symbol),
      subtitle = "Each colour = HMM regime assignment for that candle",
      x = NULL, y = "Rolling Volatility (σ)"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          legend.position = "bottom",
          axis.text.x = element_text(angle = 30, hjust = 1))
}

# Page 3: Regime distribution (log-return density per state) ─────────────────
make_regime_density_chart <- function(df_hmm, label_map, symbol) {
  df_hmm$regime_label <- factor(
    label_map[as.character(df_hmm$regime)],
    levels = unique(label_map)
  )

  ggplot(df_hmm, aes(x = log_return, fill = as.character(regime),
                      colour = as.character(regime))) +
    geom_density(alpha = 0.40, linewidth = 0.7) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.5) +
    scale_fill_manual(values   = REGIME_COLORS, labels = label_map, name = "Regime") +
    scale_colour_manual(values = REGIME_COLORS, labels = label_map, name = "Regime") +
    scale_x_continuous(labels = scales::label_percent(accuracy = 0.01)) +
    labs(
      title    = sprintf("Log-Return Distribution per Regime  |  %s", symbol),
      subtitle = "Overlapping densities show how each regime's return profile differs",
      x = "Log Return (per candle)", y = "Density"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"), legend.position = "bottom")
}

# Page 4: Signal win-rate and mean return by regime ───────────────────────────
make_signal_performance_chart <- function(perf_df, label_map, symbol) {
  if (is.null(perf_df) || nrow(perf_df) == 0) {
    return(ggplot() +
             annotate("text", x = 0.5, y = 0.5,
                      label = "signals_history.csv not found or no matched signals.",
                      size = 5, colour = "grey50") +
             theme_void())
  }

  perf_df$regime_label <- label_map[as.character(perf_df$regime)]
  perf_df$regime_label <- factor(perf_df$regime_label,
                                  levels = unique(label_map[order(as.integer(names(label_map)))]))
  perf_df$direction <- factor(perf_df$direction, levels = c("BULL", "BEAR"))

  p_wr <- ggplot(perf_df, aes(x = regime_label, y = win_rate * 100,
                               fill = direction)) +
    geom_col(position = "dodge", width = 0.65, colour = "white") +
    geom_hline(yintercept = 50, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
    geom_text(aes(label = sprintf("n=%d", n)),
              position = position_dodge(width = 0.65),
              vjust = -0.4, size = 3, colour = "grey30") +
    scale_fill_manual(values = SIGNAL_COLORS) +
    scale_y_continuous(limits = c(0, 100),
                       labels = scales::label_number(suffix = "%")) +
    labs(
      title    = sprintf("Signal Win Rate by Regime  |  %s", symbol),
      subtitle = sprintf("%d-bar directional win rate  |  dashed = random chance (50%%)",
                         FWD_HORIZON),
      x = "Regime", y = "Win Rate (%)", fill = "Signal"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"), legend.position = "top")

  p_ret <- ggplot(perf_df, aes(x = regime_label, y = mean_fwd_ret,
                                fill = direction)) +
    geom_col(position = "dodge", width = 0.65, colour = "white") +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey40", linewidth = 0.5) +
    scale_fill_manual(values = SIGNAL_COLORS) +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    labs(
      title    = NULL,
      subtitle = sprintf("Mean directional %d-bar forward return per regime", FWD_HORIZON),
      x = "Regime", y = "Mean Directional Return (%)", fill = "Signal"
    ) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "top")

  gridExtra::grid.arrange(p_wr, p_ret, ncol = 2,
    top = grid::textGrob(
      sprintf("Signal Performance by Regime  |  %s", symbol),
      gp = grid::gpar(fontsize = 13, fontface = "bold")
    )
  )
}

# Page 5: Regime state statistics summary ─────────────────────────────────────
make_regime_stats_chart <- function(state_stats, trans_mat, df_hmm, label_map, symbol) {
  n_states  <- nrow(state_stats)

  # Augment with % time spent per state and current regime
  n_total   <- nrow(df_hmm)
  pct_time  <- round(table(df_hmm$regime) / n_total * 100, 1)
  state_stats$pct_time  <- as.numeric(pct_time[as.character(state_stats$state)])
  state_stats$label     <- label_map[as.character(state_stats$state)]
  state_stats$mean_return_pct <- round(state_stats$mean_return * 100, 4)

  # Build text table
  tbl <- data.frame(
    State      = state_stats$state,
    Label      = state_stats$label,
    "Mean Ret" = sprintf("%+.4f%%", state_stats$mean_return_pct),
    "Mean Vol" = sprintf("%.6f", state_stats$mean_volatility),
    "% Time"   = sprintf("%.1f%%", state_stats$pct_time),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )

  # Transition matrix table
  trans_rows <- as.data.frame(trans_mat)
  trans_rows$From  <- paste0("→ From State ", rownames(trans_rows))
  trans_melt <- data.frame(
    From   = rep(trans_rows$From, ncol(trans_mat)),
    To     = rep(paste0("To ", 1:ncol(trans_mat)), each = nrow(trans_mat)),
    Prob   = as.vector(as.matrix(trans_mat)),
    stringsAsFactors = FALSE
  )

  p_heat <- ggplot(trans_melt, aes(x = To, y = From, fill = Prob)) +
    geom_tile(colour = "white", linewidth = 0.8) +
    geom_text(aes(label = sprintf("%.3f", Prob)), size = 4.5) +
    scale_fill_gradient(low = "white", high = "#1565C0", limits = c(0, 1),
                        name = "Prob.") +
    scale_x_discrete(
      labels = function(x) paste0(x, "\n(", label_map[gsub("To ", "", x)], ")")
    ) +
    scale_y_discrete(
      labels = function(y) gsub("→ From State ", "From ", y)
    ) +
    labs(
      title    = sprintf("Transition Probability Matrix  |  %s", symbol),
      subtitle = "P(next regime | current regime) — empirical from Viterbi path",
      x = "Next State", y = "Current State"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          axis.text  = element_text(size = 9))

  return(p_heat)
}

# PDF writer ──────────────────────────────────────────────────────────────────
generate_charts <- function(df_hmm, label_map, state_stats, trans_mat,
                             perf_df, symbol, pdf_path = PDF_OUTPUT) {
  pdf(pdf_path, width = 14, height = 8)
  on.exit(dev.off(), add = TRUE)

  print(make_price_chart(df_hmm, label_map, symbol))
  print(make_volatility_chart(df_hmm, label_map, symbol))
  print(make_regime_density_chart(df_hmm, label_map, symbol))
  make_signal_performance_chart(perf_df, label_map, symbol)
  print(make_regime_stats_chart(state_stats, trans_mat, df_hmm, label_map, symbol))

  message(sprintf("PDF saved → %s", normalizePath(pdf_path, mustWork = FALSE)))
}


# ── 9. JSON export ────────────────────────────────────────────────────────────
#
# Python reads regime_state.json on startup.  Key fields it uses:
#   current_regime.label         → log in the execution engine
#   signal_performance           → per-regime win rates for risk scaling
#   trading_recommendation       → simple flag: trade aggressively or not

export_json <- function(df_hmm, label_map, state_stats, trans_mat,
                         perf_df, symbol, output_path = JSON_OUTPUT) {

  # Current regime = last N candles where the state was stable
  current_state     <- tail(df_hmm$regime, 1)
  current_label     <- label_map[as.character(current_state)]
  current_run       <- rev(rle(rev(df_hmm$regime))$lengths)[1]

  # Last-bar posterior probabilities — P(state=k | all observations up to T)
  last_idx <- nrow(df_hmm)
  post_by_state <- setNames(
    lapply(seq_len(N_STATES), function(s) {
      col <- paste0("post_S", s)
      if (col %in% colnames(df_hmm)) round(df_hmm[[col]][last_idx], 6) else NA_real_
    }),
    as.character(seq_len(N_STATES))
  )
  post_by_state <- Filter(function(x) !is.na(x), post_by_state)

  posterior_prob_max <- if (length(post_by_state) > 0) max(unlist(post_by_state)) else NA_real_

  # trend_regime_ids: state IDs that carry directional trend (Bull or Bear),
  # i.e. every state NOT labeled as Sideways/Chop.
  # Python uses these to compute P_trend = max posterior over trend states.
  trend_ids <- sort(as.integer(
    names(label_map)[!grepl("Sideways|Chop", label_map, ignore.case = TRUE)]
  ))

  # Regime definitions
  regime_defs <- lapply(seq_len(N_STATES), function(s) {
    ss <- state_stats[state_stats$state == s, ]
    n_total <- nrow(df_hmm)
    list(
      label            = label_map[as.character(s)],
      mean_log_return  = round(ss$mean_return,    6),
      mean_log_ret_pct = round(ss$mean_return * 100, 4),
      mean_volatility  = round(ss$mean_volatility, 6),
      pct_time         = round(sum(df_hmm$regime == s) / n_total * 100, 1)
    )
  })
  names(regime_defs) <- as.character(seq_len(N_STATES))

  # Signal performance per regime
  perf_out <- NULL
  if (!is.null(perf_df)) {
    perf_out <- list(BULL = list(), BEAR = list())
    for (dir in c("BULL", "BEAR")) {
      sub <- perf_df[perf_df$direction == dir, ]
      for (i in seq_len(nrow(sub))) {
        r   <- sub[i, ]
        key <- as.character(r$regime)
        perf_out[[dir]][[key]] <- list(
          regime_label   = label_map[key],
          n              = r$n,
          win_rate       = r$win_rate,
          mean_fwd_ret   = r$mean_fwd_ret,
          median_fwd_ret = r$median_fwd_ret
        )
      }
    }
  }

  # Trading recommendation logic
  # Identify which regime shows the best BULL win-rate (proxy for "easy market")
  best_regime_for_bull <- NULL
  if (!is.null(perf_df)) {
    bull_perf <- perf_df[perf_df$direction == "BULL", ]
    if (nrow(bull_perf) > 0) {
      best_regime_for_bull <- bull_perf$regime[which.max(bull_perf$win_rate)]
    }
  }
  trade_aggressively <- (!is.null(best_regime_for_bull) &&
                           current_state == best_regime_for_bull) ||
                          grepl("Bull", current_label, fixed = TRUE)

  recommendation <- list(
    current_regime_label = current_label,
    current_regime_id    = current_state,
    consecutive_candles  = current_run,
    trade_aggressively   = trade_aggressively,
    reasoning            = if (trade_aggressively)
      sprintf("Regime '%s' shows historically favourable signal performance.", current_label)
    else
      sprintf("Regime '%s' shows reduced signal performance — consider tighter risk.", current_label)
  )

  # Clean transition matrix for JSON (convert matrix to nested list)
  trans_list <- lapply(seq_len(nrow(trans_mat)), function(i) {
    as.list(round(as.numeric(trans_mat[i, ]), 4))
  })
  names(trans_list) <- rownames(trans_mat)
  for (i in names(trans_list)) {
    names(trans_list[[i]]) <- colnames(trans_mat)
  }

  output <- list(
    generated_at             = format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"),
    symbol                   = symbol,
    n_candles_fitted         = nrow(df_hmm),
    n_states                 = N_STATES,
    fwd_horizon_bars         = FWD_HORIZON,
    current_regime           = list(
      id                       = current_state,
      label                    = current_label,
      last_n_candles_in_regime = current_run,
      posterior_prob           = if (!is.na(posterior_prob_max)) round(posterior_prob_max, 6) else NULL,
      posterior_by_state       = if (length(post_by_state) > 0) post_by_state else NULL
    ),
    trend_regime_ids         = as.list(trend_ids),
    regime_definitions       = regime_defs,
    transition_matrix        = trans_list,
    signal_performance       = perf_out,
    trading_recommendation   = recommendation
  )

  jsonlite::write_json(output, output_path, pretty = TRUE, auto_unbox = TRUE)
  message(sprintf("JSON  → %s", normalizePath(output_path, mustWork = FALSE)))
}


# ── 10. Console summary ───────────────────────────────────────────────────────

print_summary <- function(df_hmm, label_map, state_stats, trans_mat, symbol) {
  sep <- strrep("─", 64)
  current_state <- tail(df_hmm$regime, 1)
  n_total       <- nrow(df_hmm)

  cat("\n", sep, "\n", sep = "")
  cat(sprintf("  HMM REGIME ANALYSIS  |  %s\n", symbol))
  cat(sep, "\n", sep = "")
  cat(sprintf("  %-4s  %-22s  %10s  %12s  %8s\n",
              "ID", "Label", "Mean Ret%", "Mean Vol", "% Time"))
  cat(sep, "\n", sep = "")
  for (i in seq_len(N_STATES)) {
    ss    <- state_stats[state_stats$state == i, ]
    pct_t <- round(sum(df_hmm$regime == i) / n_total * 100, 1)
    active <- if (current_state == i) " ← CURRENT" else ""
    cat(sprintf("  %-4d  %-22s  %+9.4f%%  %12.6f  %7.1f%%%s\n",
                i, label_map[as.character(i)],
                ss$mean_return * 100, ss$mean_volatility, pct_t, active))
  }
  cat(sep, "\n", sep = "")
  cat("  TRANSITION MATRIX (row = current state, col = next state)\n")
  cat(sprintf("  %8s", ""))
  for (j in 1:N_STATES) cat(sprintf("  → St.%-2d", j))
  cat("\n")
  for (i in 1:N_STATES) {
    cat(sprintf("  From St.%d", i))
    for (j in 1:N_STATES) cat(sprintf("  %7.3f", trans_mat[i, j]))
    cat("\n")
  }
  cat(sep, "\n", sep = "")
  cat(sprintf("  Current regime: State %d — '%s'\n", current_state,
              label_map[as.character(current_state)]))
  cat(sep, "\n\n", sep = "")
}


# ── 11. Main entry point ──────────────────────────────────────────────────────

run_regime_analysis <- function(ohlcv_path   = OHLCV_CSV,
                                 signals_path = SIGNALS_CSV,
                                 pdf_path     = PDF_OUTPUT,
                                 json_path    = JSON_OUTPUT) {

  # 1. Load OHLCV
  ohlcv   <- load_ohlcv(ohlcv_path)
  df_full <- ohlcv$full
  df_clean <- ohlcv$clean
  symbol   <- ohlcv$symbol

  # 2. Fit HMM
  fit <- fit_hmm(df_clean, n_states = N_STATES, n_restarts = N_RESTARTS)

  # 3. Viterbi decoding
  df_hmm <- decode_states(fit, df_clean)

  # 4. Auto-label states
  labelling  <- label_states(df_hmm, N_STATES)
  label_map  <- labelling$label_map
  state_stats <- labelling$state_stats

  # 5. Transition matrix
  trans_mat <- compute_transition_matrix(df_hmm, N_STATES)

  # 6. Signal performance per regime (optional — needs signals_history.csv)
  perf_df <- compute_signal_performance(df_hmm, signals_path, horizon = FWD_HORIZON)

  # 7. Console output
  print_summary(df_hmm, label_map, state_stats, trans_mat, symbol)

  if (!is.null(perf_df)) {
    cat("  SIGNAL PERFORMANCE PER REGIME\n")
    sep <- strrep("─", 64)
    cat(sep, "\n", sep = "")
    cat(sprintf("  %-6s  %-5s  %6s  %10s  %10s\n",
                "Regime", "Dir", "N", "Win Rate", "Mean Ret%"))
    cat(sep, "\n", sep = "")
    for (i in seq_len(nrow(perf_df))) {
      r <- perf_df[i, ]
      cat(sprintf("  %-6s  %-5s  %6d  %9.1f%%  %+9.3f%%\n",
                  paste0(r$regime, " (", label_map[as.character(r$regime)], ")"),
                  r$direction, r$n,
                  r$win_rate * 100, r$mean_fwd_ret))
    }
    cat(sep, "\n\n", sep = "")
  }

  # 8. Charts → PDF
  if (!is.null(pdf_path)) {
    generate_charts(df_hmm, label_map, state_stats, trans_mat,
                    perf_df, symbol, pdf_path = pdf_path)
  }

  # 9. JSON export
  export_json(df_hmm, label_map, state_stats, trans_mat,
              perf_df, symbol, output_path = json_path)

  invisible(list(df_hmm = df_hmm, label_map = label_map,
                 trans_mat = trans_mat, perf_df = perf_df))
}


# ── Run when executed as a script ─────────────────────────────────────────────
if (!interactive()) {
  run_regime_analysis()
}
