# =============================================================================
# robust_optimizer.R
# R Analytics Layer — Robust TP/SL Optimization via 2D Surface Smoothing
#
# Layer    : R Analytics (offline research engine)
# Problem  : A raw grid-search peak is a single (tp, sl) spike that may be
#            a statistical artefact of the specific historical sample — it
#            "fits" the past but collapses in live trading (curve-fitting).
# Solution : Apply 2D LOESS smoothing to the risk-adjusted performance surface.
#            The robust optimum is the *centroid* of the smoothed plateau —
#            the neighbourhood of parameters that performs consistently well
#            rather than a single lucky maximum.
#
# Input    : grid_results.csv  — produced by export_grid_for_r() in Python
# Outputs  : tpsl_heatmap.pdf  — raw vs smoothed surface (ggplot2)
#            optimal_tpsl.json — robust TP/SL for Python ingestion
#
# Usage    : Rscript robust_optimizer.R
#            — or interactively: source("robust_optimizer.R")
#            — or with custom paths:
#              run_robust_optimization("grid_results.csv", direction = "BOTH")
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

CSV_PATH    <- "grid_results.csv"
PDF_OUTPUT  <- "tpsl_heatmap.pdf"
JSON_OUTPUT <- "optimal_tpsl.json"

# --- Filters applied BEFORE any analysis ---
MIN_TRADES       <- 30      # combinations with fewer closed trades are excluded
MAX_DD_FILTER    <- 20.0    # exclude any combo with max drawdown > this %
MIN_WIN_RATE     <- 35.0    # exclude degenerate strategies

# --- Surface smoothing ---
# LOESS span: fraction of data used for each local fit.
# Higher = smoother surface, lower = closer to raw data.
# Recommended range: 0.40 (preserve detail) to 0.75 (very smooth).
# Start at 0.50; increase if the plateau is too "spiky".
LOESS_SPAN   <- 0.50

# --- Plateau definition ---
# A grid cell belongs to the plateau if its smoothed value is within this
# fraction of the maximum smoothed value.
# 0.80 = within 20% of peak → finds a "broad" plateau
# 0.90 = within 10% of peak → finds a "narrow" peak (more aggressive)
PLATEAU_THRESHOLD <- 0.80

# --- Fine prediction grid resolution ---
GRID_RESOLUTION <- 200L   # NxN grid for smooth surface visualisation


# ── 2. Data loading & validation ──────────────────────────────────────────────

load_grid <- function(path) {
  if (!file.exists(path)) {
    stop(paste0(
      "CSV not found: ", path, "\n",
      "Run export_grid_for_r() in Python first."
    ))
  }

  df <- read.csv(path, stringsAsFactors = FALSE)

  required_cols <- c("tp_pct", "sl_pct", "direction",
                     "net_pnl_pct", "max_drawdown_pct",
                     "win_rate", "total_trades", "profit_factor")
  missing <- setdiff(required_cols, colnames(df))
  if (length(missing) > 0) {
    stop(sprintf("Missing columns: %s\nCheck export_grid_for_r() schema.",
                 paste(missing, collapse = ", ")))
  }

  # Sanitise Inf / NaN that Python may produce for profit_factor
  df$profit_factor <- ifelse(!is.finite(df$profit_factor), 99.0, df$profit_factor)

  message(sprintf(
    "Grid loaded: %d rows | directions: %s | TP range: [%.2f, %.2f] | SL range: [%.2f, %.2f]",
    nrow(df),
    paste(sort(unique(df$direction)), collapse = "/"),
    min(df$tp_pct), max(df$tp_pct),
    min(df$sl_pct), max(df$sl_pct)
  ))

  return(df)
}


# ── 3. Filter & risk-adjusted metric ─────────────────────────────────────────
#
# Calmar proxy: net_pnl_pct / max_drawdown_pct
# Intuitively: "how many percent did I earn per percent I risked losing?"
# A strategy earning 30% with a 10% max DD scores 3.0 — better than one
# earning 50% with a 30% DD (score 1.67).
#
# We floor max_drawdown_pct at 0.1 to prevent division-by-zero on zero-DD
# combinations (artefacts from tiny trade counts).

compute_calmar_proxy <- function(df) {
  df_f <- df[
    df$total_trades    >= MIN_TRADES    &
    df$max_drawdown_pct < MAX_DD_FILTER &
    df$win_rate         > MIN_WIN_RATE,
  ]

  n_removed <- nrow(df) - nrow(df_f)
  if (n_removed > 0) {
    message(sprintf(
      "Filter removed %d / %d combos  (min_trades=%d, max_dd<%.0f%%, win_rate>%.0f%%)",
      n_removed, nrow(df), MIN_TRADES, MAX_DD_FILTER, MIN_WIN_RATE
    ))
  }

  if (nrow(df_f) < 6) {
    stop(sprintf(
      "Only %d rows survive filtering — not enough for LOESS smoothing.\n%s",
      nrow(df_f),
      "Loosen MIN_TRADES / MAX_DD_FILTER / MIN_WIN_RATE or expand the grid."
    ))
  }

  dd_floor        <- pmax(df_f$max_drawdown_pct, 0.1)
  df_f$calmar     <- df_f$net_pnl_pct / dd_floor

  # Also track the raw Python metric score for comparison
  if ("score" %in% colnames(df_f)) {
    df_f$raw_score <- df_f$score
  } else {
    df_f$raw_score <- df_f$calmar
  }

  return(df_f)
}


# ── 4. 2D LOESS smoothing ─────────────────────────────────────────────────────
#
# loess(y ~ x1 + x2) fits a locally weighted polynomial regression in 2D.
# The key parameter is `span` — the fraction of data points used in each
# local neighbourhood.  Higher span = more smoothing = less chance of
# fitting to noise.
#
# We then predict on a fine NxN grid to get a smooth continuous surface.
# This is what gets visualised as the heatmap and used for plateau finding.

smooth_surface <- function(df_dir, response_col = "calmar",
                            span = LOESS_SPAN, resolution = GRID_RESOLUTION) {

  # Fit 2D LOESS on the observed (possibly irregular) grid points
  formula_str <- sprintf("%s ~ tp_pct + sl_pct", response_col)
  fit <- tryCatch(
    loess(as.formula(formula_str), data = df_dir,
          span      = span,
          degree    = 2,          # locally quadratic — captures curvature
          normalize = TRUE,       # normalise predictors to [0,1] internally
          control   = loess.control(surface = "interpolate",
                                    statistics = "approximate",
                                    trace.hat  = "approximate")),
    error = function(e) {
      # Fall back to degree=1 (locally linear) if degree=2 fails on sparse data
      message(sprintf("LOESS degree=2 failed (%s), retrying with degree=1.", e$message))
      loess(as.formula(formula_str), data = df_dir,
            span = min(span + 0.15, 0.95), degree = 1, normalize = TRUE)
    }
  )

  # Build fine prediction grid spanning the observed TP/SL ranges
  tp_seq  <- seq(min(df_dir$tp_pct), max(df_dir$tp_pct), length.out = resolution)
  sl_seq  <- seq(min(df_dir$sl_pct), max(df_dir$sl_pct), length.out = resolution)
  pred_grid <- expand.grid(tp_pct = tp_seq, sl_pct = sl_seq)

  pred_vals          <- predict(fit, newdata = pred_grid)
  pred_grid$smoothed <- as.numeric(pred_vals)

  # Raw: join observed values onto the same frame for side-by-side comparison
  raw_grid <- df_dir[, c("tp_pct", "sl_pct", response_col)]
  colnames(raw_grid)[3] <- "raw_value"

  list(
    fit       = fit,
    pred_grid = pred_grid,
    raw_grid  = raw_grid,
    span_used = span
  )
}


# ── 5. Robust optimum via plateau centroid ───────────────────────────────────
#
# Algorithm:
#   1. Find max of the smoothed surface.
#   2. Mark all cells where smoothed >= PLATEAU_THRESHOLD × max as "plateau".
#   3. Robust optimum = weighted centroid of the plateau, weighted by the
#      smoothed value (so cells closer to the peak contribute more).
#   4. Snap to the nearest OBSERVED grid point so Python gets a tested value.

find_robust_optimum <- function(surface, df_dir,
                                 threshold = PLATEAU_THRESHOLD) {

  pred_grid <- surface$pred_grid

  # Remove cells where LOESS extrapolated to NA (edges of convex hull)
  valid <- pred_grid[!is.na(pred_grid$smoothed), ]
  if (nrow(valid) == 0) {
    stop("All LOESS predictions are NA — try a larger LOESS span.")
  }

  peak_val <- max(valid$smoothed, na.rm = TRUE)
  plateau  <- valid[valid$smoothed >= threshold * peak_val, ]

  if (nrow(plateau) == 0) {
    # Degenerate: no cell meets threshold — return the single maximum
    message("Warning: no plateau found at threshold ", threshold,
            ". Returning raw LOESS maximum.")
    plateau <- valid[which.max(valid$smoothed), ]
  }

  # Weighted centroid — cells closer to the peak pull harder
  w           <- plateau$smoothed - min(plateau$smoothed, na.rm = TRUE)
  w           <- w + 1e-9  # floor to avoid all-zero weights
  robust_tp   <- weighted.mean(plateau$tp_pct, w)
  robust_sl   <- weighted.mean(plateau$sl_pct, w)

  # Snap centroid to the nearest OBSERVED (tested) grid point
  dists   <- sqrt((df_dir$tp_pct - robust_tp)^2 + (df_dir$sl_pct - robust_sl)^2)
  nearest <- df_dir[which.min(dists), ]

  # Also find the raw best (highest calmar, no smoothing) for comparison
  raw_best <- df_dir[which.max(df_dir$calmar), ]

  list(
    robust_tp_pct    = round(robust_tp,              4),
    robust_sl_pct    = round(robust_sl,              4),
    snapped_tp_pct   = round(nearest$tp_pct,         4),
    snapped_sl_pct   = round(nearest$sl_pct,         4),
    smoothed_calmar  = round(predict(surface$fit,
                                     data.frame(tp_pct = robust_tp,
                                                sl_pct = robust_sl)), 4),
    peak_calmar      = round(peak_val,                4),
    plateau_size     = nrow(plateau),
    plateau_fraction = round(nrow(plateau) / nrow(valid), 3),
    raw_best_tp      = round(raw_best$tp_pct,         4),
    raw_best_sl      = round(raw_best$sl_pct,         4),
    raw_best_calmar  = round(raw_best$calmar,          4),
    n_valid_combos   = nrow(df_dir),
    plateau          = plateau   # kept for charting; stripped before JSON
  )
}


# ── 6. Visualisation with ggplot2 ─────────────────────────────────────────────
#
# Each direction gets one PDF page with two panels side-by-side:
#   Left  — raw Calmar proxy heatmap (geom_tile from observed grid points)
#   Right — smoothed surface (geom_tile from LOESS predictions on fine grid)
#           + plateau boundary (geom_contour) + robust and raw optima marked.
#
# Color scale: viridis "plasma" (perceptually uniform, B&W-print friendly).

make_direction_page <- function(surface, optimum, direction_label,
                                 threshold = PLATEAU_THRESHOLD) {

  raw_df    <- surface$raw_grid
  pred_df   <- surface$pred_grid
  peak_val  <- max(pred_df$smoothed, na.rm = TRUE)
  plat_cut  <- threshold * peak_val

  # ── Left panel: raw Calmar heatmap ─────────────────────────────────────────
  p_raw <- ggplot(raw_df, aes(x = tp_pct, y = sl_pct, fill = raw_value)) +
    geom_tile() +
    geom_point(data = data.frame(
                 tp_pct = optimum$raw_best_tp,
                 sl_pct = optimum$raw_best_sl),
               shape = 4, size = 4, colour = "white", stroke = 1.5) +
    scale_fill_viridis_c(option = "plasma", name = "Calmar\nProxy",
                          na.value = "grey30") +
    scale_x_continuous(labels = scales::label_number(suffix = "%")) +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    labs(
      title    = sprintf("Raw Surface  |  %s", direction_label),
      subtitle = sprintf("x = raw best (TP=%.2f%%, SL=%.2f%%)",
                         optimum$raw_best_tp, optimum$raw_best_sl),
      x = "Take-Profit %",
      y = "Stop-Loss %"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title    = element_text(face = "bold"),
      legend.position = "right"
    )

  # ── Right panel: smoothed surface + plateau + robust optimum ───────────────

  # Plateau boundary: draw a contour line at the threshold level
  # geom_contour needs the z values to be on a regular grid
  p_smooth <- ggplot(pred_df, aes(x = tp_pct, y = sl_pct)) +
    # Smoothed surface tiles
    geom_tile(aes(fill = smoothed)) +
    # Plateau boundary — one contour at the threshold cut level
    geom_contour(aes(z = smoothed),
                 breaks  = plat_cut,
                 colour  = "white",
                 linewidth = 0.9,
                 linetype  = "dashed") +
    # Raw best (spike peak) — white X
    geom_point(data = data.frame(
                 tp_pct = optimum$raw_best_tp,
                 sl_pct = optimum$raw_best_sl),
               shape = 4, size = 4, colour = "white", stroke = 1.8) +
    # Robust centroid — filled circle with outline
    geom_point(data = data.frame(
                 tp_pct = optimum$robust_tp_pct,
                 sl_pct = optimum$robust_sl_pct),
               shape = 21, size = 5,
               fill = "#00E676", colour = "black", stroke = 1.4) +
    # Snapped grid point — diamond
    geom_point(data = data.frame(
                 tp_pct = optimum$snapped_tp_pct,
                 sl_pct = optimum$snapped_sl_pct),
               shape = 23, size = 4,
               fill = "#FFD600", colour = "black", stroke = 1.2) +
    scale_fill_viridis_c(option = "plasma", name = "Calmar\n(smoothed)",
                          na.value = "grey30") +
    scale_x_continuous(labels = scales::label_number(suffix = "%")) +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    labs(
      title    = sprintf("Smoothed Surface  |  %s  (span=%.2f)", direction_label, surface$span_used),
      subtitle = sprintf(
        "● robust centroid (TP=%.2f%%, SL=%.2f%%)   ◆ snapped (TP=%.2f%%, SL=%.2f%%)",
        optimum$robust_tp_pct, optimum$robust_sl_pct,
        optimum$snapped_tp_pct, optimum$snapped_sl_pct),
      caption  = sprintf(
        "Plateau: %.0f%% of surface  |  peak Calmar=%.2f  |  robust Calmar=%.2f",
        optimum$plateau_fraction * 100, optimum$peak_calmar, optimum$smoothed_calmar),
      x = "Take-Profit %",
      y = "Stop-Loss %"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title    = element_text(face = "bold"),
      plot.caption  = element_text(size = 8, colour = "grey50"),
      legend.position = "right"
    )

  # Combine side-by-side
  gridExtra::grid.arrange(p_raw, p_smooth, ncol = 2,
    top = grid::textGrob(
      sprintf("TP/SL Robust Optimization  |  Direction: %s", direction_label),
      gp = grid::gpar(fontsize = 13, fontface = "bold")
    )
  )
}


# Trade count heatmap — helps judge statistical power of each grid cell
make_tradecount_page <- function(df_all) {
  ggplot(df_all[df_all$direction == "BOTH" | !("BOTH" %in% df_all$direction), ],
         aes(x = tp_pct, y = sl_pct, fill = total_trades)) +
    geom_tile() +
    facet_wrap(~ direction) +
    scale_fill_viridis_c(option = "cividis", name = "# Trades") +
    scale_x_continuous(labels = scales::label_number(suffix = "%")) +
    scale_y_continuous(labels = scales::label_number(suffix = "%")) +
    labs(
      title   = "Trade Count per (TP, SL) Cell",
      subtitle = sprintf("Min trades filter: %d  |  Cells below filter shown in grey",
                         MIN_TRADES),
      x = "Take-Profit %", y = "Stop-Loss %"
    ) +
    theme_minimal(base_size = 11) +
    theme(plot.title = element_text(face = "bold"),
          strip.text = element_text(face = "bold"))
}


generate_heatmaps <- function(results_per_direction, df_all,
                               pdf_path = PDF_OUTPUT) {
  pdf(pdf_path, width = 14, height = 7)
  on.exit(dev.off(), add = TRUE)

  # One page per direction
  for (dir_name in names(results_per_direction)) {
    r <- results_per_direction[[dir_name]]
    make_direction_page(r$surface, r$optimum, dir_name)
  }

  # Final page: trade count heatmap (statistical power overview)
  print(make_tradecount_page(df_all))

  message(sprintf("Heatmaps saved → %s", normalizePath(pdf_path, mustWork = FALSE)))
}


# ── 7. JSON export for Python handoff ────────────────────────────────────────
#
# Python reads optimal_tpsl.json on startup.
# Recommended usage in Python:
#
#   import json
#   with open("optimal_tpsl.json") as f:
#       data = json.load(f)
#   best_tp = data["optimization"]["BOTH"]["snapped_tp_pct"]
#   best_sl = data["optimization"]["BOTH"]["snapped_sl_pct"]

export_json <- function(results_per_direction, df_all,
                         output_path = JSON_OUTPUT) {
  optima <- lapply(results_per_direction, function(r) {
    opt <- r$optimum
    # Strip the plateau DataFrame — too large and not needed in a config file
    opt$plateau <- NULL
    # Flatten any residual named numeric vectors
    lapply(opt, function(x) if (is.numeric(x)) unname(as.numeric(x)) else x)
  })

  output <- list(
    generated_at  = format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC"),
    optimization  = optima,
    parameters    = list(
      loess_span         = LOESS_SPAN,
      plateau_threshold  = PLATEAU_THRESHOLD,
      min_trades         = MIN_TRADES,
      max_drawdown_filter = MAX_DD_FILTER,
      min_win_rate       = MIN_WIN_RATE,
      grid_resolution    = GRID_RESOLUTION
    ),
    grid_summary = list(
      n_total_combos  = nrow(df_all),
      directions      = sort(unique(df_all$direction)),
      tp_range        = c(min(df_all$tp_pct), max(df_all$tp_pct)),
      sl_range        = c(min(df_all$sl_pct), max(df_all$sl_pct))
    )
  )

  jsonlite::write_json(output, output_path, pretty = TRUE, auto_unbox = TRUE)
  message(sprintf("JSON output  → %s", normalizePath(output_path, mustWork = FALSE)))
}


# ── 8. Per-direction summary printer ─────────────────────────────────────────

print_summary <- function(results_per_direction) {
  sep <- strrep("─", 60)
  cat("\n", sep, "\n", sep = "")
  cat("  ROBUST TP/SL OPTIMIZATION RESULTS\n")
  cat(sep, "\n", sep = "")
  cat(sprintf("  %-8s  %-10s  %-10s  %-10s  %-10s  %s\n",
              "Dir", "Robust TP", "Robust SL", "Snapped TP", "Snapped SL",
              "Calmar"))
  cat(sep, "\n", sep = "")
  for (dir_name in names(results_per_direction)) {
    opt <- results_per_direction[[dir_name]]$optimum
    cat(sprintf(
      "  %-8s  %-10s  %-10s  %-10s  %-10s  %.3f\n",
      dir_name,
      sprintf("%.2f%%", opt$robust_tp_pct),
      sprintf("%.2f%%", opt$robust_sl_pct),
      sprintf("%.2f%%", opt$snapped_tp_pct),
      sprintf("%.2f%%", opt$snapped_sl_pct),
      opt$smoothed_calmar
    ))
    cat(sprintf(
      "           Raw best: TP=%.2f%% SL=%.2f%% (Calmar=%.3f) | Plateau: %.0f%% of surface\n",
      opt$raw_best_tp, opt$raw_best_sl, opt$raw_best_calmar,
      opt$plateau_fraction * 100
    ))
  }
  cat(sep, "\n", sep = "")
  cat("  'Robust' = weighted centroid of smoothed plateau region\n")
  cat("  'Snapped' = nearest OBSERVED grid point to robust centroid\n")
  cat("  Use 'snapped_tp_pct' / 'snapped_sl_pct' in Python (tested values).\n")
  cat(sep, "\n\n", sep = "")
}


# ── 9. Main entry point ───────────────────────────────────────────────────────

run_robust_optimization <- function(csv_path   = CSV_PATH,
                                     directions  = NULL,
                                     pdf_path    = PDF_OUTPUT,
                                     json_path   = JSON_OUTPUT) {
  # 1. Load
  df_all <- load_grid(csv_path)

  # 2. Determine which directions to analyse
  available_dirs <- sort(unique(df_all$direction))
  if (is.null(directions)) {
    directions <- available_dirs
  } else {
    directions <- intersect(directions, available_dirs)
    if (length(directions) == 0) {
      stop(sprintf("None of the requested directions found. Available: %s",
                   paste(available_dirs, collapse = ", ")))
    }
  }

  # 3. Process each direction independently
  results_per_direction <- list()

  for (dir_name in directions) {
    message(sprintf("\n── Processing direction: %s ──", dir_name))

    df_dir <- df_all[df_all$direction == dir_name, ]

    # a. Filter + risk metric
    df_filtered <- tryCatch(
      compute_calmar_proxy(df_dir),
      error = function(e) {
        message(sprintf("  Skipping %s: %s", dir_name, e$message))
        return(NULL)
      }
    )
    if (is.null(df_filtered)) next

    # b. 2D LOESS smoothing
    surface <- tryCatch(
      smooth_surface(df_filtered, response_col = "calmar"),
      error = function(e) {
        message(sprintf("  LOESS failed for %s: %s", dir_name, e$message))
        return(NULL)
      }
    )
    if (is.null(surface)) next

    # c. Robust optimum
    optimum <- tryCatch(
      find_robust_optimum(surface, df_filtered),
      error = function(e) {
        message(sprintf("  Plateau search failed for %s: %s", dir_name, e$message))
        return(NULL)
      }
    )
    if (is.null(optimum)) next

    results_per_direction[[dir_name]] <- list(
      surface  = surface,
      optimum  = optimum,
      filtered = df_filtered
    )

    message(sprintf(
      "  Done: robust (TP=%.2f%%, SL=%.2f%%)  snapped (TP=%.2f%%, SL=%.2f%%)  plateau=%.0f%%",
      optimum$robust_tp_pct, optimum$robust_sl_pct,
      optimum$snapped_tp_pct, optimum$snapped_sl_pct,
      optimum$plateau_fraction * 100
    ))
  }

  if (length(results_per_direction) == 0) {
    stop("No direction produced valid results. Check filters and grid data.")
  }

  # 4. Console summary
  print_summary(results_per_direction)

  # 5. PDF heatmaps
  if (!is.null(pdf_path)) {
    generate_heatmaps(results_per_direction, df_all, pdf_path = pdf_path)
  }

  # 6. JSON export
  export_json(results_per_direction, df_all, output_path = json_path)

  invisible(results_per_direction)
}


# ── Run when executed as a script ─────────────────────────────────────────────
if (!interactive()) {
  run_robust_optimization()
}
