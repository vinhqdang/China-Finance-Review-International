# Sensitivity of post-reform event-study coefficients to violations of parallel trends (Rambachan and Roth, 2023).
# Called by code/10_eventstudy.py; not meant to be run by hand.
#
# Usage:  Rscript code/10_honest.R <input.csv> <output.csv> [outcome]
#   With an outcome name, only that outcome is processed (code/10_eventstudy.py runs two at a time).
#
# Input (long format, written by 10_eventstudy.py): columns outcome, kind, i, j, value.
#   kind = "beta":  i = 1..11 (5 pre-period coefficients Jan-May, then 6 post Jul-Dec), j = 0
#   kind = "sigma": i, j = 1..11, stock-clustered covariance matrix
# Output (long format): outcome, analysis, target, param, lb, ub, includes_zero, method, value
#
# The HonestDiD library path is taken from the environment variable R_LIBS (colon-separated).
# Requires HonestDiD 0.2.6 (see the header of code/10_eventstudy.py for installation).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 3L) stop("usage: Rscript code/10_honest.R <input.csv> <output.csv> [outcome]")

libs <- Sys.getenv("R_LIBS")
if (nzchar(libs)) .libPaths(c(strsplit(libs, ":", fixed = TRUE)[[1]], .libPaths()))
suppressPackageStartupMessages(library(HonestDiD))
if (as.character(packageVersion("HonestDiD")) != "0.2.6")
  stop("HonestDiD 0.2.6 required; found ", as.character(packageVersion("HonestDiD")))

N_PRE <- 5L
N_POST <- 6L
N <- N_PRE + N_POST
# Grid for Mbar. Extended beyond 2 only when the interval has not yet reached zero there.
MBAR_GRID <- c(0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 32, 64)
N_BISECT <- 10L
N_SMOOTH <- 5L

inp <- read.csv(args[1], stringsAsFactors = FALSE)
rows <- list()
add <- function(...) rows[[length(rows) + 1L]] <<- data.frame(..., stringsAsFactors = FALSE)

covers_zero <- function(lb, ub) lb <= 0 && ub >= 0

outcomes <- if (length(args) == 3L) args[3] else unique(inp$outcome)
for (y in outcomes) {
  s <- inp[inp$outcome == y, ]
  if (nrow(s) == 0L) stop("no input rows for outcome ", y)
  sb <- s[s$kind == "beta", ]
  sb <- sb[order(sb$i), ]
  b <- sb$value
  if (length(b) != N) stop("expected ", N, " coefficients for ", y)
  sg <- s[s$kind == "sigma", ]
  S <- matrix(0, N, N)
  S[cbind(sg$i, sg$j)] <- sg$value
  if (max(abs(S - t(S))) > 1e-10) stop("sigma not symmetric for ", y)
  ev <- eigen(S, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) < -1e-10 * max(abs(ev))) stop("sigma not positive semidefinite for ", y)

  targets <- list(
    jul_dec_mean = rep(1 / N_POST, N_POST),
    jul = c(1, rep(0, N_POST - 1L))
  )

  for (tg in names(targets)) {
    # l_vec has one entry per post-period coefficient (HonestDiD convention); the SE uses the post block of sigma
    l <- matrix(targets[[tg]], ncol = 1)
    post <- (N_PRE + 1L):N
    se <- sqrt(drop(t(l) %*% S[post, post, drop = FALSE] %*% l))
    add(outcome = y, analysis = "target_se", target = tg, param = NA_real_, lb = NA_real_, ub = NA_real_,
        includes_zero = NA, method = "", value = se)

    # ---- smoothness restriction (DeltaSD): M from 0 to 0.5 * SE(target)
    Mv <- seq(0, 0.5 * se, length.out = N_SMOOTH)
    sm <- createSensitivityResults(betahat = b, sigma = S, numPrePeriods = N_PRE, numPostPeriods = N_POST,
                                   Mvec = Mv, l_vec = l)
    for (r in seq_len(nrow(sm))) {
      add(outcome = y, analysis = "smoothness", target = tg, param = sm$M[r], lb = sm$lb[r], ub = sm$ub[r],
          includes_zero = covers_zero(sm$lb[r], sm$ub[r]), method = sm$method[r], value = NA_real_)
    }

    # ---- relative magnitudes (DeltaRM): scan Mbar upward until the interval covers zero, then bisect
    rm_eval <- function(m) {
      r <- createSensitivityResults_relativeMagnitudes(betahat = b, sigma = S, numPrePeriods = N_PRE,
                                                       numPostPeriods = N_POST, Mbarvec = m, l_vec = l)
      c(lb = r$lb[1], ub = r$ub[1], method = r$method[1])
    }
    lo <- NA_real_
    hi <- NA_real_
    for (m in MBAR_GRID) {
      v <- rm_eval(m)
      lb <- as.numeric(v["lb"]); ub <- as.numeric(v["ub"])
      add(outcome = y, analysis = "relative_magnitudes", target = tg, param = m, lb = lb, ub = ub,
          includes_zero = covers_zero(lb, ub), method = v["method"], value = NA_real_)
      if (covers_zero(lb, ub)) { hi <- m; break }
      lo <- m
    }
    bd <- NA_real_
    if (!is.na(hi)) {
      if (hi == 0) {
        bd <- 0
      } else {
        a <- lo; z <- hi
        for (k in seq_len(N_BISECT)) {
          mid <- (a + z) / 2
          v <- rm_eval(mid)
          if (covers_zero(as.numeric(v["lb"]), as.numeric(v["ub"]))) z <- mid else a <- mid
        }
        bd <- z
      }
    }
    add(outcome = y, analysis = "breakdown_Mbar", target = tg, param = NA_real_, lb = NA_real_, ub = NA_real_,
        includes_zero = NA, method = "", value = bd)
  }
}

res <- do.call(rbind, rows)
write.csv(res, args[2], row.names = FALSE)
cat("wrote", nrow(res), "rows to", args[2], "\n")
