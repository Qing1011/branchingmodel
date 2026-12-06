# epiestim_infer.R — infer daily Rt (EpiEstim, parametric SI) for each realisation.
# Matches notebook_sythetic_Rtx/2.1: parametric_si, mean_si=5.5, std_si=2.5, 7-day sliding window,
# daily Rt = average of the window Medians covering each day.
# Usage: Rscript epiestim_infer.R <inc_csv> <out_csv>
#   inc_csv : rows = days (1..T), cols = realisations, no header
#   out_csv : rows = days, cols = realisations (daily Rt; NA where undefined / sim failed)
suppressMessages({library(EpiEstim)})
args <- commandArgs(trailingOnly = TRUE)
M <- as.matrix(read.csv(args[1], header = FALSE))
mean_si <- 5.5; std_si <- 2.5; window_size <- 7
n_days <- nrow(M)
t_start <- seq(2, n_days - window_size + 1)
t_end   <- t_start + window_size - 1
out <- matrix(NA_real_, nrow = n_days, ncol = ncol(M))
for (j in seq_len(ncol(M))) {
  inc <- as.numeric(M[, j])
  dr <- tryCatch({
    res <- estimate_R(incid = inc, method = "parametric_si",
                      config = make_config(list(mean_si = mean_si, std_si = std_si,
                                                t_start = t_start, t_end = t_end)))
    R <- res$R
    med_col <- grep("Median", names(R), value = TRUE)[1]
    med <- R[[med_col]]
    daysum <- numeric(n_days); daycnt <- numeric(n_days)
    for (w in seq_along(med)) {
      for (d in t_start[w]:t_end[w]) { daysum[d] <- daysum[d] + med[w]; daycnt[d] <- daycnt[d] + 1 }
    }
    ifelse(daycnt > 0, daysum / daycnt, NA_real_)
  }, error = function(e) rep(NA_real_, n_days))
  out[, j] <- dr
}
write.csv(out, args[2], row.names = FALSE)
