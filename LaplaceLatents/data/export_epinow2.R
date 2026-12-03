#!/usr/bin/env Rscript
# Export EpiNow2's example_confirmed series plus the generation-interval and
# delay PMFs used by RenewalBirch/R/prepare_data.R, so the Julia side of
# LaplaceLatents needs no R. Run from anywhere:
#
#   Rscript LaplaceLatents/data/export_epinow2.R
#
# Writes (next to this script):
#   epinow2_example.csv  date, y
#   epinow2_pmfs.csv     kind (gi | delay), lag, p
#                        gi lags start at 1, delay lags at 0

suppressMessages(library(EpiNow2))

get_dir <- function() {
  f <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(f)) dirname(normalizePath(sub("^--file=", "", f[1]))) else getwd()
}
OUT <- get_dir()

UOT <- 14L # generation-interval length
N_DELAY <- 21L # infection -> report delay length

discretise_gamma <- function(mean, sd, max_day) {
  shape <- (mean / sd)^2
  rate <- mean / sd^2
  k <- seq_len(max_day)
  pmf <- pgamma(k, shape, rate) - pgamma(k - 1, shape, rate)
  pmf / sum(pmf)
}
discretise_lognormal <- function(meanlog, sdlog, max_day) {
  k <- 0:(max_day - 1)
  pmf <- plnorm(k + 1, meanlog, sdlog) - plnorm(k, meanlog, sdlog)
  pmf / sum(pmf)
}
convolve_pmf <- function(a, b) {
  out <- numeric(length(a) + length(b) - 1)
  for (i in seq_along(a)) for (j in seq_along(b)) {
    out[i + j - 1] <- out[i + j - 1] + a[i] * b[j]
  }
  out
}

gi <- discretise_gamma(mean = 3.64, sd = 3.08, max_day = UOT) # Ganyani
incubation <- discretise_lognormal(meanlog = 1.621, sdlog = 0.418, max_day = 14)
reporting <- discretise_lognormal(meanlog = 0.58, sdlog = 0.47, max_day = 10)
delay <- convolve_pmf(incubation, reporting)[seq_len(N_DELAY)]
delay <- delay / sum(delay)

data("example_confirmed", package = "EpiNow2")
cases <- example_confirmed
count_col <- if ("confirm" %in% names(cases)) "confirm" else "cases"

write.csv(
  data.frame(date = as.character(as.Date(cases$date)), y = as.integer(cases[[count_col]])),
  file.path(OUT, "epinow2_example.csv"), row.names = FALSE
)
write.csv(
  rbind(
    data.frame(kind = "gi", lag = seq_along(gi), p = gi),
    data.frame(kind = "delay", lag = seq_along(delay) - 1L, p = delay)
  ),
  file.path(OUT, "epinow2_pmfs.csv"), row.names = FALSE
)
cat(sprintf("wrote %d days of cases, GI length %d, delay length %d\n",
            nrow(cases), length(gi), length(delay)))
