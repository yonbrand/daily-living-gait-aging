# Bivariate mixed model: correlation of person-specific decline rates between the
# in-clinic 8-ft walk and the DLGI.
#
# Called by analyses/clinic_bivariate.py, which writes the long input file and reads the
# result. Usage: Rscript bivariate_slopes.R <input_long.csv> <output.csv>
# Env:   BOOT_WORKERS (default 20, capped at the core count) parallel workers; the
#        results do not depend on it.
#
# Model, the wrist measure paired with the clinic walk (measure factor m in {clin, wrist}):
#   z ~ 0 + m + m:(age_dev + age_bar + msex + educ) + wrist-only season/wear/device terms
#   random = ~ 0 + m + m:age_dev | projid   (unstructured 4x4: both intercepts, both slopes)
#   weights = varIdent(~ 1 | m)              (measure-specific residual variance)
# This is fit_aging's within/between specification for each measure, fitted jointly so
# the between-person covariance of the two age_dev slopes is estimated directly rather
# than by correlating noisy per-person slope estimates (which attenuates toward 0).
#
# CIs: parametric bootstrap. nlme's intervals() needs a positive-definite approximate
# covariance of the variance parameters, which a 4x4 unstructured matrix often fails, so
# the data are simulated from the fitted model (fixed part + MVN person effects +
# measure-specific residuals), refitted, and the 2.5/97.5 percentiles taken. Replicate i
# is seeded with set.seed(i), so the CI does not depend on the number of workers.
# Fits try optim first and fall back to nlminb.

suppressPackageStartupMessages({library(nlme); library(parallel)})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: Rscript bivariate_slopes.R <input.csv> <output.csv>")
B <- 2000L  # parametric-bootstrap replicates
WORKERS <- min(as.integer(Sys.getenv("BOOT_WORKERS", "20")), detectCores())
d_all <- read.csv(args[1], stringsAsFactors = FALSE)
keys <- setdiff(unique(d_all$key), "")

prep <- function(d) {
  d$m <- factor(d$m, levels = c("clin", "wrist"))
  d$projid <- factor(d$projid)
  d
}

fit_one <- function(d) {
  wcols <- grep("^w_", names(d), value = TRUE)   # wrist-only covariates, 0 on clin rows
  wcols <- wcols[apply(d[wcols], 2, function(x) length(unique(x)) > 1)]
  fx <- as.formula(paste("z ~ 0 + m + m:(age_dev + age_bar + msex + educ)",
                         if (length(wcols)) paste("+", paste(wcols, collapse = " + ")) else ""))
  re <- list(projid = pdSymm(~ 0 + m + m:age_dev))
  for (opt in c("optim", "nlminb")) {
    ctrl <- lmeControl(maxIter = 200, msMaxIter = 200, niterEM = 50, opt = opt,
                       returnObject = FALSE)
    f <- tryCatch(lme(fx, random = re, weights = varIdent(form = ~ 1 | m), data = d,
                      method = "REML", control = ctrl, na.action = na.omit),
                  error = function(e) NULL)
    if (!is.null(f)) { attr(f, "optimizer") <- opt; return(f) }
  }
  stop("lme failed with both optim and nlminb")
}

# person-level covariance on the response scale and the two correlations of interest
cors <- function(f) {
  vc <- pdMatrix(f$modelStruct$reStruct)$projid * f$sigma^2
  nm <- colnames(vc)
  i_ci <- which(nm == "mclin"); i_wi <- which(nm == "mwrist")
  i_cs <- which(nm == "mclin:age_dev"); i_ws <- which(nm == "mwrist:age_dev")
  if (length(c(i_ci, i_wi, i_cs, i_ws)) != 4)
    stop("unexpected random-effect names: ", paste(nm, collapse = ", "))
  cr <- cov2cor(as.matrix(vc))
  list(vc = vc, idx = c(i_ci, i_wi, i_cs, i_ws),
       slope = cr[i_cs, i_ws], intercept = cr[i_ci, i_wi])
}

# one parametric-bootstrap draw: simulate y from the fitted model and refit
sim_refit <- function(seed, d, fit) {
  f <- fit   # not passed as `f`: parLapply would partial-match it to its `fun` argument
  set.seed(seed)
  cc <- cors(f)
  ids <- levels(d$projid)
  # Cholesky draw: continuous in Sigma, so near-identical inputs give near-identical
  # draws (mvrnorm's eigendecomposition can flip signs and reshuffle them)
  b <- matrix(rnorm(length(ids) * 4), ncol = 4) %*% chol(as.matrix(cc$vc))
  colnames(b) <- colnames(cc$vc)
  bi <- b[match(as.character(d$projid), ids), , drop = FALSE]
  isw <- d$m == "wrist"
  zre <- ifelse(isw, bi[, "mwrist"] + bi[, "mwrist:age_dev"] * d$age_dev,
                     bi[, "mclin"] + bi[, "mclin:age_dev"] * d$age_dev)
  # measure-specific residual SD: sigma x the varIdent SD ratio of the row's measure.
  # (varWeights() is in nlme's internal grouped row order, not the data order, so the
  # ratios are mapped by measure name instead.)
  ratio <- coef(f$modelStruct$varStruct, unconstrained = FALSE, allCoef = TRUE)
  rsd <- f$sigma * ratio[as.character(d$m)]
  if (anyNA(rsd)) stop("residual SD ratio not matched to measure names: ",
                       paste(names(ratio), collapse = ", "))
  d$z <- predict(f, newdata = d, level = 0) + zre + rnorm(nrow(d), 0, rsd)
  g <- tryCatch(fit_one(d), error = function(e) NULL)
  if (is.null(g)) return(c(NA, NA))
  cg <- tryCatch(cors(g), error = function(e) NULL)
  if (is.null(cg)) c(NA, NA) else c(cg$slope, cg$intercept)
}

cl <- makeCluster(WORKERS)
invisible(clusterEvalQ(cl, suppressPackageStartupMessages(library(nlme))))
clusterExport(cl, c("fit_one", "cors", "sim_refit"))
out <- list()
for (k in keys) {
  d <- prep(d_all[d_all$key == k, ])
  res <- tryCatch({
    f <- fit_one(d)
    cc <- cors(f)
    t0 <- Sys.time()
    bt <- parLapply(cl, seq_len(B), sim_refit, d = d, fit = f)
    bt <- do.call(rbind, bt)
    ok <- stats::complete.cases(bt)
    q <- function(x) as.numeric(quantile(x, c(0.025, 0.975), na.rm = TRUE))
    re_b <- ranef(f); if (is.list(re_b) && !is.data.frame(re_b)) re_b <- re_b$projid
    data.frame(key = k, optimizer = attr(f, "optimizer"),
               slope_cor = cc$slope, slope_cor_lo = q(bt[ok, 1])[1],
               slope_cor_hi = q(bt[ok, 1])[2],
               intercept_cor = cc$intercept, intercept_cor_lo = q(bt[ok, 2])[1],
               intercept_cor_hi = q(bt[ok, 2])[2], boot_ok = sum(ok), boot_B = B,
               sd_slope_clin = sqrt(cc$vc[cc$idx[3], cc$idx[3]]),
               sd_slope_wrist = sqrt(cc$vc[cc$idx[4], cc$idx[4]]),
               blup_slope_cor = cor(re_b[, "mclin:age_dev"], re_b[, "mwrist:age_dev"]),
               fixed_slope_clin = unname(fixef(f)["mclin:age_dev"]),
               fixed_slope_wrist = unname(fixef(f)["mwrist:age_dev"]),
               n_subj = nlevels(d$projid), n_obs = nrow(d),
               boot_minutes = round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1),
               converged = TRUE, error = "", stringsAsFactors = FALSE)
  }, error = function(e) data.frame(key = k, converged = FALSE,
                                     error = conditionMessage(e),
                                     stringsAsFactors = FALSE))
  out[[length(out) + 1]] <- res
  cat(sprintf("%-4s %s\n", k,
              if (isTRUE(res$converged)) sprintf(
                "slope r = %.3f [%.3f, %.3f]  intercept r = %.3f  (%s, boot %d/%d, %.1f min)",
                res$slope_cor, res$slope_cor_lo, res$slope_cor_hi, res$intercept_cor,
                res$optimizer, res$boot_ok, B, res$boot_minutes)
              else paste("FAILED:", res$error)))
  flush.console()
}
stopCluster(cl)
cols <- unique(unlist(lapply(out, names)))
out <- do.call(rbind, lapply(out, function(x) { x[setdiff(cols, names(x))] <- NA; x[cols] }))
write.csv(out, args[2], row.names = FALSE)
