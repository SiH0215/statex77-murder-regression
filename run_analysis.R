# Run from repository root: Rscript --vanilla run_analysis.R
# Reconstructed pipeline; original 2021 files are preserved under archive/.
options(width = 110)
dir.create("results", showWarnings = FALSE)
dir.create("data", showWarnings = FALSE)
dir.create("results/figures", showWarnings = FALSE)
data("state", package = "datasets")
states <- as.data.frame(state.x77)
states <- states[, c("Murder", setdiff(names(states), "Murder"))]
stopifnot(nrow(states) == 50, ncol(states) == 8, !anyNA(states),
          !anyDuplicated(rownames(states)))
write.csv(data.frame(State = rownames(states), states, check.names = FALSE),
          "data/state_x77.csv", row.names = FALSE)
write.csv(cor(states), "results/correlations.csv")
capture.output(summary(states), file = "results/data_summary.txt")

# Original units are retained for regression. scale() is for EDA only.
png("results/figures/01_distributions.png", width = 1400, height = 700)
par(mfrow = c(1, 2), mar = c(8, 4, 3, 1))
boxplot(scale(states), las = 2, main = "Standardized variables (EDA only)")
hist(states$Murder, xlab = "Murder rate per 100,000", main = "50 US states")
dev.off()
png("results/figures/02_correlations.png", width = 1000, height = 900)
par(mar = c(8, 8, 3, 2))
cm <- cor(states)
image(seq_len(8), seq_len(8), cm, zlim = c(-1, 1),
      col = colorRampPalette(c("#2166ac", "white", "#b2182b"))(101), axes = FALSE,
      xlab = "", ylab = "", main = "Pearson correlations")
axis(1, seq_len(8), names(states), las = 2)
axis(2, seq_len(8), names(states), las = 2)
for (i in seq_len(8)) for (j in seq_len(8)) text(i, j, sprintf("%.2f", cm[i, j]))
dev.off()

full_intercept <- lm(Murder ~ ., states)
full <- lm(Murder ~ 0 + ., states)
m1 <- update(full, . ~ . - `Life Exp`)
m2 <- update(m1, . ~ . - Income)
m3 <- update(m2, . ~ . - `HS Grad`)
m4 <- lm(Murder ~ 0 + Population + Illiteracy + Area, states)
m5 <- lm(Murder ~ 0 + Illiteracy + Population, states)
capture.output(step(full, direction = "backward", trace = 1), file = "results/step_trace.txt")

# The original study removed Nevada following a Bonferroni outlier test.
outlier_table <- function(fit) {
  rs <- rstudent(fit)
  p <- 2 * pt(abs(rs), df = df.residual(fit) - 1, lower.tail = FALSE)
  data.frame(State = names(rs), Studentized = as.numeric(rs),
             P_value = as.numeric(p), Bonferroni = pmin(1, length(rs) * as.numeric(p)))
}
write.csv(outlier_table(m5), "results/outliers_before.csv", row.names = FALSE)
analysis_data <- states[rownames(states) != "Nevada", , drop = FALSE]
final_model <- lm(Murder ~ 0 + Illiteracy + Population, analysis_data)
write.csv(outlier_table(final_model), "results/outliers_after.csv", row.names = FALSE)

models <- list(full_intercept = full_intercept, full_no_intercept = full,
               m1 = m1, m2 = m2, m3 = m3, m4 = m4, m5 = m5, final = final_model)
comparison <- do.call(rbind, lapply(names(models), function(nm) {
  fit <- models[[nm]]
  data.frame(Model = nm, N = nobs(fit), Intercept = attr(terms(fit), "intercept"),
    Predictors = length(coef(fit)) - attr(terms(fit), "intercept"),
    R_squared = summary(fit)$r.squared, Adjusted_R_squared = summary(fit)$adj.r.squared,
    Step_AIC = extractAIC(fit)[2], AIC = AIC(fit),
    Formula = paste(deparse(formula(fit)), collapse = " "))
}))
write.csv(comparison, "results/model_comparison.csv", row.names = FALSE)

# car::vif's coefficient-correlation calculation. Without an intercept this
# is an uncentered diagnostic; interpret separately from ordinary centered VIF.
vif_table <- do.call(rbind, lapply(names(models), function(nm) {
  fit <- models[[nm]]
  v <- vcov(fit)
  if (attr(terms(fit), "intercept")) v <- v[-1, -1, drop = FALSE]
  values <- diag(solve(cov2cor(v)))
  data.frame(Model = nm, Variable = names(values), VIF = as.numeric(values))
}))
write.csv(vif_table, "results/vif.csv", row.names = FALSE)

predictions <- data.frame(State = rownames(analysis_data), Actual = analysis_data$Murder,
  Fitted = as.numeric(fitted(final_model)), Residual = as.numeric(residuals(final_model)))
write.csv(predictions, "results/fitted_values.csv", row.names = FALSE)
capture.output(summary(final_model), file = "results/model_summary.txt")
capture.output({
  cat("Training fit only; these are not held-out prediction metrics.\n")
  cat("RMSE:", sqrt(mean(predictions$Residual^2)), "\n")
  cat("MAE:", mean(abs(predictions$Residual)), "\n")
  cat("Residual standard error:", sigma(final_model), "\n")
  print(shapiro.test(residuals(final_model)))
  e <- residuals(final_model)
  cat("Durbin-Watson statistic (alphabetical state order):", sum(diff(e)^2) / sum(e^2), "\n")
  cat("State order is not temporal; this does not establish spatial independence.\n")
  # Score test of variance against fitted values (same statistic as car::ncvTest).
  variance_response <- e^2 / mean(e^2)
  variance_fit <- lm(variance_response ~ fitted(final_model))
  score <- sum((fitted(variance_fit) - mean(variance_response))^2) / 2
  cat("Variance score test: Chi-square =", score,
      ", df = 1, p =", pchisq(score, 1, lower.tail = FALSE), "\n")
  if (requireNamespace("car", quietly = TRUE)) {
    print(car::ncvTest(final_model))
  } else cat("Optional non-constant variance test not run: install car and rerun.\n")
  if (requireNamespace("lmtest", quietly = TRUE)) {
    print(lmtest::dwtest(final_model))
  } else cat("Optional Durbin-Watson p-value not run: install lmtest and rerun.\n")
}, file = "results/diagnostics.txt")

png("results/figures/03_diagnostics.png", width = 1200, height = 1000)
par(mfrow = c(2, 2)); plot(final_model); dev.off()
png("results/figures/04_actual_vs_fitted.png", width = 1000, height = 800)
plot(predictions$Actual, predictions$Fitted, pch = 19, col = "#2463a6",
  xlab = "Observed murder rate per 100,000", ylab = "Fitted murder rate per 100,000",
  main = "Final model: 49 training observations")
abline(0, 1, col = "#b2182b", lwd = 2)
dev.off()

# Appendix: separate 49-state selection experiment, not the 50-state main path.
full49 <- lm(Murder ~ 0 + ., analysis_data)
null49 <- lm(Murder ~ 0, analysis_data)
scope49 <- list(lower = formula(null49), upper = formula(full49))
capture.output({
  cat("Original call labelled forward actually uses default direction=both:\n")
  original_null <- lm(Murder ~ 1, analysis_data)
  print(step(full49, scope = list(lower = formula(original_null), upper = formula(full49)), trace = 0))
  cat("\nCorrected comparisons below: no intercept in every candidate.\n")
  for (direction in c("forward", "backward", "both")) {
    cat("\nDirection:", direction, "\n")
    start <- if (direction == "forward") null49 else full49
    selected <- step(start, scope = scope49, direction = direction, trace = 1)
    print(summary(selected))
  }
}, file = "results/appendix_selection.txt")
capture.output(sessionInfo(), file = "results/session_info.txt")

# Regression checks against original results, with tolerances for rounding.
stopifnot(nobs(final_model) == 49,
  abs(coef(final_model)[["Illiteracy"]] - 4.95996) < 0.0001,
  abs(summary(final_model)$adj.r.squared - 0.9242) < 0.0001,
  abs(extractAIC(final_model)[2] - 81.19) < 0.01,
  abs(predictions$Fitted[1] - 11.44653372) < 1e-7,
  all(abs(predictions$Actual - predictions$Fitted - predictions$Residual) < 1e-10))
cat("Analysis complete. Outputs saved in data/ and results/.\n")
