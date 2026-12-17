# Subject-level predicted outcome (y) by SALSO subset.
#
# Source : ppmx-analysis/analyses/output/openTotal/subjectProfilesK5-v2/postPred.csv
#          columns: IID, salso, nTotal_pred
# Output : figures/subject_profiles.{png,pdf}
#
# DESIGN NOTES
#   * Single panel. The earlier version wrapped two panels (raw scale and robustly
#     standardised) side by side, but the standardised panel is a monotone linear
#     rescaling of the raw one, so the boxplots were geometrically identical and
#     the pair carried no extra information. Its subtitles also collided.
#   * Boxplots only, on a single subset axis. The kernel-density outline was
#     dropped because the divergent predictions stretch it into near-vertical
#     lines that obscure the boxes.
#   * NO text on the plot: no title, subtitle, caption, or annotation. The
#     disclosure that used to live in the subtitle (how many subjects fall
#     outside the plotted range, and why the scale is what it is) now lives in
#     the LaTeX caption instead, where it belongs.
#
# NOTE ON THE DATA (v3.0): the old postPred.csv mixed new-cluster (label 0)
# predictive draws into meanPred, giving one phantom group with IQR ~[-3e5,1e5]
# that flattened the real subsets to lines at 0. The Julia producer now emits
# median-over-existing-cluster draws with salso in 1..K, so this script's IQR
# y-range (coord_cartesian below) is a safety clip for any residual tails, and
# the printed n_out must be copied into the LaTeX caption.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
src <- if (length(args) >= 1) args[1] else "output_v3-dl-centered/openTotal/subjectProfilesFullData-v2/postPred.csv"
out_dir <- if (length(args) >= 2) args[2] else "output_v3-dl-centered/openTotal/subjectProfilesFullData-v2"
if (!file.exists(src)) stop("missing: ", src)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
d <- read.csv(src, stringsAsFactors = FALSE)

stopifnot(all(c("IID", "salso", "nTotal_pred") %in% names(d)))

d$y <- as.numeric(d$nTotal_pred)
# v3.0: salso==0 means "unassigned / new-cluster allocation in postPred" (see
# 09-subjectProfiles-*.jl), NOT a real subset. With modal K=2 the only legal
# labels are 1,2. Dropping (and reporting) 0/non-finite rows here is necessary
# but not sufficient -- the Julia side now also uses median-over-existing-cluster
# draws, so group 0's divergent draws never enter y in the first place.
bad <- !is.finite(d$y) | is.na(d$salso) | d$salso < 1
cat(sprintf("dropping %d unassigned/non-finite subjects (salso==0 or y not finite)\n", sum(bad)))
d <- d[!bad, , drop = FALSE]
stopifnot(all(d$salso >= 1))
# Recode defensively to 1..K(SALSO) in case upstream labels are ever 0-based
# again, so the figure can never silently show K+1 panels.
lev <- sort(unique(d$salso)); d$salso <- match(d$salso, lev)
d$subset <- factor(sprintf("Subset %d", d$salso),
                   levels = sprintf("Subset %d", seq_along(lev)))

cat(sprintf("n = %d subjects, %d subsets\n", nrow(d), nlevels(d$subset)))

# y range covering every subset's 1.5*IQR whisker fences plus 8% padding.
# (The previous IQR-only limits clipped ~25% of subjects BY CONSTRUCTION --
# every point outside its own Q1..Q3 -- so the reported "% outside" was
# meaningless. Fence limits clip only genuine whisker outliers.)
lims <- function(v) {
  z <- tapply(v, d$subset, function(g) {
    qq <- quantile(g, c(0.25, 0.75), na.rm = TRUE)
    iqr <- qq[2] - qq[1]
    c(qq[1] - 1.5 * iqr, qq[2] + 1.5 * iqr)  # boxplot whisker fences
  })
  m <- matrix(unlist(z), ncol = 2, byrow = TRUE)
  pad <- 0.08 * diff(range(m))
  c(min(m[, 1]) - pad, max(m[, 2]) + pad)
}
lim_y <- lims(d$y)
n_out <- sum(d$y < lim_y[1] | d$y > lim_y[2], na.rm = TRUE)
cat(sprintf("y range [%.2f, %.2f]; %d subjects (%.1f%%) outside\n",
            lim_y[1], lim_y[2], n_out, 100 * n_out / nrow(d)))
cat(sprintf("n outside per subset: %s\n",
            paste(sprintf("S%d=%d", seq_len(nlevels(d$subset)),
                          tapply(n_out * 0 + as.integer(d$y < lim_y[1] | d$y > lim_y[2]),
                                 d$subset, sum)), collapse = " ")))

# Okabe-Ito, colour-blind safe
cols <- c("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
names(cols) <- levels(d$subset)

th <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        panel.background = element_rect(fill = "white", colour = NA),
        axis.text.x = element_text(face = "bold"),
        plot.margin = margin(6, 8, 4, 6))

p <- ggplot(d, aes(x = subset, y = y)) +
  geom_boxplot(aes(fill = subset), width = 0.5, outlier.shape = NA,
               colour = "grey15", linewidth = 0.4, alpha = 0.85) +
  scale_fill_manual(values = cols, guide = "none") +
  scale_x_discrete(expand = expansion(add = 0.6)) +
  coord_cartesian(ylim = lim_y) +
  labs(x = NULL, y = expression(hat(y)[i])) +
  th

png_out <- file.path(out_dir, "subject_profiles.png")
pdf_out <- file.path(out_dir, "subject_profiles.pdf")
ggsave(png_out, p, width = 6.4, height = 4.6, dpi = 400, bg = "white")
ggsave(pdf_out, p, width = 6.4, height = 4.6, bg = "white")

cat("wrote", png_out, "and", pdf_out, "\n")
