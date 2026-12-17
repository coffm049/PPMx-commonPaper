# Regenerate ADHD-by-subset contingency tables + sex-by-subset counts for the
# K=2 combined fit, from the HPC postPred.csv (salso labels, 0 = unassigned).
#
# Usage (from analyses/ cwd):
#   Rscript regen_adhd_sex_tables.R [postPred.csv] [sampledDF.csv] [outdir]
# Defaults: paper_update_hpc/postPred.csv, output_v3-dl-centered/sampledDF.csv
# (fallback: output/sampledDF.csv), writes adhdcountsm{1,2}.tex-style tables
# adhd_counts_K2.tex, sex_by_subset_K2.tex and prints Fisher p-values.
#
# The paper's previous adhdcountsm1/2 tables came from superseded partitions
# (6 rows in the source CSVs / 3 clusters in the .tex); do not reuse them.

args <- commandArgs(trailingOnly = TRUE)
postpred_path <- if (length(args) >= 1) args[1] else "paper_update_hpc/postPred.csv"
sampled_path  <- if (length(args) >= 2) args[2] else
  if (file.exists("output_v3-dl-centered/sampledDF.csv")) "output_v3-dl-centered/sampledDF.csv"
  else "output/sampledDF.csv"
outdir <- if (length(args) >= 3) args[3] else "paper_update_hpc"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

pp <- read.csv(postpred_path, stringsAsFactors = FALSE)
df <- read.csv(sampled_path, stringsAsFactors = FALSE)
stopifnot(all(c("IID", "salso") %in% names(pp)))
stopifnot(all(c("IID", "ADHD1", "ADHD2", "ADHD3", "ADHD4", "female") %in% names(df)))

m <- merge(pp, df, by = "IID")
cat(sprintf("merged %d / %d postPred subjects (salso counts: %s)\n", nrow(m), nrow(pp),
            paste(names(table(m$salso)), as.integer(table(m$salso)), collapse = ", ")))
m <- m[m$salso >= 1 & !is.na(m$salso), ]  # drop unassigned (salso==0)
m$adhdLevel <- with(m, ifelse(ADHD4 == 1, 4, ifelse(ADHD3 == 1, 3,
                    ifelse(ADHD2 == 1, 2, ifelse(ADHD1 == 1, 1, 0)))))

for (lev in sort(unique(m$salso))) {
  g <- m[m$salso == lev, ]
  cat(sprintf("Subset %d: n=%d, female=%d (%.1f%%)\n", lev, nrow(g),
              sum(g$female == 1, na.rm = TRUE),
              100 * mean(g$female == 1, na.rm = TRUE)))
}
tab <- table(m$salso, m$adhdLevel)
print(tab)
ft <- fisher.test(tab, hybrid = TRUE, simulate.p.value = TRUE, B = 1e5)
cat(sprintf("Fisher exact (hybrid, B=1e5) subset x adhdLevel: p = %.4g\n", ft$p.value))

# --- LaTeX contingency table (subset rows x adhdLevel cols), K=2 ---
fmt_row <- function(lbl, vals) paste0("Subset ", lbl, " & ",
  paste(ifelse(is.na(vals) | vals == 0, "", vals), collapse = " & "), " \\\\")
hdr <- paste0("\\begin{tabular}{lrrrrr}\n\\toprule\nSubset & Ctrl (0) & 1 & 2 & 3 & 4 \\\\\n\\midrule\n")
body <- paste(vapply(rownames(tab), function(r) fmt_row(r, tab[r, ]), ""), collapse = "\n")
tot <- paste0("All & ", paste(colSums(tab), collapse = " & "), " \\\\\n\\bottomrule\n\\end{tabular}\n")
writeLines(paste0(hdr, body, "\n", tot), file.path(outdir, "adhd_counts_K2.tex"))
cat("wrote", file.path(outdir, "adhd_counts_K2.tex"), "\n")

# --- Sex-by-subset LaTeX rows (for tab:sexBySubset verification) ---
sx <- do.call(rbind, lapply(sort(unique(m$salso)), function(lev) {
  g <- m[m$salso == lev, ]
  data.frame(Subset = lev, n = nrow(g), n_female = sum(g$female == 1, na.rm = TRUE),
             pct_female = round(100 * mean(g$female == 1, na.rm = TRUE), 1))
}))
print(sx)
write.csv(sx, file.path(outdir, "sex_by_subset_K2.csv"), row.names = FALSE)
cat("wrote", file.path(outdir, "sex_by_subset_K2.csv"), "\n")
