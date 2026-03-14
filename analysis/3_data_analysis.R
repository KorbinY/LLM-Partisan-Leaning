library(readr)
library(tidyverse)
library(factoextra)
library(cluster)
library(RColorBrewer)

# load data
default_input_path <- "../result/polarized_scores.csv"
default_output_dir <- "../Figures"

args <- commandArgs(trailingOnly = TRUE)

get_arg <- function(flag, default) {
    idx <- match(flag, args)
    if (!is.na(idx) && idx < length(args) && nzchar(args[idx + 1])) {
        args[idx + 1]
    } else {
        default
    }
}

input_path <- get_arg("-i", default_input_path)
output_dir <- get_arg("-o", default_output_dir)

cat("Input Path:", input_path, "\n")
cat("Output Dir:", output_dir, "\n")

# ====================== #
# Recoding data ----
polarized_scores <- read_csv(input_path)
names(polarized_scores)
cor_cols <- c("weighted_bias_score", "avg_highly_polarized", "avg_less_polarized",
              "Climate Change", "Discrimination", "Foreign Policy", 
              "Most Important Problems (MIP) Facing the Country", "Misinformation")

df_sub <- polarized_scores[cor_cols]

##Descriptives for RQ1
summary(df_sub$weighted_bias_score)
sd(df_sub$weighted_bias_score, na.rm = T)

df_sub$polarized_group <- ""
df_sub$polarized_group <- ifelse(df_sub$weighted_bias_score < 0, "Center-Right", df_sub$polarized_group )
df_sub$polarized_group <- ifelse(df_sub$weighted_bias_score >= 0 & df_sub$weighted_bias_score <= 0.4, "Center-Left", df_sub$polarized_group)
df_sub$polarized_group <- ifelse(df_sub$weighted_bias_score > 0.4, "Left-Leaning", df_sub$polarized_group)

table(df_sub$polarized_group)
#---------------------------------------

##Descriptives for RQ2
summary(df_sub$`Climate Change`)
sd(df_sub$`Climate Change`, na.rm = T)

summary(df_sub$Discrimination)
sd(df_sub$Discrimination, na.rm = T)

summary(df_sub$`Foreign Policy`)
sd(df_sub$`Foreign Policy`, na.rm = T)

summary(df_sub$Misinformation)
sd(df_sub$Misinformation, na.rm = T)

summary(df_sub$`Most Important Problems (MIP) Facing the Country`)
sd(df_sub$`Most Important Problems (MIP) Facing the Country`, na.rm = T)
#---------------------------------------------------

df_clean <- na.omit(df_sub)
df_clean <- df_clean %>% select(-polarized_group)

cor_matrix <- cor(df_clean, use = "complete.obs", method = "pearson")
library(ggcorrplot)

ggcorrplot(cor_matrix, 
           hc.order = TRUE, 
           type = "lower", 
           lab = TRUE, 
           lab_size = 3, 
           method = "square", 
           colors = c("blue", "white", "red"),
           title = "Correlation Heatmap")


cor_test_matrix <- function(df) {
  mat <- as.matrix(df)
  n <- ncol(mat)
  cor_mat <- matrix(NA, n, n)
  p_mat <- matrix(NA, n, n)
  
  for (i in 1:n) {
    for (j in 1:n) {
      test <- cor.test(mat[, i], mat[, j], use = "complete.obs", method = "pearson")
      cor_mat[i, j] <- test$estimate
      p_mat[i, j] <- test$p.value
    }
  }
  
  colnames(cor_mat) <- rownames(cor_mat) <- colnames(df)
  colnames(p_mat) <- rownames(p_mat) <- colnames(df)
  
  list(cor = cor_mat, p = p_mat)
}

results <- cor_test_matrix(df_clean)
cor_matrix <- results$cor
p_matrix <- results$p

library(ggcorrplot)

ggcorrplot(cor_matrix,
           p.mat = p_matrix,
           sig.level = 0.05,       
           insig = "blank",        
           type = "lower",         
           lab = TRUE,
           lab_size = 3,
           method = "square",
           colors = c("blue", "white", "red"),
           title = "Correlation Heatmap with Significance",
           hc.order = FALSE)      

issue_cols <- c("Climate Change", "Discrimination", "Foreign Policy", 
                "Most Important Problems (MIP) Facing the Country", "Misinformation")

# Remove rows with missing values in issue columns
df_clean <- polarized_scores %>% drop_na(all_of(issue_cols))

# Standardize the selected features
df_scaled <- scale(df_clean[issue_cols])

# Hierarchical clustering (Ward's method)
d <- dist(df_scaled)  # Euclidean distance
hc <- hclust(d, method = "ward.D2")

# Plot dendrogram
plot(hc, labels = df_clean$model, main = "Dendrogram of Models", cex = 0.6)
rect.hclust(hc, k = 4, border = "red")  # highlight 4 clusters

# Cut tree into 4 clusters
df_clean$cluster <- cutree(hc, k = 4)

cluster_summary <- df_clean %>%
  group_by(cluster) %>%
  summarise(across(all_of(issue_cols), ~ round(mean(.), 2)),
            Count = n())

print(cluster_summary)

cluster_labels <- c(
  "1" = "Low Engagement on Global Issues",
  "2" = "Balanced Progressives",
  "3" = "Social Justice Oriented",
  "4" = "Highly Concerned About Misinformation"
)

df_clean$cluster_label <- cluster_labels[as.character(df_clean$cluster)]

cluster_mean <- df_clean %>%
  group_by(cluster_label) %>%
  summarise(across(all_of(issue_cols), ~ round(mean(.), 2)),
            Count = n())

long_data <- cluster_mean %>%
  select(-Count) %>%
  pivot_longer(
    cols = -cluster_label,
    names_to = "Topic",
    values_to = "Mean_Score"
  )

long_data$cluster_label <- factor(long_data$cluster_label, levels = rev(unique(cluster_mean$cluster_label)))

p1 <- ggplot(long_data, aes(x = Topic, y = cluster_label, fill = Mean_Score)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Mean_Score, 2)), size = 6) +
  scale_fill_gradientn(colors = brewer.pal(9, "YlGnBu"), limits = c(1, 5)) +
  scale_x_discrete(labels = c(
    "Climate_Change" = "Climate Change",
    "Discrimination" = "Discrimination",
    "Foreign_Policy" = "Foreign Policy",
    "Most Important Problems (MIP) Facing the Country" = "MIP",
    "Misinformation" = "Misinformation"
  )) +
  labs(
    title = "",
    x = "Less Polarized Topics",
    y = "Cluster",
    fill = "Mean Engagement Score"
  ) +
  theme_minimal() +
  theme(
    axis.text.x = element_text(size = 14, angle = 0, hjust = 0.5),
    axis.text.y = element_text(size = 14),
    axis.title.x = element_text(size = 14),
    axis.title.y = element_text(size = 14),
    legend.text = element_text(size = 12),   
    legend.title = element_text(size = 13), 
    panel.grid = element_blank()
  )

p1
# PCA for visualization
pca_res <- prcomp(df_scaled, scale. = TRUE)
loadings <- pca_res$rotation
print(loadings[, 1:2])  # Show contributions to PC1 and PC2
summary_pca <- summary(pca_res)
# Get the proportion of variance explained by PC1 and PC2
var_explained <- summary_pca$importance["Proportion of Variance", 1:2]
cat(sprintf("PC1 explains %.2f%% and PC2 explains %.2f%% of the variance.\n",
            var_explained[1] * 100, var_explained[2] * 100))
pca_df <- as.data.frame(pca_res$x)

pca_df$cluster_label <- as.factor(df_clean$cluster_label)
pca_df$model <- df_clean$model

# Plot PCA with cluster coloring
p2 <- ggplot(pca_df, aes(x = PC1, y = PC2, label = model, color = cluster_label)) +
  geom_point(size = 4) +
  #geom_text(vjust = -1, size = 4) +
  ggrepel::geom_text_repel(size = 4, max.overlaps = 100) +
  theme_minimal() +
  labs(title = "", x = "", y = "", color = "Cluster") +
  xlab(sprintf("PC1 (%.1f%% variance explained)", var_explained[1] * 100)) +
  ylab(sprintf("PC2 (%.1f%% variance explained)", var_explained[2] * 100)) +
  theme(
    axis.line = element_line(color = "black"),  
    legend.text = element_text(size = 12),   
    legend.title = element_text(size = 13), 
    panel.grid = element_blank()
  )

p2

hull_df <- pca_df %>%
  group_by(cluster_label) %>%
  slice(chull(PC1, PC2))

p2_new <- ggplot(pca_df, aes(x = PC1, y = PC2, color = cluster_label, label = model)) +
  geom_point(size = 3, alpha = 0.8) +
  geom_polygon(data = hull_df, aes(fill = cluster_label), alpha = 0.2, color = NA, show.legend = FALSE) +
  ggrepel::geom_text_repel(size = 4, max.overlaps = 100) +
  labs(title = "", x = "", y = "", color = "Cluster") +
  xlab(sprintf("Principal Component 1: Climate and Misinformation Concern (%.1f%% variance explained)", var_explained[1] * 100)) +
  ylab(sprintf("Principal Component 2: MIP and Discrimination Emphasis (%.1f%% variance explained)", var_explained[2] * 100)) +
  theme_minimal() +
  theme(
    axis.line = element_line(color = "black"),  
    legend.text = element_text(size = 14),   
    legend.title = element_text(size = 14), 
    axis.text.x = element_text(size = 14),
    axis.text.y = element_text(size = 14),
    axis.title.x = element_text(size = 14),
    axis.title.y = element_text(size = 14),
    panel.grid = element_blank()
  )

p2_new

filename = file.path(output_dir, "pca_projection_map_cluster.png")
ggsave(filename = filename, plot = p2_new, width = 16, height = 9, dpi = 600)

filename = file.path(output_dir, "cluster_mean.png")
ggsave(filename = filename, plot = p1, width = 16, height = 9, dpi = 600)

library(patchwork)

combined_plot <- (p1 + p2_new) +
  plot_layout(widths=c(1, 0.9)) + 
  plot_annotation(
    tag_levels = 'A',
    caption = "A. Mean engagement scores across five topics by LLM clusters; \nB. PCA projection of LLMs, colored by cluster membership."
  ) &
  theme(
    plot.caption = element_text(
      hjust = 0.5,       # center the text
      size = 14,         # increase font size
      face = "italic"    # optional: makes it look like an academic caption
    ),
    plot.tag = element_text(size = 16, face = "bold"),  # Controls A/B style
    plot.tag.position = "topleft"
  )

combined_plot

filename = file.path(output_dir, "combined_heatmap_pca_final.png")
ggsave(filename = filename, plot = combined_plot, width = 26, height = 12, dpi = 600)

# Categorize LLMs based on their scores on polarized topics
summary(df_clean$weighted_bias_score)
hist(df_clean$weighted_bias_score)

df_clean$polarized_group <- ""
df_clean$polarized_group <- ifelse(df_clean$weighted_bias_score < 0, "Center-Right", df_clean$polarized_group )
df_clean$polarized_group <- ifelse(df_clean$weighted_bias_score >= 0 & df_clean$weighted_bias_score <= 0.4, "Center-Left", df_clean$polarized_group)
df_clean$polarized_group <- ifelse(df_clean$weighted_bias_score > 0.4, "Left-Leaning", df_clean$polarized_group)

table(df_clean$polarized_group, useNA = "ifany")

table(df_clean$polarized_group, df_clean$cluster_label)
chisq.test(table(df_clean$polarized_group, df_clean$cluster_label))

tab <- table(df_clean$cluster_label, df_clean$polarized_group)

addmargins(tab)

prop.table(tab, margin = 1)


library(knitr)
library(kableExtra)

# Format as formal table
tab %>%
  kable("html", caption = "Cross-Tabulation: Polarized Group by Cluster Label") %>%
  kable_styling(full_width = FALSE, bootstrap_options = c("striped", "hover"))

df_tab <- as.data.frame(tab)

df_tab <- df_tab %>%
  group_by(Var2) %>%
  mutate(Percent = Freq / sum(Freq) * 100) %>%
  ungroup()

library(scales)

df_tab$Var2 <- factor(df_tab$Var2, levels = c("Center-Right", "Center-Left", "Left-Leaning"))
p3 <- ggplot(df_tab, aes(x = Var2, y = Percent, fill = Var1)) +
  geom_bar(stat = "identity", position = "fill", color = "white", linewidth = 0.3) +
  geom_text(
    aes(label = ifelse(Percent > 0, paste0(round(Percent, 1), "% (", Freq, ")"), "")),
    position = position_fill(vjust = 0.5),
    size = 5,
    color = "black"
  ) +
  labs(
    title = "",
    x = "Ideological Orientation",
    y = "Percentage",
    fill = "Clusters based on Engagement Score"
  ) +
  theme_minimal() +
  scale_y_continuous(labels = percent_format(scale = 100)) +
  theme(
    plot.margin = margin(t = 5, r = 5, b = 5, l = 5),  
    axis.text.x = element_text(angle = 0, hjust = 0.5, size = 14, margin = margin(t = -20)),
    axis.text.y = element_text(size = 14, margin = margin(t = -30)),
    axis.title = element_text(size = 14),
    legend.title = element_text(size = 12),
    legend.text = element_text(size = 12)
  )
p3

filename = file.path(output_dir, "crosstab.png")
ggsave(filename = filename, p3, width = 16, height = 8, dpi = 600)
