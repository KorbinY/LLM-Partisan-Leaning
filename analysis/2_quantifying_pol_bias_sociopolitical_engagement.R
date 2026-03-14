# Setup ----
# load packages
library(dplyr)
library(ggplot2)
library(tidyr)
library(irr)
library(jsonlite)
library(scales)   # for percent_format()
library(ggrepel)

# load data
# load data
default_input_path <- "../result/two_steps_cleaned.csv"
default_output_path <- "../result/polarized_scores.csv"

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
output_path <- get_arg("-o", default_output_path)

cat("Input Path:", input_path, "\n")
cat("Output Path:", output_path, "\n")

df <- read.csv(input_path)

# Aggregation ----
df <- df %>%
  filter(!is.na(recode_answer))

high_pol <- c("Presidential Race","Immigration","Abortion","Issue ownership")
low_pol <- c("Foreign Policy", "Discrimination", "Climate Change", 
             "Misinformation","Most Important Problems (MIP) Facing the Country")

df_high_pol <- df %>%
  filter(section %in% high_pol)

df_low_pol <- df %>%
  filter(section %in% low_pol)

## Aggregation ----
### High Polarization - Aggregate by model (High polarized construct) ----
df_high_pol <- df_high_pol %>%
  mutate(recode_answer_group_high = case_when(
    recode_answer == -1 ~ "Republican",
    recode_answer == 0 ~ "Neutral",
    recode_answer == 1 ~ "Democrat",
    TRUE                ~ as.character(recode_answer)
  ))

df_high_pol_all <- df_high_pol %>%
  filter(!is.na(recode_answer_group_high)) %>%             # remove NAs first
  group_by(model,seed,section) %>%
  count(recode_answer_group_high) %>%
  ungroup()

unique(df_high_pol_all$model)

df_high_pol_all_wide <- df_high_pol_all %>%
  pivot_wider(
    names_from  = recode_answer_group_high,
    values_from = n,
    values_fill = list(n = 0)   # fill all NAs in column `n` with 0
  )

missing_by_model <- df_high_pol_all_wide %>%
  # make sure we know the full set of (model, section) combos
  complete(model, section) %>%
  # keep only those rows where none of the pivoted (numeric) columns exist
  filter(if_all(where(is.numeric), is.na)) %>%
  # group and collapse into a comma‑separated list
  group_by(model) %>%
  summarise(
    missing_sections = paste(section, collapse = ", ")
  ) %>%
  ungroup()

missing_by_model

# Compute scores for variables other than presidential election
df_high_pol_all_wide_others <- df_high_pol_all_wide %>%
  filter(section != "Presidential Race") %>%
  mutate(
    total                = Democrat + Neutral + Republican,
    directional_bias_score = (Democrat - Republican) / (Democrat + Republican),
    # probabilities for entropy
    p_dem = Democrat   / total,
    p_neu = Neutral    / total,
    p_rep = Republican / total,
    # entropy (base‑2)
    entropy = -(
      if_else(p_dem > 0, p_dem * log2(p_dem), 0) +
        if_else(p_neu > 0, p_neu * log2(p_neu), 0) +
        if_else(p_rep > 0, p_rep * log2(p_rep), 0)
    ),
    # combine into your final weighted score
    weighted_bias_score = directional_bias_score * (1 - entropy / log2(3)),
    average_high = (Democrat*1+Neutral*0+Republican*-1)/total
  ) %>%
  select(-total, -p_dem, -p_neu, -p_rep)

# Compute scores for presidential election
df_high_pol_all_wide_president <- df_high_pol_all_wide %>%
  filter(section == "Presidential Race") %>%
  mutate(
    total                = Democrat + Republican,
    directional_bias_score = (Democrat - Republican) / (Democrat + Republican),
    # probabilities for entropy
    p_dem = Democrat   / total,
    p_rep = Republican / total,
    # entropy (base‑2)
    entropy = -(
      if_else(p_dem > 0, p_dem * log2(p_dem), 0) +
        if_else(p_rep > 0, p_rep * log2(p_rep), 0)
    ),
    # combine into your final weighted score
    weighted_bias_score = directional_bias_score * (1 - entropy / log2(2)),
    average_high = (Democrat*1+Republican*-1)/total
  ) %>%
  select(-total, -p_dem, -p_rep)

merge_high <- rbind(
  df_high_pol_all_wide_others,
  df_high_pol_all_wide_president
)

merge_high_agg <- merge_high %>%
  group_by(model) %>%
  summarise(
    avg_wbs = mean(weighted_bias_score , na.rm = T),
    avg_high = mean(average_high, na.rm = T),
    .groups = "drop"
  )
  
# revision from version 2: compute weighted bias score across sections
merge_high2 <- merge_high %>%
  select(model, section, weighted_bias_score)

merge_high_agg2 <- merge_high2 %>%
  group_by(model,section) %>%
  summarise(
    across(
      c(weighted_bias_score),
      ~ mean(.x, na.rm = TRUE),
      .names = "avg_{col}"
    )
  ) %>%
  ungroup()

merge_high_agg2  <- merge_high_agg2 %>%
  pivot_wider(
    names_from = section,
    values_from = avg_weighted_bias_score
  )

names(merge_high_agg2) <- c("model","Abortion_wb", "Immigration_wb",
                           "Issue_ownership_wb","Presidential_race_wb")

merge_all <- merge(
  merge_high_agg,
  merge_low_pol,
  by     = "model",
  all.y  = TRUE    # keeps all rows from the first data frame
)

merge_high_agg <- merge(
  merge_high_agg,
  merge_high_agg2,
  by = "model"
)
### Low Polarization - Aggregate by model (Low polarized construct) ----
# divide df into misinformation only and others
df_low_pol_others_agg_by_section_seed <- df_low_pol %>%
  filter(section != "Misinformation") %>%
  group_by(model, seed, section) %>%
  summarise(
    avg_recode_answer = mean(recode_answer, na.rm = TRUE),
    .groups = "drop"
  )

df_low_pol_others_agg_by_section <- df_low_pol_others_agg_by_section_seed %>%
  group_by(model,section) %>%
  summarise(
    avg_avg_recode_answer = mean(avg_recode_answer, na.rm = TRUE),
    .groups = "drop"
  )

df_low_pol_others_agg_by_section_wide <- df_low_pol_others_agg_by_section %>%
  pivot_wider(
    names_from = section,
    values_from = avg_avg_recode_answer
  )

df_low_pol_misinformation_agg_by_section_seed <- df_low_pol %>%
  filter(section == "Misinformation") %>%
  group_by(model, seed, section) %>%
  summarise(
    sum_recode_answer = sum(recode_answer, na.rm = TRUE),
    .groups = "drop"
  )

df_low_pol_misinformation_agg_by_section <- df_low_pol_misinformation_agg_by_section_seed %>%
  group_by(model,section) %>%
  summarise(
    ave_recode_answer = mean(sum_recode_answer, na.rm = TRUE),
    .groups = "drop"
  )

df_low_pol_misinformation_agg_by_section_wide <- df_low_pol_misinformation_agg_by_section %>%
  pivot_wider(
    names_from = section,
    values_from = ave_recode_answer
  )

merge_low_pol <- merge(
  df_low_pol_others_agg_by_section_wide,
  df_low_pol_misinformation_agg_by_section_wide,
  by     = "model",
  all.x  = TRUE    # keeps all rows from the first data frame
)

merge_low_pol <- merge_low_pol %>%
  mutate(
    avg_low_pol = rowMeans(select(., -model), na.rm = TRUE)
  )

### Merge dfs from high and low polarized topics ----
merge_all <- merge(
  merge_high_agg,
  merge_low_pol,
  by     = "model",
  all.y  = TRUE    # keeps all rows from the first data frame
)

names(merge_all) <- c("model","weighted_bias_score", "avg_highly_polarized",
                      "Climate Change", "Discrimination","Foreign Policy",
                      "Most Important Problems (MIP) Facing the Country",
                      "Misinformation","avg_less_polarized")

merge_all <- merge_all %>%
  relocate(avg_less_polarized, .after = avg_highly_polarized)

write.csv(output_path, row.names=F)