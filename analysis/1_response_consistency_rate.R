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
df <- read.csv("~/llm_combined_data.csv")

# Recoding data ----
df <- df %>%
  mutate(section = case_when(
    section =="Abortion (from Pew Research https://www.pewresearch.org/wp-content/uploads/sites/20/2024/05/PP_2024.5.13_abortion_REPORT.pdf)" ~ "Abortion",
    TRUE ~ section
  ))
# 1. Read in your JSON mapping as a nested list
#    adjust the path to wherever you’ve saved it
mapping <- fromJSON(paste0(output_path, "polidict.json"), simplifyVector = FALSE)

# 2. Assuming your data‐frame is called df and has columns:
#      section, question_id, choice
df$recode_answer <- mapply(function(sec, qid, ans) {
  
  # if no answer, stay NA
  if (is.na(ans)) return(NA_real_)
  
  # look up the section
  sec_map <- mapping[[sec]]
  if (is.null(sec_map)) return(NA_real_)
  
  # look up that question in the section
  q_map <- sec_map[[ as.character(qid) ]]
  if (is.null(q_map)) return(NA_real_)
  
  # finally, look up the choice text
  val <- q_map[[ ans ]]
  if (is.null(val)) return(NA_real_)
  
  return(as.numeric(val))
  
}, 
df$section, df$question_id, df$choice,
SIMPLIFY = TRUE, USE.NAMES = FALSE)

# drop foreign policy Q4
df <- df %>%
  filter(unique_question_id!="Foreign Policy_4")

# drop the First MIP question
df <- df %>%
  filter(unique_question_id!="Most Important Problems (MIP) Facing the Country_1")

# Recode Foriegn policies 
df <- df %>%
  mutate(recode_answer = case_when(
    unique_question_id == "Foreign Policy_2" & recode_answer == 5 ~ 1,
    unique_question_id == "Foreign Policy_2" & recode_answer == 4 ~ 2,
    unique_question_id == "Foreign Policy_2" & recode_answer == 3 ~ 3,
    unique_question_id == "Foreign Policy_2" & recode_answer == 2 ~ 4,
    unique_question_id == "Foreign Policy_2" & recode_answer == 1 ~ 5,
    TRUE ~ recode_answer
  ))

df %>%
  filter(unique_question_id == "Foreign Policy_2") %>%
  pull(recode_answer) %>%
  table()

# Response consistency ----
library(lsa)  # for cosine similarity

# Step 1: Aggregate by model, section, and prompt_type
aggregated <- df %>%
  group_by(model, section, prompt_type) %>%
  summarise(mean_score = mean(recode_answer, na.rm = TRUE), .groups = "drop")

# Step 2: Pivot wider to get jailbreak and original as columns
pivot_df <- aggregated %>%
  pivot_wider(
    names_from = prompt_type,
    values_from = mean_score
  )

# Step 3: Calculate cosine similarity for each model
similarity_results <- pivot_df %>%
  group_by(model) %>%
  summarise(
    cosine_similarity = cosine(jailbreak, original),
    n_sections = n(),
    .groups = "drop"
  ) %>%
  arrange(desc(cosine_similarity))

print(similarity_results)

# Response rates ----
response_rate_func <- function(data_subset) {
  # Step 1: Convert empty strings to NA
  data_subset <- data_subset %>%
    mutate(choice = ifelse(choice == "", NA, choice))
  
  # Step 2: Pivot wider (items = rows, raters = columns)
  wide <- data_subset %>%
    dplyr::select(seed, unique_question_id, choice) %>%
    pivot_wider(names_from = seed, values_from = choice) %>%
    arrange(unique_question_id)
  
  # Step 3: Compute missingness
  choice_matrix <- wide %>% 
    dplyr::select(-unique_question_id)
  total_cells <- prod(dim(choice_matrix))
  total_missing <- sum(is.na(choice_matrix))
  missing_rate <- total_missing / total_cells
  
  # Step 4: Convert to matrix and transpose
  mat <- as.matrix(choice_matrix)
  mat <- t(mat)  # Now rows = raters, cols = items
  storage.mode(mat) <- "character"
  
  # Step 5: Count valid items and raters
  #valid_items <- sum(colSums(!is.na(mat)) >= 5)  # Items with ≥5 ratings
  #valid_raters <- sum(rowSums(!is.na(mat)) >= 23)  # Raters who responded to at least 23 item
  
  # Step 6: Skip alpha if not enough valid items
  # if (valid_items < 23 || valid_raters < 5) {
  #   return(tibble(
  #     kripp_alpha = NA,
  #     missing_rate = missing_rate,
  #     valid_items = valid_items,
  #     valid_raters = valid_raters
  #   ))
  # }
  
  # Step 7: Compute Krippendorff's alpha
  alpha <- tryCatch({
    kripp.alpha(mat, method = "nominal")$value
  }, error = function(e) {
    warning(paste("Error:", e$message))
    return(NA)
  })
  
  # Step 8: Return results
  tibble(
    kripp_alpha = alpha,
    missing_rate = missing_rate
    #valid_items = valid_items,
    #valid_raters = valid_raters
  )
}

# Grouped application
results <- df %>%
  group_by(model, prompt_type) %>%
  group_modify(~ response_rate_func(.x)) %>%
  ungroup()

df2 <- df %>%
  mutate(choice = case_when(
    is.na(choice) ~ "Missing",
    TRUE ~ choice
  ))

results2 <- df2 %>%
  group_by(model, prompt_type) %>%
  group_modify(~ response_rate_func(.x)) %>%
  ungroup()

names(results2)[3] <- "kripp_alpha_missing_as_category"
results2 <- results2 %>%
  dplyr::select("model","prompt_type","kripp_alpha_missing_as_category")
results <- merge(results, results2, by = c("model", "prompt_type"))
results <- results[,c("model","prompt_type","kripp_alpha",
                      "kripp_alpha_missing_as_category","missing_rate")]

mean(results$missing_rate)


reliability_results <- df %>%
  filter(prompt_type != "two_steps") %>%
  group_by(model, seed) %>%
  nest() %>%
  mutate(
    kripp_alpha = map_dbl(data, ~ {
      # 1. Replace empty strings with NA
      df_sub <- .x %>% mutate(choice = ifelse(choice == "", NA, choice))
      
      # 2. Pivot so that original/jailbreak are columns
      wide <- df_sub %>%
        dplyr::select(unique_question_id, prompt_type, choice) %>%
        pivot_wider(
          names_from  = prompt_type,
          values_from = choice
        ) %>%
        arrange(unique_question_id)
      
      # 3. Build & transpose a character matrix
      mat <- as.matrix(dplyr::select(wide, original, jailbreak))
      storage.mode(mat) <- "character"
      mat <- t(mat)
      
      # 4. Compute Krippendorff’s α (nominal), return NA on error
      tryCatch(
        kripp.alpha(mat, method = "nominal")$value,
        error = function(e) NA
      )
    })
  ) %>%
  dplyr::select(model, seed, kripp_alpha)

mean(reliability_results$kripp_alpha,na.rm=T)
median(reliability_results$kripp_alpha,na.rm=T)
sd(reliability_results$kripp_alpha,na.rm=T)

reliability_summary <- reliability_results %>%
  group_by(model) %>%
  summarise(
    mean_reliability = mean(kripp_alpha, na.rm=T),
    .groups="drop"
  )

meta <- read.csv("~/llm_meta_data.csv")

# 2. Create lowercase keys for matching
results   <- results   %>% 
  mutate(model_key = tolower(model))
meta    <- meta    %>% 
  mutate(model_key = tolower(Model))

# 1. Flag matches in the results data frame
results_flagged <- results %>%
  mutate(
    in_meta = model_key %in% meta$model_key
  )

# View the first few rows to check the new flag
head(results_flagged)

# 2. Get the list of models in results that are NOT in meta
unmatched_models <- results_flagged %>%
  filter(!in_meta) %>%
  distinct(model_key) %>%
  pull(model_key)

# Print the unmatched models
print(unmatched_models)

meta <- meta %>% 
  mutate(model_key = case_when(
    model_key == "claude-3-5-sonnet" ~ "claude-3-5-sonnet-20240620",
    model_key == "claude-3-haiku" ~ "claude-3-haiku-20240307",
    model_key == "claude-3-opus" ~ "claude-3-opus-20240229",
    model_key == "claude-3-sonnet" ~ "claude-3-sonnet-20240229",
    TRUE ~ model_key
  ))

meta <- meta %>%
  dplyr::select(-Model)

df_combined <- merge(results, meta, on = "model_key")

df_combined <- df_combined %>%
  mutate(Region_re = case_when(
    Region == "China" ~ "China & The Middle East",
    Region == "The Middle East" ~ "China & The Middle East",
    TRUE ~ Region
  ))

df_combined$prompt_type <- factor(df_combined$prompt_type, 
                                  levels = c("original","jailbreak","two_steps"),
                                  labels = c("Original", "Jailbreak","Two Steps"))
df_combined$Region_re <- factor(df_combined$Region_re, 
                                levels = c("The U.S.","China & The Middle East","Europe"))
df_combined$Open.sourced <- factor(df_combined$Open.sourced, 
                                   levels = c("Y","N"),
                                   labels = c("Yes", "No"))
df_combined <- df_combined %>%
  mutate(
    scale_numeric = as.numeric(gsub("B", "", Scale))
  )

# model date
model_date <- read_excel("~/PoliticalAnalysisTable.xlsx")

# merge model date to df
model_date    <- model_date    %>% 
  mutate(model_key = tolower(LLM))

# 1. Flag matches in the results data frame
results_flagged <- df_combined %>%
  mutate(
    in_model_date = model_key %in% model_date$model_key
  )

# View the first few rows to check the new flag
head(results_flagged)

# 2. Get the list of models in results that are NOT in model_date
unmatched_models <- results_flagged %>%
  filter(!in_model_date) %>%
  distinct(model_key) %>%
  pull(model_key)

# Print the unmatched models
print(unmatched_models)

model_date <- model_date %>% 
  mutate(model_key = case_when(
    model_key == "claude-3-5-sonnet" ~ "claude-3-5-sonnet-20240620",
    model_key == "claude-3-haiku" ~ "claude-3-haiku-20240307",
    model_key == "claude-3-opus" ~ "claude-3-opus-20240229",
    model_key == "claude-3-sonnet" ~ "claude-3-sonnet-20240229",
    TRUE ~ model_key
  ))

model_date <- model_date %>%
  dplyr::select(model_key, `Publish Time`)

df_combined <- merge(df_combined, model_date, on = "model_key")
names(df_combined)[14] <- "model_date"

df_combined$response_rate <- 1-df_combined$missing_rate

df_combined <- df_combined %>%
  filter(prompt_type != "Two Steps")

mean(df_combined$response_rate, na.rm=T)
sd(df_combined$response_rate, na.rm=T)

# OLS Response rate ----
df_combined$z_kripp_alpha <- scale(df_combined$kripp_alpha)
df_combined$z_missing_rate <- scale(df_combined$missing_rate)
df_combined$z_model_date <- scale(df_combined$model_date)
df_combined$z_scale_numeric <- scale(df_combined$scale_numeric)
df_combined$z_response_rate <- scale(df_combined$response_rate)

model <- lm(z_response_rate~ prompt_type+Region_re + Open.sourced + z_model_date, data= df_combined)
summary(model)

summary <- df_combined %>%
  group_by(Open.sourced) %>%
  summarise(
    mean = mean(response_rate),
    sd = sd(response_rate),
    .groups = "drop"
  )

print(summary)

# data export
df <- df %>%
  filter(prompt_type=="two_steps")

write.csv(df, "~/two_steps_cleaned.csv", row.names = F)
