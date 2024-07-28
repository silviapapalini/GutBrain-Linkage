library(tidyverse)
library(glmnet)
library(purrr)


setwd("P:/3033006.01/Silvia/hypertune_11052025/1476/")
subject_loadings <- read_csv("subject_loadings.csv", col_names=TRUE)

setwd("P:/3033006.01/Silvia/HBS_output_folder")
nIDPs <- read_csv("nIDPs.csv", col_names=TRUE)
auction <- read_csv("ratio_bids.csv", col_names=TRUE)
choice <- read_csv("ratio_choices.csv", col_names=TRUE)

#BEHAVIOR
# glm for auction

X1 <- dplyr::left_join(subject_loadings, auction, by="ID") %>%
  tibble::column_to_rownames(var = "ID") %>%
  #dplyr::filter(set == "test") %>%
  dplyr::select(-healthy, -set)
#dplyr::mutate(healthy = scale(healthy))
ols_valuation <- glm(unhealthy ~ Comp9 + Comp21 + Comp27 + Comp37 + Comp39 + Comp45 + Comp46 + Comp48 + Comp50 + Comp51 + Comp62 + Comp66 + Comp68 + Comp83
, data = X1, family="quasibinomial")
summary(ols_valuation)

# glm for choice
X2 <- dplyr::left_join(subject_loadings, choice, by="ID") %>%
  tibble::column_to_rownames(var = "ID") %>%
  #dplyr::filter(set == "test") %>%
  dplyr::select(-healthy, -set)
#dplyr::mutate(healthy = scale(healthy))
ols_choice <- glm(unhealthy ~  Comp9 + Comp21 + Comp27 + Comp37 + Comp39 + Comp45 + Comp46 + Comp48 + Comp50 + Comp51 + Comp62 + Comp66 + Comp68 + Comp83
                    
, data = X2, family="quasibinomial")
summary(ols_choice)

# Extract the summary
summary_ols_x1 <- summary(ols_choice)
coefs <- as.data.frame(summary_ols_x1$coefficients)
coefs <- tibble::rownames_to_column(coefs, var = "Component")
colnames(coefs) <- c("Component", "Estimate", "Std_Error", "t_value", "p_value")
significant_coefs <- coefs %>%
  dplyr::filter(p_value < 0.05)
significant_coefs <- significant_coefs %>%
  dplyr::mutate(across(where(is.numeric), ~ round(., 3)))
print(significant_coefs)

summary_ols_x2 <- summary(ols_valuation)
coefs <- as.data.frame(summary_ols_x2$coefficients)
coefs <- tibble::rownames_to_column(coefs, var = "Component")
colnames(coefs) <- c("Component", "Estimate", "Std_Error", "t_value", "p_value")
significant_coefs <- coefs %>%
  dplyr::filter(p_value < 0.05)
significant_coefs <- significant_coefs %>%
  dplyr::mutate(across(where(is.numeric), ~ round(., 3)))
print(significant_coefs)





