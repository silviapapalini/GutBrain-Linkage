# --- Load Required Libraries ---
library(tidyverse)
library(umap)
library(ggrepel)

# --- Set Working Directory ---
setwd("P:/3033006.01/Silvia/scripts")


# --- Load and Filter Data ---
X <- read_csv("gathering_info_models_11052025.csv") %>%
  dplyr::filter(mixture > 10, test_recon_nIPD < 7, test_recon_IPD < 7, test_corr > 1)# remove the filtering or change it as needed

# --- Select and Scale Features ---
features <- X %>%
  select(model, test_recon_IPD, test_corr, test_recon_nIPD, mixture, nlat, lambda0, lambda1, lambda2, lambda3,
         test_sparse_IPD, test_sparse_nIPD) %>% # select those you need for clustering
  column_to_rownames("model") %>%
  scale()

# --- Run UMAP ---
config <- umap.defaults
config$n_neighbors <- 18
config$min_dist <- 0.01
config$metric <- "euclidean"
config$random_state <- 10

umap_result <- umap(features, config = config)
umap_df <- as.data.frame(umap_result$layout) %>%
  mutate(model = as.integer(rownames(features)))

# --- K-means Clustering ---
k <- 5
set.seed(123)
kmeans_result <- kmeans(features, centers = k, nstart = 10)

umap_df$cluster <- as.factor(kmeans_result$cluster)
umap_df$distance_to_center <- sqrt(
  rowSums((features - kmeans_result$centers[kmeans_result$cluster, ])^2))

# --- Get Closest Points to Each Cluster Center ---
closest_points <- umap_df %>%
  group_by(cluster) %>%
  slice_min(distance_to_center, n = 1) %>%
  ungroup()

# --- Plot UMAP with Clusters and Highlighted Closest Points ---
ggplot(umap_df, aes(x = V1, y = V2, color = cluster, label = model)) +
  geom_point(size = 3, alpha = 0.7) +
  geom_text_repel(size = 4, show.legend = FALSE) +
  geom_point(data = closest_points, aes(x = V1, y = V2),
             color = "black", size = 4, shape = 21, fill = "yellow", stroke = 1.5) +
  geom_text(data = closest_points, aes(label = model), vjust = 2, size = 5, color = "black") +
  labs(
    title = paste("UMAP with K-means Clustering (k =", k, ")"),
    x = "UMAP1", y = "UMAP2", color = "Cluster"
  ) +
  theme_minimal(base_size = 14)
