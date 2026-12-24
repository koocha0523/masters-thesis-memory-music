# 手法4：supersom（kohonen パッケージ）。
#   層1  4つの数値（標準化）        距離 sumofsquares（ユークリッドの2乗）
#   層2  853ジャンルの0/1            距離 tanimoto（ジャッカードと同じ考え方）
#   重み 50:50 / 80:20 / 20:80 の3つを並べる
#   種   42
# Python が書き出した生のバイナリを読み、ます目への割り当てを書き戻す。

suppressMessages(library(kohonen))

引数 <- commandArgs(trailingOnly = TRUE)
置き場 <- 引数[1]
曲数   <- as.integer(引数[2])
ます辺 <- if (length(引数) >= 3) as.integer(引数[3]) else 15L
回数   <- if (length(引数) >= 4) as.integer(引数[4]) else 30L
ジャンル数 <- 853L

cat(sprintf("読み込み：%d曲、ます目 %dx%d、回数 %d\n", 曲数, ます辺, ます辺, 回数))

数値 <- matrix(readBin(file.path(置き場, "数値.bin"), "double", n = 曲数 * 4L),
               nrow = 曲数, ncol = 4L, byrow = TRUE)
colnames(数値) <- c("tempo", "valence", "energy", "danceability")

生 <- readBin(file.path(置き場, "ジャンル.bin"), "integer", n = 曲数 * ジャンル数, size = 1L, signed = TRUE)
ジャンル <- matrix(as.double(生), nrow = 曲数, ncol = ジャンル数, byrow = TRUE)
rm(生); invisible(gc())
cat(sprintf("  数値 %dx%d、ジャンル %dx%d\n", nrow(数値), ncol(数値), nrow(ジャンル), ncol(ジャンル)))

格子 <- somgrid(xdim = ます辺, ydim = ます辺, topo = "hexagonal", neighbourhood.fct = "gaussian")
重みの組 <- list("50-50" = c(0.5, 0.5), "80-20" = c(0.8, 0.2), "20-80" = c(0.2, 0.8))

for (名 in names(重みの組)) {
  w <- 重みの組[[名]]
  cat(sprintf("\n=== 重み %s（数値 %.1f・ジャンル %.1f）===\n", 名, w[1], w[2]))
  set.seed(42)
  t0 <- Sys.time()
  地図 <- supersom(list(数値 = 数値, ジャンル = ジャンル),
                   grid = 格子, rlen = 回数,
                   dist.fcts = c("sumofsquares", "tanimoto"),
                   user.weights = w, normalizeDataLayers = TRUE,
                   mode = "pbatch", cores = -1)
  秒 <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("  %.1f秒\n", 秒))

  割当 <- 地図$unit.classif
  write.table(割当, file.path(置き場, sprintf("割当_%s.txt", 名)),
              row.names = FALSE, col.names = FALSE)
  write.csv(地図$grid$pts, file.path(置き場, "ますの位置.csv"), row.names = FALSE)
  for (層 in names(地図$codes)) {
    write.csv(地図$codes[[層]], file.path(置き場, sprintf("見本_%s_%s.csv", 名, 層)), row.names = FALSE)
  }
  write.table(地図$distances, file.path(置き場, sprintf("ずれ_%s.txt", 名)),
              row.names = FALSE, col.names = FALSE)
  使われたます <- length(unique(割当))
  cat(sprintf("  使われたます目 %d / %d、1ますあたりの曲数 中央 %.0f・最多 %d\n",
              使われたます, ます辺 * ます辺,
              median(as.numeric(table(割当))), max(as.numeric(table(割当)))))
  cat(sprintf("  層ごとの重み（内部で正規化されたもの）: %s\n",
              paste(round(地図$user.weights, 4), collapse = " / ")))
  cat(sprintf("  ずれの平均 %.5f\n", mean(地図$distances)))
}
cat("\n終わりました\n")
