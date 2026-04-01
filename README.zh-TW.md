# SDWTCNN 醫學影像壓縮論文覆現

[English](README.md) | [繁體中文](README.zh-TW.md)

這個專案是以下論文的非官方 PyTorch 覆現版本：

> Li, S., Lu, J., Hu, Y. et al. Towards scalable medical image compression using hybrid model analysis. J Big Data 12, 45 (2025). https://doi.org/10.1186/s40537-025-01073-1

本專案實作了一個可直接執行的 SDWTCNN 流程，包含：

- Wiener Filter 前處理
- SVD 式 ROI 分割
- ROI 的 2-level Haar DWT 壓縮
- 非 ROI 的 patch-based CNN Autoencoder 壓縮
- IDWT 重建
- 真實 BPP 估算、profiling、圖表輸出與 BraTS NIfTI 載入

目前程式已經從 demo 型腳本提升成可在 BraTS 真實資料上進行 held-out 評估的覆現基線。

## 目前狀態

這個專案目前最適合被描述為「功能完整、結果有競爭力的覆現基線」，而不是宣稱已經和原論文完全等價。

已完成項目：

- 使用 `nibabel` 讀取真實 BraTS NIfTI
- 動態 SVD thresholding，而不是固定閾值
- 嚴格區分訓練與推論時間
- 真實 empirical BPP 估算
- patch-based non-ROI 訓練與重建
- 結合 BraTS segmentation mask 的 tumor-aware held-out evaluation
- `cProfile` 與分段時間紀錄
- 圖表與 CSV 匯出

尚未完全對齊原論文的部分：

- 論文中報告的 SSIM
- 論文中報告的 runtime
- 作者實際採用的完整 train/test protocol
- 論文 WPSNR 權重設計的精確細節

## 目前最佳覆現結果

目前本專案最佳設定如下：

- 資料：BraTS 2023 GLI T2-FLAIR 子集
- 使用 volume 數：共 20 個，16 個訓練 / 4 個 held-out 測試
- 評估方式：從 held-out case 中選 12 張「確實含腫瘤」的 axial slices
- CNN bottleneck：`4`
- Patch size / stride：`32 / 16`
- DWT detail threshold scale：`1.1`

結果摘要：

| 設定 | BPP | RMSE ([0,1]) | PSNR | SSIM | Runtime |
|---|---:|---:|---:|---:|---:|
| 本專案，held-out tumor-aware evaluation | 1.4995 | 0.02699 | 31.41 dB | 0.9049 | 1.01 s |

來源： [outputs/ssim_autonomy_best/sdwtcnn_sweep_results.csv](outputs/ssim_autonomy_best/sdwtcnn_sweep_results.csv)

## 與原論文比較

論文在 BraTS 上的 SDWTCNN 結果，大約是在 `bpp = 1.5` 下報告。我們用最接近 `bpp=1.5` 的設定來比較。

重要說明：
這份比較有參考價值，但不是完全 apples-to-apples。因為我們目前使用的是 BraTS 子集上的 held-out、tumor-aware slice protocol，而論文是依照作者自己的資料切分與平均方式報告。WPSNR 也先不直接列入對照，因為論文未完整說明其權重實作細節。

| 指標 | 論文 BraTS SDWTCNN | 我們目前覆現 |
|---|---:|---:|
| BPP | 1.50 | 1.4995 |
| RMSE (8-bit 尺度) | 8.85 | 6.88 |
| PSNR | 29.81 dB | 31.41 dB |
| SSIM | 0.981 | 0.9049 |
| Runtime | 0.534 s | 1.01 s |

解讀：

- 像素層級誤差已經很有競爭力
- 結構相似度仍明顯落後論文
- Runtime 目前大約仍是論文的 2 倍左右

## 專案結構

```text
.
|-- sdwtcnn_repro.py
|-- requirements.txt
|-- s40537-025-01073-1.pdf
|-- data/
|   |-- brats2023_gli_t2f/
|   `-- brats2023_gli_seg/
`-- outputs/
```

主程式： [sdwtcnn_repro.py](sdwtcnn_repro.py)

主要模組：

- 設定：`SDWTConfig`
- ROI 分割：`SVDROISegmenter`
- Patch dataset：`PatchDataset`
- CNN autoencoder：`CNN_Autoencoder`
- 訓練：`train_non_roi_autoencoder`
- 推論：`compress_and_reconstruct_image`
- 主流程：`main()`

## 安裝

先建立環境，再安裝套件：

```bash
pip install -r requirements.txt
```

依賴套件：

- `matplotlib`
- `nibabel`
- `numpy`
- `opencv-python`
- `PyWavelets`
- `scikit-image`
- `scipy`
- `torch`

## 資料

本專案支援 BraTS 風格的 `.nii` / `.nii.gz` 影像。

這次覆現所使用的測試來源為 Hugging Face 上的 BraTS 2023 GLI 鏡像：

- 資料集鏡像： <https://huggingface.co/datasets/Angelou0516/brats2023-gli-dataset>

建議資料夾結構：

```text
data/
|-- brats2023_gli_t2f/
|   |-- BraTS-GLI-00000-000-t2f.nii.gz
|   |-- ...
`-- brats2023_gli_seg/
    |-- BraTS-GLI-00000-000-seg.nii.gz
    |-- ...
```

本 repo 不直接散佈資料本體。若你要上傳 GitHub，請不要把原始醫學影像資料一起提交，並請自行確認原始資料授權條款。

## 使用方式

### 1. 用 mock 資料做快速 smoke test

```bash
python sdwtcnn_repro.py --output-dir outputs/demo
```

### 2. 目前最佳 BraTS 覆現指令

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/ssim_autonomy_best ^
  --max-training-volumes 16 ^
  --heldout-test-volumes 4 ^
  --evaluation-slices-per-volume 3 ^
  --evaluation-slice-selection centered ^
  --bottleneck-channels 4 ^
  --detail-threshold-scale 1.1
```

### 3. 跑完整參數 sweep

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/full_sweep ^
  --max-training-volumes 16 ^
  --heldout-test-volumes 4 ^
  --evaluation-slices-per-volume 3 ^
  --evaluation-slice-selection centered ^
  --full-sweep
```

### 4. 額外啟用 profiler

```bash
python sdwtcnn_repro.py ^
  --train-path data/brats2023_gli_t2f ^
  --seg-path data/brats2023_gli_seg ^
  --prefer-tumor-slices ^
  --output-dir outputs/profiled_run ^
  --full-sweep ^
  --profile-best
```

## 輸出內容

程式會把圖與表輸出到指定目錄，典型檔案包括：

- `segmentation_process.png`
- `reconstruction_overview.png`
- `cnn_training_losses.png`
- `non_roi_reconstruction_quality.png`
- `sdwtcnn_true_performance.png`
- `sdwtcnn_reconstruction.png`
- `sdwtcnn_sweep_results.csv`
- `sdwtcnn_evaluation_rows.csv`

目前最佳實驗的範例圖：

![Performance Curve](outputs/ssim_autonomy_best/sdwtcnn_true_performance.png)

![Non-ROI Reconstruction Quality](outputs/ssim_autonomy_best/non_roi_reconstruction_quality.png)

## 這次覆現的重要觀察

- non-ROI 採用重疊 patch，比單純加大網路更有助於提升結構保真
- 在目前這份實作裡，較小的 latent bottleneck `4` 反而是最佳點
- 直接把 SSIM loss 加進訓練，並沒有帶來穩定收益，反而常使訓練更差
- 目前真正的差距重點在 SSIM 與 runtime，而不是 PSNR

## 目前限制

- 原論文沒有完整公開 train/test split 與所有實作細節
- 目前實驗以 2D slice 為主，並不是完整 3D volume compression
- 本 repo 的 WPSNR 實作在專案內部是一致的，但不保證和論文數值完全同口徑
- SVD-based ROI segmentation 仍然是推論速度的主要瓶頸

## Citation

如果你使用這個專案，請優先引用原論文：

```bibtex
@article{li2025sdwtcnn,
  title={Towards scalable medical image compression using hybrid model analysis},
  author={Li, et al.},
  journal={Journal of Big Data},
  year={2025}
}
```

## Acknowledgments

- 原 SDWTCNN 論文作者
- BraTS 資料集維護者與貢獻者
- Hugging Face 上提供可重現下載路徑的資料鏡像
