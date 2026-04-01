# Upload Checklist

This checklist is for pushing this repository to GitHub safely and cleanly.

## Recommended Repository Name

- `sdwtcnn-medical-image-compression-reproduction`

## Safe To Upload

These files are usually safe and useful to keep in the repository:

- `sdwtcnn_repro.py`
- `requirements.txt`
- `README.md`
- `README.zh-TW.md`
- `.gitignore`
- `UPLOAD_CHECKLIST.md`

You may also upload:

- Small helper scripts you wrote yourself
- Light configuration files
- Your own notes or experiment summaries

## Recommended Not To Upload

These should normally stay out of GitHub:

- `data/`
  - BraTS `.nii` / `.nii.gz`
  - BraTS segmentation masks
  - Any downloaded medical dataset
- `outputs/`
  - Generated figures
  - CSV logs
  - Large experiment results
- Any model weight files
  - `*.pt`
  - `*.pth`
  - `*.ckpt`
- Cache and temporary files
  - `__pycache__/`
  - `.ipynb_checkpoints/`
  - virtual environments

## Be Careful Before Uploading

These items may be okay, but should be checked first:

- `s40537-025-01073-1.pdf`
  - This is a downloaded paper PDF.
  - Do not upload it unless you are sure redistribution is allowed.
- Example output images
  - Safe only if they do not come from restricted dataset content, or if sharing is allowed.
- Result CSV files
  - Usually better not to commit unless they are very small and intentionally part of the repo.

## Practical Recommendation

For a clean public repository, keep only:

- source code
- dependency file
- README files
- `.gitignore`
- this checklist

That means your public repo will mainly contain:

```text
.
|-- .gitignore
|-- README.md
|-- README.zh-TW.md
|-- UPLOAD_CHECKLIST.md
|-- requirements.txt
`-- sdwtcnn_repro.py
```

## Before Pushing

Run these checks locally:

```bash
git status
git add .
git status
```

Make sure `data/` and `outputs/` do not appear in the staged file list.

## If You Want a Lightweight Demo Repo

Good approach:

- Keep the code public
- Do not upload datasets
- Do not upload full experiment outputs
- Add dataset download instructions in `README.md`
- Add one or two small preview images only if you are sure sharing them is acceptable

