# Process Waymo Open Dataset

## Introduction

This small project provides a useful script to extract images and semantic segmentation mask from waymo open dataset .parquet file

## Installation

```
conda create --name waymo python=3.9
conda activate waymo
pip install gcsfs waymo-open-dataset-tf-2-12-0==1.6.7 opencv-python
```

## Download split from Waymo

```
bash download_split.bash
```

## Run

The extracted images and semseg masks will be saved to the output. The downloaded \*.parquet will be deleted after the extraction.

```
python process_image_seg.py --mode training --output_dir ./waymo/
```
