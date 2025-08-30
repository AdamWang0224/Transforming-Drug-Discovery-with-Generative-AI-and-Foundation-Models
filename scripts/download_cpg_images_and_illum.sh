#!/bin/bash

# Base S3 paths
S3_IMAGES_BASE="s3://cellpainting-gallery/cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/images"
S3_ILLUM_BASE="s3://cellpainting-gallery/cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/illum"
DEST_BASE="./cpg0000-jump-pilot_source4"

# Plate names and corresponding timestamped names
# Format: image_plate::illum_plate
PLATE_PAIRS=(
  "BR00116991__2020-11-05T19_51_35-Measurement1::BR00116991"
  "BR00116992__2020-11-05T21_31_31-Measurement1::BR00116992"
  "BR00116993__2020-11-05T23_11_39-Measurement1::BR00116993"
  "BR00116994__2020-11-06T00_59_44-Measurement1::BR00116994"
  "BR00116995__2020-11-06T02_41_05-Measurement1::BR00116995"
  "BR00117024__2020-11-06T04_20_37-Measurement1::BR00117024"
  "BR00117025__2020-11-06T06_00_19-Measurement1::BR00117025"
  "BR00117026__2020-11-06T07_39_45-Measurement1::BR00117026"
  "BR00118041__2020-11-05T03_24_00-Measurement1::BR00118041"
  "BR00118045__2020-11-03T05_49_34-Measurement1::BR00118045"
)

# Loop and download both image and illum folders
for PAIR in "${PLATE_PAIRS[@]}"; do
  IMAGE_PLATE="${PAIR%%::*}"
  ILLUM_PLATE="${PAIR##*::}"

  echo "===> Downloading IMAGE plate: $IMAGE_PLATE"
  aws s3 cp --recursive \
    "${S3_IMAGES_BASE}/${IMAGE_PLATE}/" \
    "${DEST_BASE}/images/${IMAGE_PLATE}/" \
    --no-sign-request 

  echo "===> Downloading ILLUM plate: $ILLUM_PLATE"
  aws s3 cp --recursive \
    "${S3_ILLUM_BASE}/${ILLUM_PLATE}/" \
    "${DEST_BASE}/illum/${ILLUM_PLATE}/" \
    --no-sign-request 
done
