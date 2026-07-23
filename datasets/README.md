# Included UCI-HAR files

This directory contains the raw inertial-signal subset required by the HAR
training scripts:

- `body_acc_{x,y,z}`
- `body_gyro_{x,y,z}`
- `total_acc_{x,y,z}`
- activity labels and subject identifiers

The large hand-crafted feature matrices (`X_train.txt` and `X_test.txt`) are
not included because none of the current raw-signal models use them.

Dataset source: UCI Machine Learning Repository, *Human Activity Recognition
Using Smartphones*.
