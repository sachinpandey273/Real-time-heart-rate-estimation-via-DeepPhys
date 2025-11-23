DeepPhys – Remote Heart Rate Estimation

This project implements DeepPhys, a convolutional attention network for non-contact heart-rate estimation from facial video frames.
It includes the DeepPhys model architecture, preprocessing utilities, a Streamlit real-time demo, evaluation scripts, and a clean directory layout for future fine-tuning.

1. Project Overview

DeepPhys is a video-based physiological measurement model that estimates photoplethysmography (rPPG) signals from facial motion.
This repository provides:

A full PyTorch implementation of DeepPhys

A Streamlit-based real-time HR demo (webcam/video input)

Pretrained DeepPhys checkpoint for inference

Structured folders for training, datasets, and evaluation

Sample data + results for demonstration

How the Model Works

DeepPhys processes two branches:

Motion Branch
Difference frames encode subtle color/intensity changes.

Appearance Branch
Raw frames provide spatial structure.

Convolutional attention masks combine both to estimate an rPPG signal.

The streamlit app:

Extracts face ROI

Computes motion input

Predicts rPPG value (frame-by-frame)

Bandpass filters + peak detection

Converts intervals → Heart Rate (BPM)