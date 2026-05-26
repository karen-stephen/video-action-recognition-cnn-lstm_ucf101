# Video Action Recognition using CNN + LSTM

End-to-end video action recognition pipeline implemented using PyTorch on a subset of the UCF101 dataset.

## Architecture

Video → Frame Sampling → ResNet18 Feature Extraction → LSTM Temporal Modeling → Classification

## Pipeline

- Implemented custom `VideoDataset` using OpenCV and PyTorch
- Sampled video frames uniformly and converted them to tensors
- Used pretrained ResNet18 for spatial feature extraction
- Used LSTM for temporal sequence modeling
- Built custom `VideoModel` using `nn.Module`
- Implemented GPU training and evaluation pipeline
- Evaluated model on unseen test videos

## Result

- Test Accuracy: **81.25%**
- Dataset: UCF101 subset (5 action classes)

## Tech Stack

- Python
- PyTorch
- torchvision
- OpenCV
- NumPy
- Pandas