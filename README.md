# CG-IceNet
Deliang Wang, Pengliu, Yongchuan Cui, Xiaoping Du and Yubao Qiu

Code for **"Physical Prior-Guided Low-Rank Adaptation with Frozen Vision Transformer for Multi-Source Sea Ice Segmentation and a Benchmark Dataset"**

### Model Structure

![image](https://github.com/wondelyan/CG-IceNet/blob/main/image/CG-IceNet.jpg)


### Requirements
- PyTorch 2.1.0
- CUDA 12.1
- python 3.9
- GDAL 3.10.2
  
### Installation
Create conda environment:
```bash
    $ conda create -n sea_ice python=3.9 anaconda
    $ conda activate sea_ice
    $ conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 -c pytorch
    $ pip install -r requirements.txt
```
Download repository:
```bash
    $ git clone https://github.com/wondelyan/CG-IceNet.git
```
Download weights:

CG-IceNet model [Baidu Netdisk]( https://pan.baidu.com/s/15v2bSrcYnFmNwbBLtjjtEg?pwd=gmft)

### Datasets
The datasets are available in [Baidu Netdisk](https://pan.baidu.com/s/1R5qRfX_v4CUMITsN1O6fJQ?pwd=jt3h)

### Evaluation
For evaluation, please download the datasets and models first.

```
python test.py
--gpu=0 \
--checkpoint=./checkpoints/best.pth \
--num_workers 4 \
--batch_size 4 \

```
### Train
For training, please download the ViT-Base pretrained weights (click to download: [MAE-ViT-Base](https://pan.baidu.com/s/1SMy93gx1xGPmhNjFNlaYBg?pwd=ysc5)) and put the weights in "./pretrained" folder. 

```
python train.py \
--num_workers 4 \
--batch-size=4 \
--gpus=0
```
