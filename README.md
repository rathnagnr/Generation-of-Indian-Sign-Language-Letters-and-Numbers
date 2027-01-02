# Generation of Indian Sign Language Letters, Numbers, and Words

### Official implementation for the paper [Generation of Indian Sign Language Letters, Numbers, and Words](http://arxiv.org/abs/2508.09522)

**1. Description:**

Sign language generation and recognition are essential tasks for establishing effective two-way communication between individuals with hard-of-hearing and the general population. While significant advancements have been made in the recognition of sign languages from various countries, Indian Sign Language generation remains underexplored, particularly using Generative AI technologies.
Our objective is to develop a generative model capable of producing high-quality images of Indian Sign Language letters, numbers, and some popular words. The Progressive Growing of Generative Adversarial Networks (ProGAN) is known for generating high-resolution images, whereas the Self-Attention Generative Adversarial Network (SAGAN) excels at creating feature-rich images at medium resolutions. Balancing image resolution and detail is important for generating sign language images.
To address this, we designed a modified Attention-based Generative Adversarial Network (GAN) that combines the strengths of both models to produce feature-rich, high-resolution, and class-conditional Indian Sign Language images. Additionally, we are publishing a large dataset incorporating high-quality images of Indian Sign Language alphabets, numbers, and few words.

<p align="center">
  <img width="1080" height="450" src="https://github.com/Ajeet-kumar1/Generation-of-Indian-Sign-Language-Letters-and-Numbers/blob/main/samples/dataset_samp.png?raw=true">
</p>
<p align="center">
Figure 1: Some samples of our dataset
</p>

**2. Methodology:**

Our proposed architecture consists of two main components: a generator and a discriminator network, as illustrated in below Figure 2.
The generator takes two inputs in the first stage: a Gaussian latent noise and a class label. A self-attention layer is added between the two convolution layers at the 64x64 resolution stage, and another at the 128x128 stage. The critic network, whose structure is almost a mirror image of the generator network, receives the generator's output and the class label while training, and applies self-attention at the same two resolutions. The attention keys and values are max-pooled to 32x32 to save GPU memory. Training uses the WGAN-GP loss.
<p align="center">
  <img width="900" height="800" src="https://github.com/Ajeet-kumar1/Generation-of-Indian-Sign-Language-Letters-and-Numbers/blob/main/samples/architect.png?raw=true">
</p>
<p align="center">
Figure 2: Our proposed architecture.
</p>

**3. Examples:**

Here in this figure sign language output corresponding to sentence "Welcome to the class where you serve." is given.

<p align="center">
  <img width="1280" height="250" src="https://github.com/Ajeet-kumar1/Generation-of-Indian-Sign-Language-Letters-and-Numbers/blob/main/samples/string9-1.png">
</p>
<p align="center">
Figure 3: Output of Sign language corresponding to "Welcome to class where you serve" with our model.
</p>

## Setup

An NVIDIA GPU is required (developed on an RTX A6000, 48 GB).

```bash
git clone https://github.com/Ajeet-kumar1/Generation-of-Indian-Sign-Language-Letters-and-Numbers.git
cd Generation-of-Indian-Sign-Language-Letters-and-Numbers
conda create -n ISLGen python=3.10
conda activate ISLGen
pip install -r requirements.txt
```

## Data

Our dataset is on [Hugging Face](https://huggingface.co/datasets/aidataset1016/Indian-Sign-Language-High-Quality-Data).

One folder per class. The folder name is the class name, so a folder called `welcome` gives that word its own sign.

```
data/
  0/  1/ ...  A/  B/ ...  welcome/  you/
```

To extract frames from a class video: `python extract_frames.py video.mp4 data/A`

## Train

```bash
python train.py --data data --out runs/default
```

- Resolutions grow 8 → 16 → 32 → 64 → 128 → 256 → 512. `--max-size` stops earlier, and `--max-size 1024` adds a 1024×1024 stage, also when resuming from a 512 run.
- `--epochs` and `--batch-sizes` take one value per resolution, starting at 8×8.
- Each start first resizes the dataset into RAM (about 33 GB at 512×512 for 42,081 images).
- Running the same command again resumes. The three newest checkpoints and the last one of every resolution are kept.
- `runs/default/samples/` gets one image per class after every epoch, and `runs/default/log.csv` the losses. `real_minus_fake` should stay positive.

Measured on an RTX A6000 with 42,081 images and the default batch sizes:

| Resolution | Batch | GPU memory | Minutes per epoch |
|---|---|---|---|
| 8 | 32 | 2 GB | 1 |
| 16 | 32 | 3 GB | 2 |
| 32 | 32 | 5 GB | 5 |
| 64 | 32 | 15 GB | 16 |
| 128 | 16 | 23 GB | 47 |
| 256 | 16 | 31 GB | 68 |
| 512 | 8 | 26 GB | 117 |

The times come from a few training steps at each size. The default is 2 epochs per resolution, about 9 hours up to 512×512. The 1024 stage (batch 4, 132 GB of RAM for the images) has not been timed or memory-tested on the GPU.

## Inference

Load a trained checkpoint and turn text into sign images. No dataset is needed, and if you want to use our trained model then [click here](https://drive.google.com/file/d/1IHfyL4oLNgch0wIW5Sxh8cj_nvYVgnVb/view?usp=drive_link)

```bash
python inference.py                                   # newest checkpoint in runs/default, asks for text
python inference.py "Welcome to class where you serve"
python inference.py --checkpoint isl_weights.pt       # a particular file
```

The result is saved to `signs.png` (`--output` changes it). A word with its own class gives one sign, other words are spelled out, and each space or punctuation mark is a black tile.

| Option | Meaning |
|---|---|
| `--checkpoint FILE` | load this file |
| `--run DIR` | training folder to take the newest checkpoint from (default `runs/default`) |
| `--size 128` | use the last checkpoint of this resolution in `--run` |
| `--seed 0` | same images every time |
| `--per-row 8` | signs per row |

To share a model, save only its inference weights, which is a much smaller file than a training checkpoint:

```bash
python inference.py --export isl_weights.pt
```

## Evaluate

```bash
python evaluate.py --run runs/default
```

Reports FID and Inception Score with torchvision's ImageNet InceptionV3. The paper does not give its exact protocol, so compare these numbers between your own runs, not with the paper's tables. The BLEU evaluation is not included (it needs a separately trained sign classifier).

## Where this follows the paper, and where it does not

Followed: 8×8 first stage, weight-standardised convolutions, pixel normalisation, attention at 64×64 and 128×128 in both networks, a label map from a linear layer to 512×512, minibatch standard deviation, WGAN-GP with λ = 10, Adam (1e-3, 0.0, 0.99), latent size 512, the batch sizes.

Choices made here:

- Standardised weights are rescaled by a fixed gain; without it activations grow with layer width.
- Attention keys and values are max-pooled to 32×32. Full attention at 128×128 does not fit in GPU memory.
- The fade-in factor α rises on a fixed schedule over the first half of each stage.
- A small drift penalty on critic scores and an averaged copy of the generator (both from ProGAN) are added.
- Epochs per stage are not given in the paper.

## Citation

Please cite us if using code/paper/dataset

```
@inproceedings{yadav2024generation,
  title={Generation of Indian Sign Language Letters, Numbers, and Words},
  author={Yadav, Ajeet Kumar and Kumar, Nishant and others},
  booktitle={2024 International Conference on Intelligent Algorithms for Computational Intelligence Systems (IACIS)},
  pages={1--6},
  year={2024},
  organization={IEEE}
}
```
