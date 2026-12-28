## LOW-COSDD reproducibility: PPN2V with discretised noise models
PPN2V (Parametric Probabilistic Noise2Void) was published by Prakash, Mangal, et al. "Fully unsupervised probabilistic noise2void." 2020 IEEE 17th International Symposium on Biomedical Imaging (ISBI). IEEE, 2020.

PPN2V uses a mixture of Gaussians to model noise.
In (isbi paper), experiments replaced the Gaussians with discrete distributions.
This repository contains code to reproduce those experiments.

### Running the experiments
#### 1. Prepare environment
Install [uv](https://docs.astral.sh/uv/). Run\
`uv sync`

#### 2. Train N2V to denoise images 
Assumes data is stored one level up and has been downloaded and processed using the scripts in (cosdd experiments commit url).

Run \
`bash experiments/n2v.sh <dataset>` \
where `<dataset>` is either `dendrite`, `soma` or `mouse-nuclei-f<Q>`.

#### 3. Use N2V to bootstrap a noise model and train PPN2V
Run \
`bash experiments/train.sh <dataset> <mode>`,\
Modes are:
| |Continuous | Dequantised | Discretised |
|-|:-----------:|:-------------:|:-------------:|
|**Gaussian**| `cg` | `dqg` | `dg` |
|**Logistic**| `cl` | `dql` | `dl` |

#### 4. Predict and evaluate
Run \
`bash experiments/predict-evaluate.sh <dataset> <mode>` \
PSNRs are stored as csv files in `results/<dataset>/<mode>/denoised/`.
