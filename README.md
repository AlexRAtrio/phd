# PhD: regularization techniques for low-resource machine translation

Code, configurations and LaTeX sources for my PhD thesis at EPFL and HEIG-VD (2019-2023), supervised by Andrei Popescu-Belis.

**Thesis:** [Regularization Techniques for Low-Resource Machine Translation](https://infoscience.epfl.ch/record/305932) (EPFL Infoscience).

All experiments use [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py) with SentencePiece. Model checkpoints, predictions and training data are not included: they are large, and most corpora have their own licences.

## Contents

| Folder | What it holds | Thesis chapter |
|---|---|---|
| [`batch-size/`](batch-size) | Small batch sizes for low-resource NMT: analysis notebooks and figures | 1.1 |
| [`low-resource-mt/`](low-resource-mt) | The training pipeline (SentencePiece, OpenNMT-py training, checkpoint evaluation) and configs for the regularization and Czech-German experiments | 1.1, 2.1 |
| [`loss-landscape/`](loss-landscape) | Weight interpolation between checkpoints, loss-landscape plots, and a minimal PyTorch Transformer | 1.2 |
| [`reg-factors/`](reg-factors) | Configs for every model in the EAMT 2022 paper on regularization factors (batch size, learning rate, dropout, gradient clipping) | 1.1 |
| [`simplified-pipeline/`](simplified-pipeline) | Configs for the LoResMT 2023 paper on a simplified training pipeline for low-resource and unsupervised MT | 2.1 |
| [`wmt21/`](wmt21) | Configs for the WMT21 low-resource and unsupervised shared task systems (German, Upper Sorbian, Czech) | 2.1 |
| [`multilingual-scheduling/`](multilingual-scheduling) | Fixed and self-paced language scheduling for many-to-one multilingual NMT: configs, weight-variation measurement, analysis, and the paper source | 2.2, 2.3 |
| [`many-to-many/`](many-to-many) | Configs for the many-to-many multilingual experiments | 2.4 |
| [`poetry-lms/`](poetry-lms) | Poetry generation with GPT-2: fine-tuning, rhyme tests, perplexity, LaTeCH 2023 analysis (runs with heig-iict-ida/crpo) | 3.1, 3.2 |
| [`thesis/`](thesis) | LaTeX source of the thesis (EPFL template) | all |
| [`common/`](common) | Shared helpers: tokenization, running commands, plotting | |

## Usage

Each experiment folder follows the same steps:

1. `spm.py` trains the SentencePiece model.
2. Copy a YAML file from `configs/` and set its paths. Paths are written as `$WORKSPACE/...`; replace them with your own data folder.
3. `python train.py -m <config name> -p <port>` builds the vocabulary and calls `onmt_train`.
4. `eval.py` translates the dev and test sets with every checkpoint and scores them with BLEU (sacrebleu) and COMET.

The scripts import `common/utils.py` as `utils.utils`; run them from inside their folder with the repository root on `PYTHONPATH`.

## Self-paced scheduling

The self-paced algorithm (switching the minibatch language when the smoothed KL divergence of the weights stops changing) was implemented by Alexis Allemann in his OpenNMT-py fork, which is no longer online. This repository holds my part: the experimental design, the configs, the code that logs L2, cosine and KL variation of every layer during training (`multilingual-scheduling/weight-variation/`), and the analysis.

## Licence

MIT, see [LICENSE](LICENSE). `multilingual-scheduling/weight-variation/onmt_trainer_weight_logging.py` is a modified copy of OpenNMT-py's `onmt/trainer.py` (MIT, Copyright (c) 2017-Present OpenNMT). The thesis text and figures are © Àlex R. Atrio.
