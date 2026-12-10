<p align="center">
  <img src="https://raw.githubusercontent.com/rafsunsheikh/ptmodels/master/image_sources/logo_hi.png" alt="ptmodels logo" width="200">
</p>

<h1 align="center">ptmodels</h1>

<p align="center">
Train many pre-trained image models on your pictures, then read one table that ranks them.
</p>

Project page: https://rafsunsheikh.github.io/ptmodels/

ptmodels is a small Python package built on Keras. You give it your images as
arrays. It loads up to 23 image models from Keras Applications with their
ImageNet weights, puts a new classification head on each one, trains that
head on your images and returns a pandas table with accuracy, precision,
recall and F1 for every model, on the training set and the test set. The
same table is saved as `Predictions.csv`.

It answers one question before you spend time on a project: which
pre-trained model is a good starting point for this dataset?

![The ptmodels results table in a 2022 Google Colab notebook](https://raw.githubusercontent.com/rafsunsheikh/ptmodels/master/image_sources/evaluation_01.png)

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [A small real run](#a-small-real-run)
- [The 2022 Colab run](#the-2022-colab-run)
- [The class and its methods](#the-class-and-its-methods)
- [Available models](#available-models)
- [Limits](#limits)
- [Tests](#tests)
- [Credits](#credits)
- [Licence](#licence)

## Install

You need Python 3.9 or newer. Make a virtual environment and install from
GitHub:

```bash
python -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/rafsunsheikh/ptmodels
```

Or from a local copy of this repository:

```bash
pip install .
```

A note on PyPI: the latest release there, 0.1.3, lists the old `sklearn`
package as a dependency. pip now refuses that package name, so
`pip install ptmodels` fails today with "The 'sklearn' PyPI package is
deprecated, use 'scikit-learn'". This repository uses `scikit-learn` and
is version 0.1.4. Until 0.1.4 is on PyPI, install from GitHub as shown
above.

The models are large. A GPU (for example on Google Colab or Kaggle) makes
training much faster, but small runs work on a laptop CPU.

## Quick start

```python
from tensorflow.keras.datasets import cifar10
from ptmodels.Classifier import PreTrainedModels

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

model = PreTrainedModels(NUM_CLASSES=10, BATCH_SIZE=32, EPOCHS=1, LEARNING_RATE=1e-3)
model.load_models(x_train, model_names=["ResNet50", "DenseNet121"])
df = model.fit(x_train, y_train, x_test, y_test)
print(df)
```

Leave out `model_names` to load all 23 models. That downloads several
gigabytes of weights the first time.

## A small real run

[`examples/small_cifar10_run.py`](examples/small_cifar10_run.py) is a run
that fits on a laptop. It takes a balanced slice of CIFAR-10 (2,000
training and 500 test images, 200 and 50 per class, fixed seed), loads four
of the smaller models and trains each head for two epochs.

```bash
python examples/small_cifar10_run.py
```

Run on 10 December 2026 on an Apple M1 Max CPU (64 GB, no GPU) with
TensorFlow 2.22 and Keras 3.16. The whole script took 184 seconds,
including the first download of CIFAR-10 (about 170 MB) and the four sets
of weights. This is the table `fit()` returned:

| Model | Accuracy train | Accuracy test |
| --- | --- | --- |
| EfficientNetV2B1 | 0.595 | 0.482 |
| ResNet50 | 0.714 | 0.468 |
| DenseNet121 | 0.550 | 0.398 |
| MobileNetV2 | 0.208 | 0.180 |

The full output is in [`docs/run/small_cifar10_run.log`](docs/run/small_cifar10_run.log)
and [`docs/run/Predictions.csv`](docs/run/Predictions.csv). Precision,
recall and F1 are computed with micro averaging, so for single-label
classes they are the same as accuracy. With so few images and two epochs
these numbers are rough. Run it again and they will move a little.

## The 2022 Colab run

These are the results from the original README, made in 2022 with version
0.0.9 on Google Colab with a GPU. All 23 models, the full CIFAR-10 set
(50,000 training and 10,000 test images), one epoch each. The notebook
shows the cell ran for 54 minutes. They were not rerun for this release.

| Model | Accuracy train | Accuracy test |
| --- | --- | --- |
| VGG16 | 0.621 | 0.595 |
| VGG19 | 0.602 | 0.585 |
| ResNet50 | 0.622 | 0.594 |
| ResNet50V2 | 0.412 | 0.397 |
| ResNet101 | 0.614 | 0.578 |
| ResNet101V2 | 0.386 | 0.382 |
| ResNet152 | 0.622 | 0.590 |
| ResNet152V2 | 0.379 | 0.367 |
| MobileNet | 0.205 | 0.201 |
| MobileNetV2 | 0.234 | 0.230 |
| DenseNet121 | 0.578 | 0.553 |
| DenseNet169 | 0.557 | 0.539 |
| EfficientNetV2B1 | 0.652 | 0.631 |
| EfficientNetV2B2 | 0.641 | 0.630 |
| EfficientNetV2B3 | 0.593 | 0.583 |
| EfficientNetV2S | 0.610 | 0.601 |
| EfficientNetV2M | 0.384 | 0.381 |
| EfficientNetV2L | 0.561 | 0.547 |
| ConvNeXtTiny | 0.776 | 0.740 |
| ConvNeXtSmall | 0.786 | 0.759 |
| ConvNeXtBase | 0.815 | 0.785 |
| ConvNeXtLarge | 0.855 | 0.829 |
| ConvNeXtXLarge | 0.863 | 0.831 |

You can also open the original
[Google Colab notebook](https://colab.research.google.com/drive/19BJ0LAQrqTEZiMqRAXZDZH5dhgwQeRI_?usp=sharing).

![Training log from the 2022 Colab run](https://raw.githubusercontent.com/rafsunsheikh/ptmodels/master/image_sources/evaluation_02.png)

## The class and its methods

Everything lives in one class:

```python
from ptmodels.Classifier import PreTrainedModels
```

### PreTrainedModels(NUM_CLASSES=2, BATCH_SIZE=32, EPOCHS=1, LEARNING_RATE=1e-4, MOMENTUM=0.9)

- `NUM_CLASSES`: how many classes your labels have.
- `BATCH_SIZE`: images per training step.
- `EPOCHS`: how many passes over the training images for each model.
- `LEARNING_RATE`: learning rate for the Adam optimiser.
- `MOMENTUM`: kept for compatibility. It is not used, because the optimiser is Adam.

### load_models(x_train, model_names=None)

Builds the base models with ImageNet weights and without their top layer,
sized to the width, height and channels of `x_train`. Pass a list of names
in `model_names` to load only those models; leave it out to load all 23.
An unknown name raises `ValueError` with the list of valid names.

### models_name()

Returns the list of loaded model names.

### fit(x_train, y_train, x_test, y_test)

For each loaded model: freezes the base, adds global average pooling,
batch normalisation, two dense layers of 256 units, dropout and a softmax
layer, trains it, then scores it on the training and test images. Labels
are integer class numbers (0 to `NUM_CLASSES - 1`). Returns a pandas
DataFrame with one row per model and writes it to `Predictions.csv`.

### train_specific_model(x_train, y_train, x_test, y_test, model_name, num_classes=10, batch_size=32, epochs=20, learning_rate=1e-4, momentum=0.9, SAVE_MODEL=False)

Trains one loaded model for longer and returns a one-row DataFrame with the
same columns. With `SAVE_MODEL=True` it saves the model to `model.json`
and its weights to `model.weights.h5` in the current folder. A name that
was not loaded raises `ValueError`.

```python
df_resnet = model.train_specific_model(x_train, y_train, x_test, y_test,
                                       model_name="ResNet50", num_classes=10,
                                       epochs=20, SAVE_MODEL=True)
```

### evaluate_saved_model(x_test, y_test)

Loads `model.json` and `model.weights.h5`, prints the test accuracy (for
example `accuracy: 53.04%`) and returns it.

### predict_image_saved_model(image_path, image_width=32, image_height=32)

Loads the saved model, resizes one image file to the size the model was
trained on and returns the class scores. Use `argmax()` on the result to
get the predicted class.

```python
scores = model.predict_image_saved_model("maple.jpg", 32, 32)
print(scores.argmax())
```

## Available models

`load_models()` can load these 23 models from
[Keras Applications](https://keras.io/api/applications/):

VGG16, VGG19, ResNet50, ResNet50V2, ResNet101, ResNet101V2, ResNet152,
ResNet152V2, MobileNet, MobileNetV2, DenseNet121, DenseNet169,
EfficientNetV2B1, EfficientNetV2B2, EfficientNetV2B3, EfficientNetV2S,
EfficientNetV2M, EfficientNetV2L, ConvNeXtTiny, ConvNeXtSmall,
ConvNeXtBase, ConvNeXtLarge, ConvNeXtXLarge.

Their size, ImageNet accuracy and speed are listed in the
[Keras Applications table](https://keras.io/api/applications/#available-models).

## Limits

- Only the new head is trained. The base model stays frozen, so this is a
  quick comparison, not fine-tuning.
- Images are not passed through each model's own `preprocess_input`.
  Models that expect a particular input scale (MobileNet and MobileNetV2
  in particular) score lower than they could.
- Small images such as CIFAR-10's 32 by 32 pixels are far from the 224
  by 224 the weights were trained on. Rankings on your real image size may
  differ.
- Short runs on few images give rough numbers. Treat close scores as a tie.
- `fit()` writes checkpoint files and `Predictions.csv` into the current
  folder.
- Calling `fit()` twice on the same object adds the second run's rows to
  the first.
- All 23 models on the full CIFAR-10 set take close to an hour on a GPU
  and much longer on a CPU.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests use tiny MobileNetV2 models without weights, so they download
nothing. They check model selection, the shape of the results table,
the save, load and predict round trip, and that wrong model names are
refused with a clear message.

## Credits

- Pre-trained models and weights: [Keras Applications](https://keras.io/api/applications/)
  (Apache License 2.0). The ImageNet weights come with their own terms from
  each model's authors.
- Example data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html),
  from Alex Krizhevsky, "Learning Multiple Layers of Features from Tiny
  Images", 2009.
- Built with [TensorFlow](https://tensorflow.org/), [Keras](https://keras.io/),
  [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/),
  [pandas](https://pandas.pydata.org/) and [Pillow](https://python-pillow.org/).
- Related: [LazyPredict](https://github.com/shankarpandala/lazypredict) does
  the same kind of comparison for classic machine learning models.

## Licence

MIT. See [LICENSE.txt](LICENSE.txt).

---

Made by MD Rafsun Sheikh.
[rafsunsheikh.github.io](https://rafsunsheikh.github.io) ·
GitHub [@rafsunsheikh](https://github.com/rafsunsheikh) ·
LinkedIn [md-rafsun-sheikh](https://www.linkedin.com/in/md-rafsun-sheikh-b3898882/)

If this package helps you, you can [buy me a coffee](https://www.buymeacoffee.com/rafsunSheikh).
