"""A small, real ptmodels run that fits on a laptop CPU.

It takes 2,000 training images and 500 test images from CIFAR-10, loads
four of the smaller pre-trained models, trains a new head on each for two
epochs and prints the comparison table that fit() returns.

Run:  python examples/small_cifar10_run.py
The first run downloads CIFAR-10 (about 170 MB) and the four sets of
ImageNet weights (about 250 MB) into ~/.keras.
"""
import time

import numpy as np
from tensorflow.keras.datasets import cifar10

from ptmodels.Classifier import PreTrainedModels

MODELS = ["MobileNetV2", "DenseNet121", "ResNet50", "EfficientNetV2B1"]
N_TRAIN, N_TEST = 2000, 500

start = time.time()
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Take the same balanced slice every time: 200 train and 50 test images
# per class.
rng = np.random.default_rng(42)
def balanced(y, per_class):
    idx = np.concatenate([rng.choice(np.where(y.ravel() == c)[0], per_class, replace=False)
                          for c in range(10)])
    return rng.permutation(idx)
tr, te = balanced(y_train, N_TRAIN // 10), balanced(y_test, N_TEST // 10)
x_train, y_train, x_test, y_test = x_train[tr], y_train[tr], x_test[te], y_test[te]
print("Data:", x_train.shape, x_test.shape)

model = PreTrainedModels(NUM_CLASSES=10, BATCH_SIZE=32, EPOCHS=2, LEARNING_RATE=1e-3)
model.load_models(x_train, model_names=MODELS)
print(model.models_name())

df = model.fit(x_train, y_train, x_test, y_test)
print(df.to_string())
print("Total time: %.0f s" % (time.time() - start))
