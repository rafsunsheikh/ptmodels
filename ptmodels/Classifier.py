import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import models, layers
from tensorflow.keras.models import Sequential, model_from_json
from sklearn.metrics import precision_score, accuracy_score, recall_score, f1_score, confusion_matrix

from keras import callbacks
from keras import optimizers
from keras.datasets import cifar10
from keras import layers
from keras.layers import Dropout, Flatten, Dense, GlobalAveragePooling2D,BatchNormalization
from keras import Model
from keras.preprocessing import image
import gc



class PreTrainedModels:

    def __init__(self, 
                 NUM_CLASSES=2,
                 BATCH_SIZE = 32, 
                 EPOCHS = 1, 
                 LEARNING_RATE=1e-4, 
                 MOMENTUM=0.9):
        self.NUM_CLASSES = NUM_CLASSES
        self.BATCH_SIZE = BATCH_SIZE
        self.EPOCHS = EPOCHS
        self.LEARNING_RATE = LEARNING_RATE
        self.MOMENTUM = MOMENTUM
        self.histories = []
        # Evaluation Matrices for Training Dataset
        self.accuracies_train = []
        self.precisions_train = []
        self.recalls_train = []
        self.f1_scores_train = []
        # Evaluation Matrices for Testing Dataset
        self.accuracies_test = []
        self.precisions_test = []
        self.recalls_test = []
        self.f1_scores_test = []
        self.base_models = []
        
        self.base_models_name = [
                                'VGG16', 
                                'VGG19', 
                                "ResNet50", 
                                "ResNet50V2", 
                                "ResNet101", 
                                "ResNet101V2", 
                                "ResNet152", 
                                "ResNet152V2",
                                "MobileNet", 
                                "MobileNetV2", 
                                "DenseNet121", 
                                "DenseNet169", 
                                "EfficientNetV2B1", 
                                "EfficientNetV2B2", 
                                "EfficientNetV2B3", 
                                "EfficientNetV2S", 
                                "EfficientNetV2M", 
                                "EfficientNetV2L", 
                                "ConvNeXtTiny", 
                                "ConvNeXtSmall", 
                                "ConvNeXtBase", 
                                "ConvNeXtLarge", 
                                "ConvNeXtXLarge"
                                ]
   
   
    def load_models(self, x_train, model_names=None):
        """Load the pre-trained base models with ImageNet weights.

        x_train gives the image height, width and channels.
        model_names is an optional list of names from models_name(). When it
        is left out, every model in the list is loaded, as before. Passing a
        short list (for example ['MobileNetV2']) saves a lot of download time
        and memory.
        """
        height = x_train.shape[1]
        width = x_train.shape[2]
        channel = x_train.shape[3]

        if model_names is None:
            model_names = list(self.base_models_name)
        unknown = [name for name in model_names if name not in self.base_models_name]
        if unknown:
            raise ValueError("Unknown model name(s): %s. Choose from: %s"
                             % (", ".join(unknown), ", ".join(self.base_models_name)))

        # Xception, InceptionV3 and InceptionResNetV2 need images of at least
        # 71x71 or 75x75 pixels, so they are not in the list.
        # Only the models in the list are built. Earlier versions also built
        # ten more models (DenseNet201, NASNet, EfficientNetB0 to B7 and
        # EfficientNetV2B0) and then threw them away, which downloaded several
        # extra gigabytes of weights for nothing.
        self.base_models = []
        for name in model_names:
            constructor = getattr(tf.keras.applications, name)
            base_model = constructor(weights='imagenet', include_top=False,
                                     input_shape=(height, width, channel))
            self.base_models.append(base_model)
            gc.collect()

        # Keep the names in step with the loaded models, so fit() labels
        # each row of its results with the right model.
        self.base_models_name = list(model_names)

        print("Models loaded successfully!")


    def fit(self, x_train, y_train, x_test, y_test):
        
        y_train = tf.keras.utils.to_categorical(y_train, self.NUM_CLASSES)
        y_test = tf.keras.utils.to_categorical(y_test, self.NUM_CLASSES)

        # Make the already trained layers untrainable
        for base_model in self.base_models:
            for layer in base_model.layers:
                layer.trainable = False

        count = 0
        for base_model in self.base_models:
            print("Starting Training:", self.base_models_name[count])
            count += 1

            last = base_model.output
            x = GlobalAveragePooling2D()(last)
            x = BatchNormalization()(x)
            x = Dense(256, activation='relu')(x)
            x = Dense(256, activation='relu')(x)
            x = Dropout(0.6)(x)
            predictions = Dense(self.NUM_CLASSES, activation='softmax')(x)

            
            model = Model(base_model.input, predictions)
            model.compile(loss='categorical_crossentropy', optimizer=optimizers.Adam(learning_rate=self.LEARNING_RATE), metrics=['accuracy'])

            callbacks = [
                keras.callbacks.ModelCheckpoint("save_at_{epoch}.keras")
            ]
            
            history = model.fit(x_train, y_train, epochs = self.EPOCHS, callbacks = callbacks, batch_size=self.BATCH_SIZE)
            gc.collect()
            self.histories.append(history)

                
            # Model Performance for train Dataset
            y_pred = model.predict(x_train)
            y_pred = np.argmax(y_pred, axis=1)
            y_train_original = np.argmax(y_train, axis=1)

            acc_train=format(accuracy_score(y_pred, y_train_original),'.3f')
            precision_train=format(precision_score(y_train_original, y_pred, average='micro'),'.3f')
            recall_train=format(recall_score(y_train_original, y_pred, average='micro'),'.3f')
            f1_train=format(f1_score(y_train_original, y_pred, average='micro'),'.3f')
            
            #Append the training evaluation values in to lists
            self.accuracies_train.append(acc_train)
            self.precisions_train.append(precision_train)
            self.recalls_train.append(recall_train)
            self.f1_scores_train.append(f1_train)

            gc.collect()
            
            # Model Performance for test Dataset
            y_test_pred = model.predict(x_test)
            y_test_pred = np.argmax(y_test_pred, axis=1)
            y_test_original = np.argmax(y_test, axis=1)

            acc_test=format(accuracy_score(y_test_pred, y_test_original),'.3f')
            precision_test=format(precision_score(y_test_original, y_test_pred, average='micro'),'.3f')
            recall_test=format(recall_score(y_test_original, y_test_pred, average='micro'),'.3f')
            f1_test=format(f1_score(y_test_original, y_test_pred, average='micro'),'.3f')
            
            #Append the testing evaluation values in to lists
            self.accuracies_test.append(acc_test)
            self.precisions_test.append(precision_test)
            self.recalls_test.append(recall_test)
            self.f1_scores_test.append(f1_test)
            gc.collect()

            print("appended successfully")
            print("")
            gc.collect()

        
        df = pd.DataFrame(list(zip(self.base_models_name, self.accuracies_train, self.precisions_train, self.recalls_train, self.f1_scores_train, self.accuracies_test, self.precisions_test, self.recalls_test, self.f1_scores_test)),
               columns =["Models","Accuracy train", "Precision train", "Recall train", "f1_score train", "Accuracy test", "Precision test", "Recall test", "f1_score test"])
        
        df.to_csv("Predictions.csv")
        return df

    def models_name(self):
        models = []
        models = self.base_models_name
        return models

    def train_specific_model(self, 
                 x_train, y_train,
                 x_test, y_test, 
                 model_name,
                 num_classes=10,
                 batch_size=32, 
                 epochs=20, 
                 learning_rate=1e-4, 
                 momentum=0.9, SAVE_MODEL = False):
        if model_name not in self.base_models_name:
            raise ValueError("Unknown or not loaded model name: %s. Loaded models: %s"
                             % (model_name, ", ".join(self.base_models_name)))
        index = self.base_models_name.index(model_name)

        y_train = tf.keras.utils.to_categorical(y_train, num_classes)
        y_test = tf.keras.utils.to_categorical(y_test, num_classes)

        base_model = self.base_models[index]

        for layer in base_model.layers:
                layer.trainable = False

        last = base_model.output
        x = GlobalAveragePooling2D()(last)
        x = BatchNormalization()(x)
        x = Dense(256, activation='relu')(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.6)(x)
        predictions = Dense(num_classes, activation='softmax')(x)

        
        model = Model(base_model.input, predictions)
        model.compile(loss='categorical_crossentropy', optimizer=optimizers.Adam(learning_rate=learning_rate), metrics=['accuracy'])

        callbacks = [
            keras.callbacks.ModelCheckpoint("save_at_{epoch}.keras")
        ]
        
        history = model.fit(x_train, y_train, epochs = epochs, callbacks = callbacks, batch_size=batch_size)
        gc.collect()

        if SAVE_MODEL:
            # serialize model to JSON
            model_json = model.to_json()
            with open("model.json", "w") as json_file:
                json_file.write(model_json)
            # serialize weights to HDF5
            model.save_weights("model.weights.h5")
            print("Saved model to disk")

        # Model Performance for train Dataset
        y_pred = model.predict(x_train)
        y_pred = np.argmax(y_pred, axis=1)
        y_train_original = np.argmax(y_train, axis=1)

        acc_train=format(accuracy_score(y_pred, y_train_original),'.3f')
        precision_train=format(precision_score(y_train_original, y_pred, average='micro'),'.3f')
        recall_train=format(recall_score(y_train_original, y_pred, average='micro'),'.3f')
        f1_train=format(f1_score(y_train_original, y_pred, average='micro'),'.3f')
            
        gc.collect()
            
        # Model Performance for test Dataset
        y_test_pred = model.predict(x_test)
        y_test_pred = np.argmax(y_test_pred, axis=1)
        y_test_original = np.argmax(y_test, axis=1)

        acc_test=format(accuracy_score(y_test_pred, y_test_original),'.3f')
        precision_test=format(precision_score(y_test_original, y_test_pred, average='micro'),'.3f')
        recall_test=format(recall_score(y_test_original, y_test_pred, average='micro'),'.3f')
        f1_test=format(f1_score(y_test_original, y_test_pred, average='micro'),'.3f')
            
        gc.collect()

        
        # One row for the one model. (zip() over plain strings used to split
        # the model name and the scores into single characters.)
        df = pd.DataFrame([[model_name, acc_train, precision_train, recall_train, f1_train, acc_test, precision_test, recall_test, f1_test]],
               columns =["Model","Accuracy train", "Precision train", "Recall train", "f1_score train", "Accuracy test", "Precision test", "Recall test", "f1_score test"])
        
        df.to_csv("Prediction_specific.csv")
        return df
        
    def evaluate_saved_model(self, x_test, y_test):

        # load json and create model
        json_file = open('model.json', 'r')
        loaded_model_json = json_file.read()
        json_file.close()
        loaded_model = model_from_json(loaded_model_json)
        # load weights into new model
        loaded_model.load_weights("model.weights.h5")
        print("Loaded model from disk")
        
        # evaluate loaded model on test data
        y_test = tf.keras.utils.to_categorical(y_test, loaded_model.output_shape[-1])
        loaded_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        score = loaded_model.evaluate(x_test, y_test, verbose=0, return_dict=True)
        print("accuracy: %.2f%%" % (score['accuracy'] * 100))
        return score['accuracy']

    def predict_image_saved_model(self, image_path, image_width=32, image_height=32):
        img = tf.keras.utils.load_img(image_path, target_size = (image_width, image_height))
        img = tf.keras.utils.img_to_array(img)
        img = np.expand_dims(img, axis = 0)

        # load json and create model
        json_file = open('model.json', 'r')
        loaded_model_json = json_file.read()
        json_file.close()
        loaded_model = model_from_json(loaded_model_json)
        # load weights into new model
        loaded_model.load_weights("model.weights.h5")
        print("Loaded model from disk")

        prediction = loaded_model.predict(img)
        return prediction
