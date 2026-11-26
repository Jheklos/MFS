# -- coding: utf-8 --
"""
RegNetY Wrapper treinado do zero no CIFAR-10.
Implementação manual da arquitetura RegNetY (sem depender de tensorflow.keras.applications.regnet).

Baseado em: "Designing Network Design Spaces" (Radosavovic et al., CVPR 2020)
A variante "Y" inclui blocos Squeeze-and-Excitation (SE).
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import (
    BatchNormalization, Conv2D, Dense, Input, Activation,
    GlobalAveragePooling2D, Multiply, Add, Reshape
)
from tensorflow.keras.callbacks import LearningRateScheduler, TensorBoard, ModelCheckpoint
from tensorflow.keras.models import Model
from tensorflow.keras import optimizers, regularizers
import os
from networks.train_plot import PlotLearning


class RegNetY:
    def __init__(self, epochs=200, batch_size=128, load_weights=True,
                 num_classes=10, transfer_learning=False):
        self.name = 'regnety'
        self.model_filename = 'FeatureExtractor/networks/pretrained_weights/regnety.h5'

        self.num_classes = num_classes
        self.img_rows, self.img_cols = 32, 32
        self.img_channels = 3
        self.batch_size = batch_size
        self.epochs = epochs
        self.iterations = 50000 // self.batch_size
        self.weight_decay = 0.0001
        self.log_filepath = r'FeatureExtractor/networks/pretrained_weights/regnety/'
        self.transfer_learning = transfer_learning

        # Hiperparâmetros da RegNetY (versão pequena adaptada para CIFAR-10)
        self.depths   = [1, 2, 4, 2]
        self.widths   = [32, 64, 128, 256]
        self.group_w  = 16
        self.se_ratio = 0.25

        # Cria diretórios se não existirem
        os.makedirs('FeatureExtractor/networks/pretrained_weights', exist_ok=True)
        os.makedirs(self.log_filepath, exist_ok=True)

        # Inicializa o modelo
        img_input = Input(shape=(self.img_rows, self.img_cols, self.img_channels))
        output = self.regnety_network(img_input, self.num_classes)
        self._model = Model(img_input, output)

        if load_weights:
            try:
                self._model.load_weights(self.model_filename)
                print('Successfully loaded weights for', self.name)
                if transfer_learning:
                    # Congela todas as camadas exceto a última
                    for layer in self._model.layers[:-1]:
                        layer.trainable = False
                    print('Camadas congeladas para transfer learning')
                    sgd = optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
                    self._model.compile(loss='categorical_crossentropy',
                                        optimizer=sgd, metrics=['accuracy'])
            except (ImportError, ValueError, OSError):
                print('Failed to load weights for', self.name)
                print('Training new model...')
                self.train()

    # --------------------------------------------------------------
    # Bloco Squeeze-and-Excitation (SE)
    # --------------------------------------------------------------
    def _se_block(self, x, out_channels, se_ratio=0.25):
        """Squeeze-and-Excitation block da RegNetY."""
        se_channels = max(1, int(out_channels * se_ratio))
        # Squeeze
        s = GlobalAveragePooling2D()(x)
        s = Reshape((1, 1, out_channels))(s)
        # Excitation
        s = Conv2D(se_channels, kernel_size=(1, 1), strides=(1, 1),
                   activation='relu', padding='same',
                   kernel_initializer="he_normal")(s)
        s = Conv2D(out_channels, kernel_size=(1, 1), strides=(1, 1),
                   activation='sigmoid', padding='same',
                   kernel_initializer="he_normal")(s)
        # Scale
        return Multiply()([x, s])

    # --------------------------------------------------------------
    # Bloco bottleneck da RegNetY (com SE)
    # --------------------------------------------------------------
    def _bottleneck_block(self, x, out_channels, stride, group_w,
                          use_se=True, use_projection=False):
        """Bottleneck block da RegNetY: 1x1 -> 3x3 (grouped) -> 1x1 (+ SE)."""
        w = out_channels

        shortcut = x
        in_channels = x.shape[-1]

        # Projection shortcut se houver mudança de dimensão espacial ou de canais
        if use_projection or stride != 1 or in_channels != out_channels:
            shortcut = Conv2D(out_channels, kernel_size=(1, 1),
                              strides=(stride, stride), padding='same',
                              use_bias=False,
                              kernel_initializer="he_normal",
                              kernel_regularizer=regularizers.l2(self.weight_decay))(x)
            shortcut = BatchNormalization()(shortcut)

        # 1x1 conv
        x = Conv2D(w, kernel_size=(1, 1), strides=(1, 1), padding='same',
                   use_bias=False,
                   kernel_initializer="he_normal",
                   kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # 3x3 grouped conv
        x = Conv2D(w, kernel_size=(3, 3), strides=(stride, stride), padding='same',
                   groups=group_w, use_bias=False,
                   kernel_initializer="he_normal",
                   kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # 1x1 conv (expand)
        x = Conv2D(out_channels, kernel_size=(1, 1), strides=(1, 1), padding='same',
                   use_bias=False,
                   kernel_initializer="he_normal",
                   kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        x = BatchNormalization()(x)

        # Squeeze-and-Excitation (característica distintiva da variante "Y")
        if use_se:
            x = self._se_block(x, out_channels, self.se_ratio)

        x = Activation('relu')(x)
        return Add()([x, shortcut])

    # --------------------------------------------------------------
    # Monta a rede RegNetY completa
    # --------------------------------------------------------------
    def regnety_network(self, img_input, classes_num=10):
        # Stem: conv 3x3 sem downsampling (CIFAR-10 usa 32x32)
        x = Conv2D(self.widths[0], kernel_size=(3, 3), strides=(1, 1),
                   padding='same', use_bias=False,
                   kernel_initializer="he_normal",
                   kernel_regularizer=regularizers.l2(self.weight_decay))(img_input)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)

        # Body: 4 estágios
        for stage_idx, (depth, width) in enumerate(zip(self.depths, self.widths)):
            for block_idx in range(depth):
                stride = 2 if (block_idx == 0 and stage_idx != 0) else 1
                use_projection = (block_idx == 0)
                x = self._bottleneck_block(
                    x, width, stride=stride, group_w=self.group_w,
                    use_se=True, use_projection=use_projection
                )

        # Head
        x = GlobalAveragePooling2D()(x)
        x = Dense(classes_num, activation='softmax',
                  kernel_initializer="he_normal",
                  kernel_regularizer=regularizers.l2(self.weight_decay))(x)
        return x

    # --------------------------------------------------------------
    # Pré-processamento
    # --------------------------------------------------------------
    def color_preprocessing(self, x_train, x_test):
        x_train = x_train.astype('float32')
        x_test = x_test.astype('float32')
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        return x_train, x_test

    def scheduler(self, epoch):
        if epoch < 80:
            return 0.1
        if epoch < 150:
            return 0.01
        return 0.001

    # --------------------------------------------------------------
    # Treinamento no CIFAR-10
    # --------------------------------------------------------------
    def train(self, x_train=None, y_train=None, x_test=None, y_test=None):
        if x_train is None or y_train is None:
            (x_train, y_train), (x_test, y_test) = cifar10.load_data()
            y_train = keras.utils.to_categorical(y_train, self.num_classes)
            y_test = keras.utils.to_categorical(y_test, self.num_classes)
        else:
            y_train = keras.utils.to_categorical(y_train, self.num_classes)
            y_test = keras.utils.to_categorical(y_test, self.num_classes)

        x_train, x_test = self.color_preprocessing(x_train, x_test)

        img_input = Input(shape=(self.img_rows, self.img_cols, self.img_channels))
        output = self.regnety_network(img_input, self.num_classes)
        model = Model(img_input, output)
        model.summary()

        sgd = optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True)
        model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])

        tb_cb = TensorBoard(log_dir=self.log_filepath, histogram_freq=0)
        change_lr = LearningRateScheduler(self.scheduler)
        checkpoint = ModelCheckpoint(self.model_filename,
                                     monitor='val_loss', verbose=0,
                                     save_best_only=True, mode='auto')
        plot_callback = PlotLearning()
        cbks = [change_lr, tb_cb, checkpoint, plot_callback]

        print('Using real-time data augmentation.')
        datagen = ImageDataGenerator(
            horizontal_flip=True,
            width_shift_range=0.125,
            height_shift_range=0.125,
            fill_mode='constant',
            cval=0.
        )
        datagen.fit(x_train)

        model.fit(
            datagen.flow(x_train, y_train, batch_size=self.batch_size),
            steps_per_epoch=self.iterations,
            epochs=self.epochs,
            callbacks=cbks,
            validation_data=(x_test, y_test)
        )

        model.save(self.model_filename)
        self._model = model
        self.param_count = self._model.count_params()

    # --------------------------------------------------------------
    # Predição
    # --------------------------------------------------------------
    def color_process(self, imgs):
        if imgs.ndim < 4:
            imgs = np.array([imgs])
        imgs = imgs.astype('float32')
        imgs = imgs / 255.0
        return imgs

    def predict(self, img):
        processed = self.color_process(img)
        return self._model.predict(processed, batch_size=self.batch_size)

    def predict_one(self, img):
        return self.predict(img)[0]

    def count_params(self):
        return self._model.count_params()

    def accuracy(self):
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        y_train = keras.utils.to_categorical(y_train, self.num_classes)
        y_test = keras.utils.to_categorical(y_test, self.num_classes)
        x_train, x_test = self.color_preprocessing(x_train, x_test)
        return self._model.evaluate(x_test, y_test, verbose=0)[1]
