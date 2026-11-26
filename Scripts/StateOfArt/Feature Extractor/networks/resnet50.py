# -*- coding: utf-8 -*-
"""
ResNet50 Wrapper usando pesos pré-treinados do ImageNet.
Adaptado para ser 100% compatível com o pipeline de 32x32 do extract_features_corrigido.py
"""
import os
import numpy as np
import tensorflow as tf

# IMPORTANTE: Usamos 'as KerasResNet50' para evitar colisão com o nome da nossa classe local
from tensorflow.keras.applications import ResNet50 as KerasResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

class ResNet50:
    def __init__(self, epochs=10, batch_size=128, load_weights=True, num_classes=10, transfer_learning=False):
        self.name = 'resnet50'
        self.model_filename = 'FeatureExtractor/networks/pretrained_weights/resnet50_imagenet.h5'
        self.num_classes = num_classes
        self.input_shape = (32, 32, 3)  # Compatibilidade com seu conversor de arquivos
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = 0.0001
        self.log_filepath = r'FeatureExtractor/networks/pretrained_weights/resnet50/'
        self.transfer_learning = transfer_learning

        os.makedirs('FeatureExtractor/networks/pretrained_weights', exist_ok=True)
        os.makedirs(self.log_filepath, exist_ok=True)

        # 1. Entrada de 32x32
        img_input = tf.keras.layers.Input(shape=self.input_shape)
        
        # 2. Reverte a normalização do script principal (/255.0) e aplica o preprocess_input da ResNet50
        x = tf.keras.layers.Lambda(lambda tensor: preprocess_input(tensor * 255.0))(img_input)
        
        # 3. Redimensiona internamente para 224x224 (exigido pela ResNet50 original)
        x = tf.keras.layers.Resizing(224, 224, interpolation="bilinear")(x)
        
        # 4. Carrega a ResNet50 pré-treinada no ImageNet (sem o topo original)
        base_model = KerasResNet50(
            weights='imagenet',
            include_top=False,
            input_tensor=x
        )
        
        # 5. Adiciona camadas finais para extração de características
        x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
        x = tf.keras.layers.Dense(512, activation='relu', name='custom_dense_512',
                                  kernel_regularizer=tf.keras.regularizers.l2(self.weight_decay))(x)
        predictions = tf.keras.layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        self._model = tf.keras.Model(inputs=img_input, outputs=predictions)
        
        if transfer_learning:
            base_model.trainable = False
            print("✅ Camadas base da ResNet50 (ImageNet) congeladas para transfer learning.")

        print(f"✅ Modelo {self.name} inicializado com pesos do ImageNet.")
        print(f"   Shape de entrada do pipeline: {self.input_shape} (redimensionado internamente para 224x224)")

    def count_params(self):
        return self._model.count_params()

    def predict(self, img):
        if img.ndim < 4:
            img = np.array([img])
        return self._model.predict(img.astype(np.float32), batch_size=self.batch_size, verbose=0)

    def predict_one(self, img):
        return self.predict(img)[0]
        
    def train(self):
        print("⏭️ Treinamento do zero ignorado: usando pesos pré-treinados do ImageNet.")
        pass
