# -*- coding: utf-8 -*-
"""
VGG16 Wrapper usando pesos pré-treinados do ImageNet.
Adaptado para ser 100% compatível com o pipeline de 32x32 do extract_features_corrigido.py
"""
import os
import numpy as np
import tensorflow as tf

# IMPORTANTE: Usamos 'as KerasVGG16' para evitar colisão com o nome da nossa classe local
from tensorflow.keras.applications import VGG16 as KerasVGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

class VGG16:
    def __init__(self, epochs=10, batch_size=128, load_weights=True, num_classes=10, transfer_learning=False):
        self.name = 'vgg16'
        self.model_filename = 'FeatureExtractor/networks/pretrained_weights/vgg16_imagenet.h5'
        self.num_classes = num_classes
        self.input_shape = (32, 32, 3) # Mantém compatibilidade com o seu conversor de arquivos
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = 0.0001
        self.log_filepath = r'FeatureExtractor/networks/pretrained_weights/vgg16/'
        self.transfer_learning = transfer_learning

        os.makedirs('FeatureExtractor/networks/pretrained_weights', exist_ok=True)
        os.makedirs(self.log_filepath, exist_ok=True)

        # 1. Entrada de 32x32 (padrão do seu conversor de arquivos)
        img_input = tf.keras.layers.Input(shape=self.input_shape)
        
        # 2. O script principal divide os pixels por 255.0. 
        # Revertimos isso (multiplicando por 255.0) e aplicamos o preprocess_input 
        # do VGG16 (que espera valores em [0, 255] e converte para BGR subtraindo a média do ImageNet)
        x = tf.keras.layers.Lambda(lambda tensor: preprocess_input(tensor * 255.0))(img_input)
        
        # 3. Redimensiona internamente para 224x224 (exigido pela arquitetura VGG16 original)
        x = tf.keras.layers.Resizing(224, 224, interpolation="bilinear")(x)
        
        # 4. Carrega a VGG16 pré-treinada no ImageNet (sem o topo original)
        # Agora usa o alias KerasVGG16, evitando o erro de TypeError
        base_model = KerasVGG16(
            weights='imagenet',
            include_top=False,
            input_tensor=x 
        )
        
        # 5. Adiciona camadas finais para manter a compatibilidade com o script principal
        # O script extrai características de `self.model._model.layers[-2].output`
        x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
        x = tf.keras.layers.Dense(512, activation='relu', name='custom_dense_512', 
                                  kernel_regularizer=tf.keras.regularizers.l2(self.weight_decay))(x)
        predictions = tf.keras.layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)
        
        self._model = tf.keras.Model(inputs=img_input, outputs=predictions)
        
        if transfer_learning:
            # Congela todas as camadas da base VGG16, treinando apenas as camadas customizadas finais
            base_model.trainable = False
            print("✅ Camadas base da VGG16 (ImageNet) congeladas para transfer learning.")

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
        # Não é necessário treinar do zero, pois já usamos pesos do ImageNet.
        print("⏭️ Treinamento do zero ignorado: usando pesos pré-treinados do ImageNet.")
        pass
