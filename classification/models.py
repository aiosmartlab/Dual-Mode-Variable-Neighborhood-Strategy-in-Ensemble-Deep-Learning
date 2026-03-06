"""
CNN model builders for the 6 ensemble architectures.
All use ImageNet pretrained weights with a custom classification head.
"""

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    ResNet50,
    InceptionV3,
    DenseNet121,
    EfficientNetB0,
    VGG16,
    MobileNetV2,
)

from utils import config


def _build_model(base_model, input_shape, num_classes, freeze_base=True):
    """Attach a classification head to a pretrained base model."""
    if freeze_base:
        for layer in base_model.layers:
            layer.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model


def build_resnet50(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


def build_inceptionv3(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_INCEPTION, 3)
    base = InceptionV3(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


def build_densenet121(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = DenseNet121(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


def build_efficientnetb0(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


def build_vgg16(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


def build_mobilenetv2(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_model(base, input_shape, num_classes, freeze_base)


# Registry: maps model name -> builder function
MODEL_BUILDERS = {
    "ResNet50": build_resnet50,
    "InceptionV3": build_inceptionv3,
    "DenseNet121": build_densenet121,
    "EfficientNetB0": build_efficientnetb0,
    "VGG16": build_vgg16,
    "MobileNetV2": build_mobilenetv2,
}


def build_model(model_name: str, num_classes=None, freeze_base=True):
    """Build a model by name."""
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_BUILDERS.keys())}")
    return MODEL_BUILDERS[model_name](num_classes, freeze_base)
