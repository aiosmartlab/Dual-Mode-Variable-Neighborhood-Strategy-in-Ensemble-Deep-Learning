"""
Segmentation model builders: U-Net, Mask R-CNN (simplified), DeepLabV3+.
All models accept (H, W, 3) input and produce (H, W, 1) binary mask output.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50, MobileNetV2

from utils import config


# ============================================================
# U-Net
# ============================================================

def _conv_block(x, filters, kernel_size=3):
    x = layers.Conv2D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build_unet(input_shape=None, num_classes=1):
    """Standard U-Net with encoder-decoder + skip connections."""
    if input_shape is None:
        input_shape = (*config.SEG_IMG_SIZE, 3)

    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = _conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)

    c2 = _conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)

    c3 = _conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)

    c4 = _conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)

    # Bottleneck
    c5 = _conv_block(p4, 1024)

    # Decoder
    u6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    u6 = layers.Concatenate()([u6, c4])
    c6 = _conv_block(u6, 512)

    u7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6)
    u7 = layers.Concatenate()([u7, c3])
    c7 = _conv_block(u7, 256)

    u8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7)
    u8 = layers.Concatenate()([u8, c2])
    c8 = _conv_block(u8, 128)

    u9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8)
    u9 = layers.Concatenate()([u9, c1])
    c9 = _conv_block(u9, 64)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(c9)

    return Model(inputs, outputs, name="UNet")


# ============================================================
# Mask R-CNN (simplified semantic segmentation variant)
# Uses ResNet50 backbone with FPN-style decoder for pixel-wise masks.
# ============================================================

def build_mask_rcnn(input_shape=None, num_classes=1):
    """Simplified Mask R-CNN-style segmentation using ResNet50 backbone + FPN decoder."""
    if input_shape is None:
        input_shape = (*config.SEG_IMG_SIZE, 3)

    base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    for layer in base.layers:
        layer.trainable = False

    # Extract multi-scale features
    c2 = base.get_layer("conv2_block3_out").output   # stride 4
    c3 = base.get_layer("conv3_block4_out").output   # stride 8
    c4 = base.get_layer("conv4_block6_out").output   # stride 16
    c5 = base.get_layer("conv5_block3_out").output   # stride 32

    # FPN top-down pathway
    p5 = layers.Conv2D(256, 1, padding="same")(c5)
    p4 = layers.Add()([
        layers.UpSampling2D(2)(p5),
        layers.Conv2D(256, 1, padding="same")(c4),
    ])
    p3 = layers.Add()([
        layers.UpSampling2D(2)(p4),
        layers.Conv2D(256, 1, padding="same")(c3),
    ])
    p2 = layers.Add()([
        layers.UpSampling2D(2)(p3),
        layers.Conv2D(256, 1, padding="same")(c2),
    ])

    # Mask head
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(p2)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)

    # Upsample to original resolution (p2 is stride 4)
    x = layers.Conv2DTranspose(128, 2, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(64, 2, strides=2, padding="same", activation="relu")(x)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(x)

    return Model(inputs=base.input, outputs=outputs, name="MaskRCNN")


# ============================================================
# DeepLabV3+
# Uses MobileNetV2 backbone with ASPP + decoder.
# ============================================================

def _aspp_block(x, filters=256):
    """Atrous Spatial Pyramid Pooling."""
    # 1×1 convolution
    b0 = layers.Conv2D(filters, 1, padding="same", use_bias=False)(x)
    b0 = layers.BatchNormalization()(b0)
    b0 = layers.ReLU()(b0)

    # 3×3 convolution, rate=6
    b1 = layers.Conv2D(filters, 3, padding="same", dilation_rate=6, use_bias=False)(x)
    b1 = layers.BatchNormalization()(b1)
    b1 = layers.ReLU()(b1)

    # 3×3 convolution, rate=12
    b2 = layers.Conv2D(filters, 3, padding="same", dilation_rate=12, use_bias=False)(x)
    b2 = layers.BatchNormalization()(b2)
    b2 = layers.ReLU()(b2)

    # 3×3 convolution, rate=18
    b3 = layers.Conv2D(filters, 3, padding="same", dilation_rate=18, use_bias=False)(x)
    b3 = layers.BatchNormalization()(b3)
    b3 = layers.ReLU()(b3)

    # Global average pooling branch
    b4 = layers.GlobalAveragePooling2D()(x)
    b4 = layers.Reshape((1, 1, x.shape[-1]))(b4)
    b4 = layers.Conv2D(filters, 1, padding="same", use_bias=False)(b4)
    b4 = layers.BatchNormalization()(b4)
    b4 = layers.ReLU()(b4)
    target_size = tf.shape(x)[1:3]
    b4 = layers.Lambda(lambda z: tf.image.resize(z, target_size))(b4)

    # Concatenate
    x = layers.Concatenate()([b0, b1, b2, b3, b4])
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build_deeplabv3plus(input_shape=None, num_classes=1):
    """DeepLabV3+ with MobileNetV2 backbone."""
    if input_shape is None:
        input_shape = (*config.SEG_IMG_SIZE, 3)

    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    for layer in base.layers:
        layer.trainable = False

    # Low-level features (stride 4)
    low_level = base.get_layer("block_3_expand_relu").output  # (H/4, W/4)

    # High-level features (stride 16)
    high_level = base.get_layer("block_13_expand_relu").output  # (H/16, W/16)

    # ASPP on high-level features
    x = _aspp_block(high_level, 256)

    # Upsample to low-level feature size
    x = layers.UpSampling2D(size=4, interpolation="bilinear")(x)

    # Process low-level features
    low = layers.Conv2D(48, 1, padding="same", use_bias=False)(low_level)
    low = layers.BatchNormalization()(low)
    low = layers.ReLU()(low)

    # Concatenate
    x = layers.Concatenate()([x, low])
    x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Upsample to original resolution
    x = layers.UpSampling2D(size=4, interpolation="bilinear")(x)

    outputs = layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(x)

    return Model(inputs=base.input, outputs=outputs, name="DeepLabV3Plus")


# ============================================================
# Registry
# ============================================================

SEG_MODEL_BUILDERS = {
    "UNet": build_unet,
    "MaskRCNN": build_mask_rcnn,
    "DeepLabV3Plus": build_deeplabv3plus,
}


def build_segmentation_model(model_name, input_shape=None, num_classes=1):
    """Build a segmentation model by name."""
    if model_name not in SEG_MODEL_BUILDERS:
        raise ValueError(
            f"Unknown seg model: {model_name}. "
            f"Choose from {list(SEG_MODEL_BUILDERS.keys())}"
        )
    return SEG_MODEL_BUILDERS[model_name](input_shape, num_classes)
