"""
UTriGate-Net: Uncertainty-Aware Brain Tumor Segmentation via Triaxial Context
Encoding and Gated Modality Fusion (TensorFlow 2.x / Keras 3 Implementation)

Reference Paper:
    Tongxue Zhou, Su Ruan, Yanda Meng, Jinming Duan, Haigen Hu, Bingbing Jiang,
    Zhiwei Ji, Bangli Liu, Tingjin Luo, Baiying Lei.
    "UTriGate-Net: Uncertainty-aware brain tumor segmentation via triaxial
    context encoding and gated modality fusion",
    Expert Systems With Applications, Vol. 321, 132258, 2026.
    DOI: 10.1016/j.eswa.2026.132258

This module implements:
    1. InstanceNormalization3D & Basic 3D Convolutional Building Blocks B(.)
    2. Triaxial Context Encoding (TCE) Block with Asymmetric Depthwise Separable
       Dilated Convolutions and Dynamic Weighted Fusion (DyFusion) (Section 3.3)
    3. Gated Modality Fusion (GMF) Module with Shared Modality Gating and
       Multi-Scale Dilated Refinement (Section 3.4)
    4. Full UTriGate-Net Multi-Encoder / Deep-Supervision Decoder Architecture
       (Section 3.2, Algorithm 1, Fig. 2)
    5. Uncertainty-Regularized Weighted Loss (URWL) with Dynamic Batch-Wise
       Inverse-Frequency Class Weighting and Entropy Regularization (Section 3.5)
    6. BraTS Evaluation Metrics: Dice Similarity Coefficient (DSC) and
       Hausdorff Distance (HD) for WT, TC, and ET subregions (Section 4.2)
"""

from __future__ import annotations
import inspect
from typing import List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

# This implementation needs Keras 3 (`keras.ops`), i.e. TensorFlow >= 2.16.
# (The earlier "Keras 2 fallback" could never work: `tensorflow.keras.ops`
#  does not exist in Keras 2, so we raise a clear error instead.)
try:
    import keras
    from keras import ops
except ImportError as _err:  # pragma: no cover
    raise ImportError(
        "utrigate_net.py requires Keras 3 (TensorFlow >= 2.16). "
        "Install with: pip install 'tensorflow[and-cuda]>=2.16'"
    ) from _err


def _register_serializable(cls):
    """Registers custom Keras classes across Keras 2 and Keras 3."""
    if hasattr(keras, "saving") and hasattr(keras.saving, "register_keras_serializable"):
        return keras.saving.register_keras_serializable(package="UTriGateNet")(cls)
    return tf.keras.utils.register_keras_serializable(package="UTriGateNet")(cls)


def _make_leaky_relu(negative_slope: float = 0.01) -> layers.LeakyReLU:
    """Creates a LeakyReLU layer compatible with both Keras 2 and Keras 3."""
    sig = inspect.signature(layers.LeakyReLU.__init__)
    if "negative_slope" in sig.parameters:
        return layers.LeakyReLU(negative_slope=negative_slope)
    return layers.LeakyReLU(alpha=negative_slope)


# ==============================================================================
# 1. Normalization & Fundamental 3D Building Blocks
# ==============================================================================

@_register_serializable
class InstanceNormalization3D(layers.Layer):
    """3D Instance Normalization layer (InN in paper Figures 2, 3, and 4).

    Normalizes each channel across spatial dimensions (D, H, W) independently
    for every sample in the mini-batch.
    """

    def __init__(self, epsilon: float = 1e-5, center: bool = True, scale: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.center = center
        self.scale = scale

    def build(self, input_shape):
        channels = int(input_shape[-1])
        if self.scale:
            self.gamma = self.add_weight(
                name="gamma",
                shape=(1, 1, 1, 1, channels),
                initializer="ones",
                trainable=True,
            )
        else:
            self.gamma = None

        if self.center:
            self.beta = self.add_weight(
                name="beta",
                shape=(1, 1, 1, 1, channels),
                initializer="zeros",
                trainable=True,
            )
        else:
            self.beta = None
        super().build(input_shape)

    def call(self, inputs):
        # Statistics are always computed in float32: float16 variance over
        # ~10^5 voxels overflows/underflows easily under mixed precision.
        out_dtype = inputs.dtype
        x = ops.cast(inputs, "float32")
        mean = ops.mean(x, axis=(1, 2, 3), keepdims=True)
        variance = ops.var(x, axis=(1, 2, 3), keepdims=True)
        outputs = (x - mean) * ops.rsqrt(variance + self.epsilon)
        if self.scale and self.gamma is not None:
            outputs = outputs * ops.cast(self.gamma, "float32")
        if self.center and self.beta is not None:
            outputs = outputs + ops.cast(self.beta, "float32")
        return ops.cast(outputs, out_dtype)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "epsilon": self.epsilon,
            "center": self.center,
            "scale": self.scale,
        })
        return config


@_register_serializable
class NormActDrop3D(layers.Layer):
    """Operator B(.) = Dp(LReLU(InN(.))) defined in Eq. (2) and Eq. (7)."""

    def __init__(
        self,
        dropout_rate: float = 0.1,
        negative_slope: float = 0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dropout_rate = dropout_rate
        self.negative_slope = negative_slope
        self.inst_norm = InstanceNormalization3D()
        self.lrelu = _make_leaky_relu(negative_slope=negative_slope)
        self.dropout = layers.Dropout(rate=dropout_rate)

    def call(self, inputs, training: Optional[bool] = None):
        x = self.inst_norm(inputs)
        x = self.lrelu(x)
        x = self.dropout(x, training=training)
        return x

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "dropout_rate": self.dropout_rate,
            "negative_slope": self.negative_slope,
        })
        return config


@_register_serializable
class DilatedConvBlock3D(layers.Layer):
    """C_3^r InN LRD block in Fig. 2(e) and D^r(.) in Eq. (11).

    Applies a 3x3x3 3D convolution with dilation rate `r`, followed by
    Instance Normalization, LeakyReLU, and Dropout (rate=0.1).
    """

    def __init__(
        self,
        filters: int,
        dilation_rate: Union[int, Tuple[int, int, int]] = 1,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.dilation_rate = (
            (dilation_rate, dilation_rate, dilation_rate)
            if isinstance(dilation_rate, int)
            else tuple(dilation_rate)
        )
        self.dropout_rate = dropout_rate
        self.conv = layers.Conv3D(
            filters=filters,
            kernel_size=(3, 3, 3),
            padding="same",
            dilation_rate=self.dilation_rate,
            use_bias=False,
            kernel_initializer="he_normal",
        )
        self.block_b = NormActDrop3D(dropout_rate=dropout_rate)

    def call(self, inputs, training: Optional[bool] = None):
        x = self.conv(inputs)
        return self.block_b(x, training=training)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "dilation_rate": self.dilation_rate,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ==============================================================================
# 2. Triaxial Context Encoding (TCE) Block & DyFusion Module (Section 3.3)
# ==============================================================================

@_register_serializable
class AsymmetricDepthwiseSeparableConv3D(layers.Layer):
    """3D Asymmetric Depthwise Separable Dilated Convolution (Section 3.3, Eq. 1).

    Encodes directional dependencies along one of the three principal anatomical planes:
        - Axial branch ('axial'):       kernel (1, 3, 3) with dilation (1, 2, 2)
        - Coronal branch ('coronal'):   kernel (3, 1, 3) with dilation (2, 1, 2)
        - Sagittal branch ('sagittal'): kernel (3, 3, 1) with dilation (2, 2, 1)

    Because each directional kernel has size 1 along the orthogonal axis, the 3D
    depthwise dilated convolution is exact when executed via planar DepthwiseConv2D
    with kernel (3, 3) and dilation (2, 2) across the orthogonal slices, followed
    by a 1x1x1 pointwise Conv3D. Uses `keras.ops` for full Keras 3 compatibility.
    """

    def __init__(
        self,
        filters: int,
        plane: str = "axial",
        use_pre_conv3x3x3: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if plane not in ("axial", "coronal", "sagittal"):
            raise ValueError(f"plane must be 'axial', 'coronal', or 'sagittal', got {plane}")
        self.filters = filters
        self.plane = plane
        self.use_pre_conv3x3x3 = use_pre_conv3x3x3

        if use_pre_conv3x3x3:
            # Initial Conv_3x3x3 shown in Fig. 2(b) before directional dilated conv
            self.pre_conv = layers.Conv3D(
                filters=filters,
                kernel_size=(3, 3, 3),
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
            )
        else:
            self.pre_conv = None

        # Planar depthwise dilated convolution (3x3 kernel, dilation rate 2x2)
        self.depthwise_2d = layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="same",
            dilation_rate=(2, 2),
            use_bias=False,
            depthwise_initializer="he_normal",
        )
        # Pointwise 1x1x1 convolution
        self.pointwise_3d = layers.Conv3D(
            filters=filters,
            kernel_size=(1, 1, 1),
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )

    def call(self, inputs):
        x = self.pre_conv(inputs) if self.pre_conv is not None else inputs

        d = int(x.shape[1])
        h = int(x.shape[2])
        w = int(x.shape[3])
        c = int(x.shape[4])

        if self.plane == "axial":
            # Kernel (1, 3, 3), dilation (1, 2, 2) -> slice along D
            x_2d = ops.reshape(x, (-1, h, w, c))
            y_2d = self.depthwise_2d(x_2d)
            y = ops.reshape(y_2d, (-1, d, h, w, c))
        elif self.plane == "coronal":
            # Kernel (3, 1, 3), dilation (2, 1, 2) -> slice along H
            x_perm = ops.transpose(x, axes=(0, 2, 1, 3, 4))  # (B, H, D, W, C)
            x_2d = ops.reshape(x_perm, (-1, d, w, c))
            y_2d = self.depthwise_2d(x_2d)
            y_perm = ops.reshape(y_2d, (-1, h, d, w, c))
            y = ops.transpose(y_perm, axes=(0, 2, 1, 3, 4))  # (B, D, H, W, C)
        else:
            # Sagittal: Kernel (3, 3, 1), dilation (2, 2, 1) -> slice along W
            x_perm = ops.transpose(x, axes=(0, 3, 1, 2, 4))  # (B, W, D, H, C)
            x_2d = ops.reshape(x_perm, (-1, d, h, c))
            y_2d = self.depthwise_2d(x_2d)
            y_perm = ops.reshape(y_2d, (-1, w, d, h, c))
            y = ops.transpose(y_perm, axes=(0, 2, 3, 1, 4))  # (B, D, H, W, C)

        return self.pointwise_3d(y)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "plane": self.plane,
            "use_pre_conv3x3x3": self.use_pre_conv3x3x3,
        })
        return config


@_register_serializable
class DyFusionModule(layers.Layer):
    """Dynamic Weighted Fusion (DyFusion) module inside TCE (Eqs. 3-6, Fig. 2c/3).

    Computes adaptive attention weights (w_ia, w_ic, w_is) with w_ia + w_ic + w_is = 1
    from globally pooled averaged branch features, then aggregates via 1x1x1 Conv3D.
    """

    def __init__(self, filters: int, reduction_ratio: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.reduction_ratio = reduction_ratio
        hidden_dim = max(filters // reduction_ratio, 4)

        self.gap = layers.GlobalAveragePooling3D()
        # W_1 with ReLU activation gamma(.) in Eq. (5)
        self.fc1 = layers.Dense(hidden_dim, activation="relu", kernel_initializer="he_normal")
        # W_2 producing logits for the 3 anatomical branches {axial, coronal, sagittal}
        self.fc2 = layers.Dense(3 * filters, kernel_initializer="he_normal")
        # Final 1x1x1 convolution in Eq. (6)
        self.conv_out = layers.Conv3D(
            filters=filters,
            kernel_size=(1, 1, 1),
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
        )

    def call(self, branch_features):
        f_ia, f_ic, f_is = branch_features

        # Eq. (4): z_i = GAP((F_ia + F_ic + F_is) / 3.0)
        f_mean = (f_ia + f_ic + f_is) / 3.0
        z_i = self.gap(f_mean)  # Shape: (B, C)

        # Eq. (5): a_i = delta(W_2 * gamma(W_1 * z_i))
        # Reshape to 3D (B, 3, C) before Softmax so oneDNN (which requires rank <= 5) never fails
        logits = self.fc2(self.fc1(z_i))  # Shape: (B, 3 * C)
        logits_3d = ops.reshape(logits, (-1, 3, self.filters))  # Shape: (B, 3, C)
        weights_3d = ops.softmax(logits_3d, axis=1)  # Softmax across the 3 branches

        # Reshape each branch weight to 5D (B, 1, 1, 1, C) for 3D spatial broadcasting
        w_ia = ops.reshape(weights_3d[:, 0, :], (-1, 1, 1, 1, self.filters))
        w_ic = ops.reshape(weights_3d[:, 1, :], (-1, 1, 1, 1, self.filters))
        w_is = ops.reshape(weights_3d[:, 2, :], (-1, 1, 1, 1, self.filters))

        # Eq. (3): F_fused = w_ia * F_ia + w_ic * F_ic + w_is * F_is
        f_fused = w_ia * f_ia + w_ic * f_ic + w_is * f_is

        # Eq. (6): F_out = Conv_1x1x1(F_fused)
        return self.conv_out(f_fused)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "reduction_ratio": self.reduction_ratio,
        })
        return config


@_register_serializable
class TCEBlock(layers.Layer):
    """Triaxial Context Encoding (TCE) Block (Section 3.3, Fig. 2b & Fig. 3).

    Three parallel anatomical branches:
        - Axial branch:    kernel (1, 3, 3), dilation (1, 2, 2)
        - Coronal branch:  kernel (3, 1, 3), dilation (2, 1, 2)
        - Sagittal branch: kernel (3, 3, 1), dilation (2, 2, 1)
    Followed by InstanceNorm + LeakyReLU + Dropout, and fused via DyFusion.
    """

    def __init__(
        self,
        filters: int,
        dropout_rate: float = 0.1,
        use_pre_conv3x3x3: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.dropout_rate = dropout_rate
        self.use_pre_conv3x3x3 = use_pre_conv3x3x3

        # Axial branch: (1 x 3 x 3) kernel with dilation (1, 2, 2)
        self.axial_conv = AsymmetricDepthwiseSeparableConv3D(
            filters=filters,
            plane="axial",
            use_pre_conv3x3x3=use_pre_conv3x3x3,
        )
        self.axial_norm_act = NormActDrop3D(dropout_rate=dropout_rate)

        # Coronal branch: (3 x 1 x 3) kernel with dilation (2, 1, 2)
        self.coronal_conv = AsymmetricDepthwiseSeparableConv3D(
            filters=filters,
            plane="coronal",
            use_pre_conv3x3x3=use_pre_conv3x3x3,
        )
        self.coronal_norm_act = NormActDrop3D(dropout_rate=dropout_rate)

        # Sagittal branch: (3 x 3 x 1) kernel with dilation (2, 2, 1)
        self.sagittal_conv = AsymmetricDepthwiseSeparableConv3D(
            filters=filters,
            plane="sagittal",
            use_pre_conv3x3x3=use_pre_conv3x3x3,
        )
        self.sagittal_norm_act = NormActDrop3D(dropout_rate=dropout_rate)

        # Dynamic Weighted Fusion (DyFusion)
        self.dyfusion = DyFusionModule(filters=filters)

    def call(self, inputs, training: Optional[bool] = None):
        # Eq. (1) & Eq. (2)
        f_ia = self.axial_norm_act(self.axial_conv(inputs), training=training)
        f_ic = self.coronal_norm_act(self.coronal_conv(inputs), training=training)
        f_is = self.sagittal_norm_act(self.sagittal_conv(inputs), training=training)

        # Eqs. (3)-(6)
        return self.dyfusion((f_ia, f_ic, f_is))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "dropout_rate": self.dropout_rate,
            "use_pre_conv3x3x3": self.use_pre_conv3x3x3,
        })
        return config


# ==============================================================================
# 3. Gated Modality Fusion (GMF) Module (Section 3.4)
# ==============================================================================

@_register_serializable
class GMFModule(layers.Layer):
    """Gated Modality Fusion (GMF) Module (Section 3.4, Eqs. 7-11, Fig. 2d & Fig. 4).

    Adaptively gates and integrates features from N=4 MRI modalities using a
    shared 3D convolutional transformation, sigmoid attention gating, residual
    connections, and multi-scale 3D dilated convolutions (rates r=1, 2, 4).
    """

    def __init__(
        self,
        modality_channels: int,
        out_channels: Optional[int] = None,
        num_modalities: int = 4,
        dropout_rate: float = 0.1,
        include_rate1_dilated: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.modality_channels = modality_channels
        self.out_channels = out_channels or modality_channels
        self.num_modalities = num_modalities
        self.dropout_rate = dropout_rate
        self.include_rate1_dilated = include_rate1_dilated

        concat_channels = modality_channels * num_modalities

        # Shared 3x3x3 convolution + B(.) across all N modalities (Eq. 7, Fig. 4)
        self.shared_conv = layers.Conv3D(
            filters=modality_channels,
            kernel_size=(3, 3, 3),
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )
        self.shared_block_b = NormActDrop3D(dropout_rate=dropout_rate)

        # Multi-scale dilated refinement blocks (Fig. 2d, Fig. 4, Eq. 11)
        if include_rate1_dilated:
            self.dilated_r1 = DilatedConvBlock3D(
                filters=concat_channels, dilation_rate=1, dropout_rate=dropout_rate
            )
        else:
            self.dilated_r1 = None

        self.dilated_r2 = DilatedConvBlock3D(
            filters=concat_channels, dilation_rate=2, dropout_rate=dropout_rate
        )
        self.dilated_r4 = DilatedConvBlock3D(
            filters=concat_channels, dilation_rate=4, dropout_rate=dropout_rate
        )

        # Projection to target decoder channel width
        self.out_proj = layers.Conv3D(
            filters=self.out_channels,
            kernel_size=(1, 1, 1),
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
        )

    def call(
        self,
        modality_inputs,
        training: Optional[bool] = None,
    ):
        if isinstance(modality_inputs, (list, tuple)):
            modalities = list(modality_inputs)
        else:
            modalities = ops.split(modality_inputs, self.num_modalities, axis=-1)

        fused_modalities = []
        for m_i in modalities:
            # Eq. (7): F_i = B(Conv_3x3x3(M_i))
            f_i = self.shared_block_b(self.shared_conv(m_i), training=training)
            # Eq. (8): G_i = sigmoid(F_i), F_i^gated = G_i * M_i
            g_i = ops.sigmoid(f_i)
            f_gated = g_i * m_i
            # Eq. (9): F_i^fused = F_i^gated + M_i
            f_fused = f_gated + m_i
            fused_modalities.append(f_fused)

        # Eq. (10): X = Concat(F_1^fused, ..., F_N^fused)
        x = ops.concatenate(fused_modalities, axis=-1)

        # Eq. (11) & Fig. 4: Multi-scale dilated refinement with residual skip
        d_out = self.dilated_r1(x, training=training) if self.dilated_r1 is not None else x
        d_out = self.dilated_r2(d_out, training=training)
        d_out = self.dilated_r4(d_out, training=training)
        f_out = x + d_out

        return self.out_proj(f_out)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "modality_channels": self.modality_channels,
            "out_channels": self.out_channels,
            "num_modalities": self.num_modalities,
            "dropout_rate": self.dropout_rate,
            "include_rate1_dilated": self.include_rate1_dilated,
        })
        return config


# ==============================================================================
# 4. Complete UTriGate-Net Architecture (Section 3.2, Algorithm 1, Fig. 2)
# ==============================================================================

@_register_serializable
class UpSampleConvInNLReLU3D(layers.Layer):
    """Up-sampling, Conv_3x3x3, InN, LReLU block from Fig. 2(e) Legend."""

    def __init__(self, filters: int, negative_slope: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.negative_slope = negative_slope
        self.upsample = layers.UpSampling3D(size=(2, 2, 2))
        self.conv = layers.Conv3D(
            filters=filters,
            kernel_size=(3, 3, 3),
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )
        self.inst_norm = InstanceNormalization3D()
        self.lrelu = _make_leaky_relu(negative_slope=negative_slope)

    def call(self, inputs):
        x = self.upsample(inputs)
        x = self.conv(x)
        x = self.inst_norm(x)
        return self.lrelu(x)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "negative_slope": self.negative_slope,
        })
        return config


@_register_serializable
class ExtractChannel3D(layers.Layer):
    """Extracts a single modality channel `(B, D, H, W, 1)` cleanly in Keras 3."""

    def __init__(self, channel_index: int, **kwargs):
        super().__init__(**kwargs)
        self.channel_index = channel_index

    def call(self, inputs):
        return inputs[..., self.channel_index : self.channel_index + 1]

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"channel_index": self.channel_index})
        return config


def build_utrigate_net(
    input_shape: Tuple[int, int, int, int] = (128, 128, 128, 4),
    num_classes: int = 3,
    encoder_filters: Tuple[int, ...] = (8, 16, 32, 64, 128, 256),
    dropout_rate: float = 0.1,
    separate_modality_inputs: bool = False,
    name: str = "UTriGate_Net",
) -> Model:
    """Builds the complete UTriGate-Net 3D model in TensorFlow / Keras 3."""
    num_levels = len(encoder_filters)
    assert num_levels == 6, "Paper architecture specifies 6 hierarchical levels (128^3 down to 4^3)."

    if separate_modality_inputs:
        spatial_shape = input_shape[:3]
        modality_inputs = [
            layers.Input(shape=(*spatial_shape, 1), name=f"Modality_{m+1}")
            for m in range(4)
        ]
        model_inputs = modality_inputs
    else:
        combined_input = layers.Input(shape=input_shape, name="MultiModal_MRI_Input")
        modality_inputs = [
            ExtractChannel3D(channel_index=m, name=f"Extract_Modality_{m+1}")(combined_input)
            for m in range(4)
        ]
        model_inputs = combined_input

    # --------------------------------------------------------------------------
    # Four Parallel Hierarchical Modality Encoders (Algorithm 1, lines 1-7)
    # --------------------------------------------------------------------------
    encoder_features: List[List] = [[] for _ in range(num_levels)]

    for m in range(4):
        x = modality_inputs[m]
        for l, c_out in enumerate(encoder_filters):
            if l == 0:
                x = DilatedConvBlock3D(
                    filters=c_out,
                    dilation_rate=1,
                    dropout_rate=dropout_rate,
                    name=f"Enc_M{m+1}_L{l+1}_Stem",
                )(x)
            else:
                x = layers.Conv3D(
                    filters=c_out,
                    kernel_size=(3, 3, 3),
                    strides=(2, 2, 2),
                    padding="same",
                    use_bias=False,
                    kernel_initializer="he_normal",
                    name=f"Enc_M{m+1}_L{l+1}_DownConv",
                )(x)
                x = NormActDrop3D(
                    dropout_rate=dropout_rate,
                    name=f"Enc_M{m+1}_L{l+1}_DownNorm",
                )(x)

            x = TCEBlock(
                filters=c_out,
                dropout_rate=dropout_rate,
                name=f"Enc_M{m+1}_L{l+1}_TCE",
            )(x)
            encoder_features[l].append(x)

    # --------------------------------------------------------------------------
    # Bottleneck Modality Fusion at Level 6 (4^3, 256 channels) (Algorithm 1, line 8)
    # --------------------------------------------------------------------------
    d_feat = GMFModule(
        modality_channels=encoder_filters[-1],
        out_channels=encoder_filters[-1],
        num_modalities=4,
        dropout_rate=dropout_rate,
        name="Bottleneck_L6_GMF",
    )(encoder_features[-1])

    s_accum = layers.Conv3D(
        filters=num_classes,
        kernel_size=(1, 1, 1),
        padding="same",
        kernel_initializer="he_normal",
        name="DeepSup_Head_L6",
    )(d_feat)

    # --------------------------------------------------------------------------
    # Progressive Upsampling Decoder with GMF & Deep Supervision (Algorithm 1, lines 9-14)
    # --------------------------------------------------------------------------
    for l in range(num_levels - 2, -1, -1):
        c_dec = encoder_filters[l]

        skip_fused = GMFModule(
            modality_channels=c_dec,
            out_channels=c_dec,
            num_modalities=4,
            dropout_rate=dropout_rate,
            name=f"Dec_L{l+1}_Skip_GMF",
        )(encoder_features[l])

        up_feat = UpSampleConvInNLReLU3D(
            filters=c_dec,
            name=f"Dec_L{l+1}_UpSampleConv",
        )(d_feat)

        concat_feat = layers.Concatenate(axis=-1, name=f"Dec_L{l+1}_Concat")(
            [up_feat, skip_fused]
        )
        d_feat = DilatedConvBlock3D(
            filters=c_dec,
            dilation_rate=1,
            dropout_rate=dropout_rate,
            name=f"Dec_L{l+1}_Refine",
        )(concat_feat)

        s_curr = layers.Conv3D(
            filters=num_classes,
            kernel_size=(1, 1, 1),
            padding="same",
            kernel_initializer="he_normal",
            name=f"DeepSup_Head_L{l+1}",
        )(d_feat)
        s_up = layers.UpSampling3D(
            size=(2, 2, 2),
            name=f"DeepSup_Up_L{l+2}_to_L{l+1}",
        )(s_accum)
        s_accum = layers.Add(name=f"DeepSup_Add_L{l+1}")([s_curr, s_up])

    s_final = layers.Conv3D(
        filters=num_classes,
        kernel_size=(1, 1, 1),
        padding="same",
        kernel_initializer="glorot_uniform",
        name="Final_Logits_Conv1x1x1",
    )(s_accum)
    outputs = layers.Activation("sigmoid", dtype="float32", name="Segmentation_Output")(
        s_final
    )

    return Model(inputs=model_inputs, outputs=outputs, name=name)


# ==============================================================================
# 5. Uncertainty-Regularized Weighted Loss (URWL) (Section 3.5, Eqs. 12-13)
# ==============================================================================

@_register_serializable
class URWLoss(tf.keras.losses.Loss):
    """Uncertainty-Regularized Weighted Loss (URWL) (Section 3.5, Eqs. 12 & 13)."""

    def __init__(
        self,
        lambda_entropy: float = 0.1,
        epsilon_dice: float = 1e-5,
        epsilon_weight: float = 1e-7,
        paper_exact_weights: bool = False,
        name: str = "URWLoss",
        **kwargs,
    ):
        """
        paper_exact_weights=True  -> Eq. (13) exactly as printed. A class with no
            voxels in the sample gets p_hat ~ 1e-7, so its weight becomes ~1 and
            the other classes ~1e-7: with batch size 1 and BraTS patches that
            contain no enhancing tumor, WT/TC then receive almost no gradient.
        paper_exact_weights=False (default) -> classes absent from the ground
            truth of a sample receive the MEAN inverse-frequency weight of the
            classes that are present (false positives are still penalised, but
            they no longer drown out the other classes). If nothing is present
            (pure background patch) all classes get equal weight.
        """
        super().__init__(name=name, **kwargs)
        self.lambda_entropy = lambda_entropy
        self.epsilon_dice = epsilon_dice
        self.epsilon_weight = epsilon_weight
        self.paper_exact_weights = paper_exact_weights

    def call(self, y_true, y_pred):
        g = ops.cast(y_true, "float32")
        p = ops.clip(ops.cast(y_pred, "float32"), 1e-7, 1.0 - 1e-7)

        spatial_axes = (1, 2, 3)

        # Eq. (13): Dynamic class weights w_c per mini-batch based on inverse frequency
        g_l1 = ops.sum(ops.abs(g), axis=spatial_axes)
        g_total = ops.sum(g_l1, axis=-1, keepdims=True)
        p_hat = (g_l1 / (g_total + self.epsilon_weight)) + self.epsilon_weight
        inv_p_hat = 1.0 / p_hat
        if not self.paper_exact_weights:
            present = ops.cast(g_l1 > 0.5, "float32")
            n_present = ops.sum(present, axis=-1, keepdims=True)
            mean_inv_present = ops.sum(present * inv_p_hat, axis=-1, keepdims=True) / (
                ops.maximum(n_present, 1.0)
            )
            inv_p_hat = ops.where(present > 0.5, inv_p_hat, mean_inv_present)
            # No class present at all -> uniform weights
            inv_p_hat = ops.where(n_present > 0.5, inv_p_hat, ops.ones_like(inv_p_hat))
        w = inv_p_hat / ops.sum(inv_p_hat, axis=-1, keepdims=True)

        # Eq. (12) Term 1: Weighted Dice Loss
        intersection = ops.sum(p * g, axis=spatial_axes)
        p_l1 = ops.sum(p, axis=spatial_axes)
        denom_per_class = p_l1 + g_l1

        weighted_num = 2.0 * ops.sum(w * intersection, axis=-1)
        weighted_den = ops.sum(w * denom_per_class, axis=-1) + self.epsilon_dice
        weighted_dice_loss = 1.0 - (weighted_num / weighted_den)

        # Eq. (12) Term 2: Weighted Binary Entropy Regularizer
        binary_entropy = -p * ops.log(p) - (1.0 - p) * ops.log(1.0 - p)
        mean_entropy_per_class = ops.mean(binary_entropy, axis=spatial_axes)
        weighted_entropy = ops.sum(w * mean_entropy_per_class, axis=-1) / (
            ops.sum(w, axis=-1) + self.epsilon_weight
        )

        total_loss = weighted_dice_loss + self.lambda_entropy * weighted_entropy
        return ops.mean(total_loss)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "lambda_entropy": self.lambda_entropy,
            "epsilon_dice": self.epsilon_dice,
            "epsilon_weight": self.epsilon_weight,
            "paper_exact_weights": self.paper_exact_weights,
        })
        return config


# ==============================================================================
# 6. Evaluation Metrics: DSC (%) and Hausdorff Distance (HD, mm) (Section 4.2)
# ==============================================================================

def dice_score_per_channel(
    y_true,
    y_pred,
    channel_idx: Optional[int] = None,
    threshold: float = 0.5,
    epsilon: float = 1e-5,
):
    """Computes hard Dice Similarity Coefficient (DSC) for WT (0), TC (1), ET (2), or Avg."""
    y_true_f = ops.cast(y_true > 0.5, "float32")
    y_pred_f = ops.cast(y_pred > threshold, "float32")

    if channel_idx is not None:
        y_true_f = y_true_f[..., channel_idx]
        y_pred_f = y_pred_f[..., channel_idx]

    axes = (1, 2, 3)
    intersection = ops.sum(y_true_f * y_pred_f, axis=axes)
    denominator = ops.sum(y_true_f, axis=axes) + ops.sum(y_pred_f, axis=axes)
    dsc = (2.0 * intersection + epsilon) / (denominator + epsilon)
    return ops.mean(dsc)


def dsc_wt(y_true, y_pred):
    """Whole Tumor (WT) Dice Similarity Coefficient."""
    return dice_score_per_channel(y_true, y_pred, channel_idx=0)


def dsc_tc(y_true, y_pred):
    """Tumor Core (TC) Dice Similarity Coefficient."""
    return dice_score_per_channel(y_true, y_pred, channel_idx=1)


def dsc_et(y_true, y_pred):
    """Enhancing Tumor (ET) Dice Similarity Coefficient."""
    return dice_score_per_channel(y_true, y_pred, channel_idx=2)


def dsc_avg(y_true, y_pred):
    """Average Dice Similarity Coefficient across WT, TC, and ET."""
    return dice_score_per_channel(y_true, y_pred, channel_idx=None)


def compute_hausdorff_distance_3d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    percentile: float = 95.0,
    empty_penalty: float = 373.13,
) -> float:
    """3D surface-to-surface Hausdorff distance (mm); HD95 by default.

    Empty-mask conventions (BraTS): both empty -> 0; exactly one empty ->
    `empty_penalty` (373.13 mm, the BraTS challenge value).
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt

    pred_bin = np.asarray(pred_mask > 0.5, dtype=bool)
    gt_bin = np.asarray(gt_mask > 0.5, dtype=bool)

    if not np.any(pred_bin) and not np.any(gt_bin):
        return 0.0
    if not np.any(pred_bin) or not np.any(gt_bin):
        return float(empty_penalty)

    # border_value=1: array edges are not treated as object surface
    pred_border = pred_bin ^ binary_erosion(pred_bin, border_value=1)
    gt_border = gt_bin ^ binary_erosion(gt_bin, border_value=1)

    dt_gt = distance_transform_edt(~gt_border, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=voxel_spacing)

    dists_pred_to_gt = dt_gt[pred_border]
    dists_gt_to_pred = dt_pred[gt_border]

    if percentile >= 100.0:
        return float(max(np.max(dists_pred_to_gt), np.max(dists_gt_to_pred)))
    return float(
        max(
            np.percentile(dists_pred_to_gt, percentile),
            np.percentile(dists_gt_to_pred, percentile),
        )
    )


if __name__ == "__main__":
    # Smoke test sized for a 4 GB GPU (patch 64^3, half-width filters, fp16 compute).
    keras.mixed_precision.set_global_policy("mixed_float16")
    print("Building UTriGate-Net (patch 64x64x64x4, filters halved, mixed precision)...")
    model = build_utrigate_net(
        input_shape=(64, 64, 64, 4),
        num_classes=3,
        encoder_filters=(4, 8, 16, 32, 64, 128),
        dropout_rate=0.1,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss=URWLoss(lambda_entropy=0.1),
        metrics=[dsc_wt, dsc_tc, dsc_et, dsc_avg],
    )
    print(f"Model successfully built! Total parameters: {model.count_params():,}")
    x = np.random.randn(1, 64, 64, 64, 4).astype("float32")
    y = (np.random.rand(1, 64, 64, 64, 3) > 0.9).astype("float32")
    print("One training step:", model.train_on_batch(x, y))