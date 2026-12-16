import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="CNN Handwritten Digit Explorer",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 How a CNN Recognizes Handwritten Digits")
st.write(
    "Draw a digit, then explore how convolution, ReLU, pooling, "
    "dense layers and softmax turn pixels into a prediction."
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.step-card {
    border: 1px solid rgba(128,128,128,.35);
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# MODEL: MNIST CNN
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Training the CNN on the MNIST dataset (first run only)...")
def load_or_train_model():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1), name="input_image"),

        tf.keras.layers.Conv2D(
            8, (3, 3), padding="valid", name="conv1"
        ),
        tf.keras.layers.ReLU(name="relu1"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool1"),

        tf.keras.layers.Conv2D(
            16, (3, 3), padding="valid", name="conv2"
        ),
        tf.keras.layers.ReLU(name="relu2"),
        tf.keras.layers.MaxPooling2D((2, 2), name="pool2"),

        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(64, activation="relu", name="dense"),
        tf.keras.layers.Dense(10, activation="softmax", name="output")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # A few epochs are enough for a live teaching demonstration.
    model.fit(
        x_train, y_train,
        epochs=3,
        batch_size=128,
        validation_split=0.1,
        verbose=0
    )

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    return model, float(test_accuracy)


model, test_accuracy = load_or_train_model()

# Explicitly call the Sequential model so Keras registers its input tensor.
# This avoids the "layer sequential has never been called" error in Keras 3.
_ = model(tf.zeros((1, 28, 28, 1), dtype=tf.float32))

# Build a second model that exposes intermediate layer outputs.
layer_names = ["conv1", "relu1", "pool1", "conv2", "relu2", "pool2"]
activation_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[model.get_layer(name).output for name in layer_names]
)


# ------------------------------------------------------------
# IMAGE PREPROCESSING
# ------------------------------------------------------------
def prepare_canvas_image(canvas_rgba):
    """Convert a white-on-black canvas drawing to MNIST-style 28x28 input.

    MNIST digits are scaled to fit inside a 20x20 box, then placed on a
    28x28 canvas. We additionally center the ink by its intensity-weighted
    center of mass to reduce sensitivity to where the user drew the digit.
    """
    if canvas_rgba is None:
        return None

    try:
        rgba = np.asarray(canvas_rgba).astype(np.uint8)
        if rgba.ndim != 3 or rgba.shape[2] < 3:
            return None

        # Convert the white pen / black background to grayscale.
        gray = Image.fromarray(rgba[:, :, :3], mode="RGB").convert("L")
        gray_arr = np.asarray(gray)
        if gray_arr.max() < 10:
            return None

        # Find the tight bounding box around actual ink (ignore faint noise).
        mask = gray_arr > 24
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None

        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        digit = gray.crop((left, top, right, bottom))

        # Fit the digit inside 20x20 while preserving its aspect ratio.
        width, height = digit.size
        scale = 20.0 / max(width, height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        digit = digit.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Place on a black 28x28 canvas.
        normalized = Image.new("L", (28, 28), color=0)
        paste_x = (28 - new_width) // 2
        paste_y = (28 - new_height) // 2
        normalized.paste(digit, (paste_x, paste_y))

        # Shift so the intensity-weighted center of mass is at (13.5, 13.5).
        arr = np.asarray(normalized).astype(np.float32)
        total = float(arr.sum())
        if total > 0:
            yy, xx = np.indices(arr.shape)
            center_x = float((xx * arr).sum() / total)
            center_y = float((yy * arr).sum() / total)
            shift_x = int(round(13.5 - center_x))
            shift_y = int(round(13.5 - center_y))
            # PIL affine transform translates without wrapping pixels around.
            normalized = normalized.transform(
                (28, 28),
                Image.Transform.AFFINE,
                (1, 0, -shift_x, 0, 1, -shift_y),
                resample=Image.Resampling.BICUBIC,
                fillcolor=0
            )

        arr = np.asarray(normalized).astype("float32") / 255.0
        return arr.reshape(1, 28, 28, 1)
    except (ValueError, TypeError, RuntimeError, IndexError):
        return None


# ------------------------------------------------------------
# 3D CONCEPTUAL CNN ARCHITECTURE
# ------------------------------------------------------------
def make_architecture_figure():
    fig = go.Figure()

    layers = [
        ("Input\n28×28×1", 0, 28, 1),
        ("Conv1\n26×26×8", 1.5, 26, 8),
        ("Pool1\n13×13×8", 3, 13, 8),
        ("Conv2\n11×11×16", 4.5, 11, 16),
        ("Pool2\n5×5×16", 6, 5, 16),
        ("Dense\n64", 7.5, 8, 1),
        ("Output\n10 classes", 9, 10, 1),
    ]

    # Draw representative neurons/feature-map points.
    for label, x, height, depth in layers:
        ys = np.linspace(-1.4, 1.4, min(max(depth, 2), 8))
        zs = np.linspace(-1.0, 1.0, min(max(height // 3, 2), 7))
        xx, yy, zz = [], [], []
        for y in ys:
            for z in zs:
                xx.append(x)
                yy.append(y)
                zz.append(z)

        fig.add_trace(go.Scatter3d(
            x=xx, y=yy, z=zz,
            mode="markers",
            name=label.replace("\n", " "),
            marker=dict(size=5, opacity=0.9, line=dict(width=1, color='rgba(255,255,255,0.3)')),
            hovertemplate=label + "<extra></extra>"
        ))

        # Vertical tracking line for each layer
        fig.add_trace(go.Scatter3d(
            x=[x, x], y=[-1.7, 1.7], z=[-1.25, -1.25],
            mode="lines",
            showlegend=False,
            line=dict(width=4, dash="dot", color="rgba(255, 255, 255, 0.4)"),
            hoverinfo="skip"
        ))

    # Connect representative centers between consecutive layers (higher visibility)
    for i in range(len(layers) - 1):
        x0 = layers[i][1]
        x1 = layers[i + 1][1]
        for y0 in [-1.0, 0.0, 1.0]:
            for y1 in [-1.0, 0.0, 1.0]:
                fig.add_trace(go.Scatter3d(
                    x=[x0, x1], y=[y0, y1], z=[0, 0],
                    mode="lines",
                    line=dict(width=1.5, color="rgba(0, 191, 255, 0.45)"),  # Cyan glow lines
                    showlegend=False,
                    hoverinfo="skip"
                ))

    fig.update_layout(
        template="plotly_dark",  # <-- Switches the entire background to beautiful dark mode
        title="CNN architecture — conceptual 3D neuron / feature-map view",
        height=570,
        paper_bgcolor="rgba(15, 23, 42, 1)",  # Deep navy slate background
        plot_bgcolor="rgba(15, 23, 42, 1)",
        margin=dict(l=0, r=0, t=55, b=0),
        scene=dict(
            xaxis=dict(
                title="Layer progression", 
                tickvals=[x[1] for x in layers],
                ticktext=[x[0].replace("\n", " ") for x in layers],
                gridcolor="rgba(255, 255, 255, 0.15)",
                backgroundcolor="rgba(10, 15, 30, 1)"  # Contrast floor base
            ),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.8, y=1.7, z=1.2))
        ),
        legend=dict(orientation="h", y=-0.1)
    )
    return fig


# ------------------------------------------------------------
# SIDEBAR: EXPLANATION / MODEL INFO
# ------------------------------------------------------------
with st.sidebar:
    st.header("About this model")
    st.metric("MNIST test accuracy", f"{test_accuracy * 100:.2f}%")
    st.write("**Training dataset:** MNIST handwritten digits")
    st.write("**Input shape:** 28 × 28 × 1")
    st.write("**Classes:** 10 (digits 0–9)")
    st.divider()
    st.subheader("CNN structure")
    st.code(
        "Input: 28×28×1\n"
        "Conv2D: 8 filters, 3×3\n"
        "ReLU\n"
        "MaxPool: 2×2\n"
        "Conv2D: 16 filters, 3×3\n"
        "ReLU\n"
        "MaxPool: 2×2\n"
        "Flatten\n"
        "Dense: 64\n"
        "Softmax: 10",
        language="text"
    )
    st.caption("The first launch downloads MNIST and trains the model. "
               "Later reruns reuse the cached model.")


# ------------------------------------------------------------
# DRAWING AREA
# ------------------------------------------------------------
st.header("1. Draw a handwritten digit")

if "canvas_reset" not in st.session_state:
    st.session_state.canvas_reset = 0

left, right = st.columns([1, 1])

with left:
    st.write("Draw one digit from 0 to 9 in the black box.")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"digit_canvas_{st.session_state.canvas_reset}",
        update_streamlit=True,
        return_image_data=True
    )

    clear_col, predict_col = st.columns(2)
    with clear_col:
        if st.button("🧹 Clear canvas", use_container_width=True):
            st.session_state.canvas_reset += 1
            st.rerun()

with right:
    st.info(
        "The neural network expects a 28 × 28 grayscale image. "
        "Your 280 × 280 drawing is resized and normalized before prediction."
    )
    st.markdown("**Preprocessing mathematics**")
    st.latex(r"x_{normalized} = \frac{x_{pixel}}{255}")
    st.markdown(
        "- Detect and crop the handwritten strokes\n"
        "- Resize proportionally to fit inside 20 × 20 pixels\n"
        "- Place on a 28 × 28 black image\n"
        "- Center the ink using its center of mass\n"
        "- Normalize pixel intensity from 0–255 to 0–1\n"
        "- Final tensor shape: (1, 28, 28, 1)"
    )

input_tensor = None
try:
    if canvas_result is not None:
        input_tensor = prepare_canvas_image(canvas_result.image_data)
except (AttributeError, RuntimeError, ValueError):
    # An untouched drawable canvas can raise RuntimeError when image_data is read.
    input_tensor = None

with predict_col:
    predict_clicked = st.button(
        "🔍 Predict digit",
        type="primary",
        use_container_width=True
    )

if predict_clicked:
    if input_tensor is None:
        st.warning("Please draw a digit before clicking Predict.")
    else:
        st.session_state["digit_input"] = input_tensor
        st.session_state["has_prediction"] = True

# Keep the last submitted prediction visible even if Streamlit reruns.
if "has_prediction" in st.session_state and st.session_state["has_prediction"]:
    x = st.session_state["digit_input"]

    # --------------------------------------------------------
    # PREDICTION AND ACTIVATIONS
    # --------------------------------------------------------
    probabilities = model.predict(x, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])

    activations = activation_model.predict(x, verbose=0)

    st.divider()
    st.header("2. Neural network architecture")
    st.plotly_chart(make_architecture_figure(), use_container_width=True)

    st.caption(
        "The 3D diagram is a conceptual view. It shows representative nodes "
        "and connections; the activation maps below come from the actual trained CNN."
    )

    # --------------------------------------------------------
    # INPUT IMAGE
    # --------------------------------------------------------
    st.header("3. Step-by-step processing")

    st.subheader("Step 1 — Input image")
    c1, c2, c3 = st.columns([1, 1, 2])

    with c1:
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(x[0, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title("28 × 28 input")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.metric("Input pixels", "784")
        st.metric("Tensor shape", "1 × 28 × 28 × 1")

    with c3:
        st.markdown("**What is happening?**")
        st.write(
            "The raw canvas is cropped to the ink, resized proportionally to "
            "fit within 20 × 20 pixels, and centered on a 28 × 28 black image. "
            "Pixel values are then scaled from 0–255 to 0–1. The leading 1 "
            "in the tensor shape is the batch size: one drawing."
        )

    # --------------------------------------------------------
    # CONVOLUTION
    # --------------------------------------------------------
    st.subheader("Step 2 — Convolution layer 1")
    st.latex(
        r"Output(i,j,k)=\sum_{m=0}^{2}\sum_{n=0}^{2}"
        r"Input(i+m,j+n)\,Filter_k(m,n)+b_k"
    )
    st.write(
        "Eight learnable 3 × 3 filters slide across the input. "
        "Each filter responds to patterns such as edges, curves and strokes."
    )

    conv1 = activations[0][0]
    cols = st.columns(4)
    for i in range(min(8, conv1.shape[-1])):
        fig, ax = plt.subplots(figsize=(2.2, 2.2))
        ax.imshow(conv1[:, :, i], cmap="viridis")
        ax.set_title(f"Filter {i + 1}")
        ax.axis("off")
        with cols[i % 4]:
            st.pyplot(fig)
        plt.close(fig)

    st.caption(f"Output shape: {tuple(activations[0].shape[1:])} "
               "per image (26 × 26 × 8).")

    # --------------------------------------------------------
    # RELU
    # --------------------------------------------------------
    st.subheader("Step 3 — ReLU activation")
    st.latex(r"ReLU(x)=\max(0,x)")
    st.write(
        "ReLU replaces negative values with zero and keeps positive values. "
        "This introduces non-linearity, helping the network learn complex patterns."
    )

    relu1 = activations[1][0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].imshow(conv1[:, :, 0], cmap="viridis")
    axes[0].set_title("Before ReLU")
    axes[1].imshow(relu1[:, :, 0], cmap="viridis")
    axes[1].set_title("After ReLU")
    for ax in axes:
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # MAX POOLING
    # --------------------------------------------------------
    st.subheader("Step 4 — Max pooling")
    st.latex(
        r"Output(i,j)=\max\{"
        r"x_{2i,2j},x_{2i+1,2j},x_{2i,2j+1},x_{2i+1,2j+1}\}"
    )
    st.write(
        "A 2 × 2 window selects the largest value. This reduces the spatial "
        "size while retaining strong detected features."
    )

    pool1 = activations[2][0]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].imshow(relu1[:, :, 0], cmap="viridis")
    axes[0].set_title("Before pooling: 26 × 26")
    axes[1].imshow(pool1[:, :, 0], cmap="viridis")
    axes[1].set_title("After pooling: 13 × 13")
    for ax in axes:
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # SECOND CONVOLUTION BLOCK
    # --------------------------------------------------------
    st.subheader("Step 5 — Second convolution block")
    st.write(
        "The second convolution layer has 16 filters. It combines simpler "
        "features from the first block into more complex patterns."
    )

    conv2 = activations[3][0]
    relu2 = activations[4][0]
    pool2 = activations[5][0]

    st.markdown("**Second convolution feature maps**")
    cols = st.columns(4)
    for i in range(min(8, conv2.shape[-1])):
        fig, ax = plt.subplots(figsize=(2.2, 2.2))
        ax.imshow(conv2[:, :, i], cmap="viridis")
        ax.set_title(f"Filter {i + 1}")
        ax.axis("off")
        with cols[i % 4]:
            st.pyplot(fig)
        plt.close(fig)

    d1, d2, d3 = st.columns(3)
    d1.metric("Conv2 output", "11 × 11 × 16")
    d2.metric("After ReLU", "11 × 11 × 16")
    d3.metric("After pooling", "5 × 5 × 16")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    axes[0].imshow(conv2[:, :, 0], cmap="viridis")
    axes[0].set_title("Conv2")
    axes[1].imshow(relu2[:, :, 0], cmap="viridis")
    axes[1].set_title("ReLU")
    axes[2].imshow(pool2[:, :, 0], cmap="viridis")
    axes[2].set_title("Max pool")
    for ax in axes:
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # FLATTEN AND DENSE
    # --------------------------------------------------------
    st.subheader("Step 6 — Flatten and fully connected layer")
    st.latex(r"5\times5\times16=400\ features")
    st.write(
        "The 5 × 5 × 16 feature maps are flattened into a vector of 400 values. "
        "A dense layer with 64 neurons combines these learned features."
    )
    st.code(
        "5 × 5 × 16 feature map\n"
        "        ↓ Flatten\n"
        "400-element vector\n"
        "        ↓ Dense layer + ReLU\n"
        "64 learned activations"
    )

    # --------------------------------------------------------
    # SOFTMAX / OUTPUT
    # --------------------------------------------------------
    st.subheader("Step 7 — Softmax output")
    st.latex(
        r"P(y=i)=\frac{e^{z_i}}{\sum_{j=0}^{9}e^{z_j}}"
    )
    st.write(
        "The output layer has 10 neurons, one for each digit. Softmax converts "
        "the output scores into probabilities that add up to approximately 1."
    )

    result1, result2 = st.columns([1, 2])
    with result1:
        st.success(f"Predicted digit: **{predicted_digit}**")
        st.metric("Model confidence", f"{confidence * 100:.2f}%")
    with result2:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.bar(np.arange(10), probabilities)
        ax.set_xticks(np.arange(10))
        ax.set_xlabel("Digit")
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)
        ax.set_title("Probability assigned to each digit")
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Numerical output from the 10 neurons**")
    probability_cols = st.columns(5)
    for digit in range(10):
        with probability_cols[digit % 5]:
            st.metric(str(digit), f"{probabilities[digit] * 100:.2f}%")

    st.divider()
    st.subheader("What did we learn?")
    st.write(
        f"The CNN received 784 pixel values, extracted visual patterns through "
        f"convolution and pooling, combined those patterns in a dense layer, "
        f"and assigned the highest probability to digit **{predicted_digit}**."
    )
    st.caption(
        "The confidence is the model's softmax probability, not a guarantee "
        "that the prediction is correct. Unusual handwriting can produce errors."
    )

else:
    st.info("Draw a digit above and click **Predict digit** to reveal the live CNN walkthrough.")

st.divider()
st.caption("Educational demonstration | TensorFlow + Keras + Streamlit + Plotly")
