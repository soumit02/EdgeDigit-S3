# =====================================================================
# MNIST small CNN -> INT8 quantization -> C array for ESP32-S3
# For Google Colab: put each "# %%" block in a separate cell
# =====================================================================

# %% [1] Import
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
EPOCHS = 30
tf.random.set_seed(SEED)
np.random.seed(SEED)

# %% [2] Load and split data (train / validation / test)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 0-255 -> 0.0-1.0 and add channel dimension: (N,28,28) -> (N,28,28,1)
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

# keep a separate validation set, so the model is not "selected" using test data
VAL_N = min(6000, len(x_train) // 5)
x_val, y_val = x_train[-VAL_N:], y_train[-VAL_N:]
x_train, y_train = x_train[:-VAL_N], y_train[:-VAL_N]
print("train:", x_train.shape, "val:", x_val.shape, "test:", x_test.shape)

# %% [3] Data augmentation (to better match real camera images)
# Important: augmentation is kept outside the model, so it does not go into TFLite
augment = keras.Sequential([
    layers.RandomRotation(0.05),                 # about ±18 degrees
    layers.RandomTranslation(0.10, 0.10),        # shift by 10%
    layers.RandomZoom(0.10),                     # zoom in/out
    layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
    layers.GaussianNoise(0.05),                  # sensor noise
])


def make_ds(x, y, training):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(10000, seed=SEED)
    ds = ds.batch(128)
    if training:
        ds = ds.map(
            lambda a, b: (tf.clip_by_value(augment(a, training=True), 0.0, 1.0), b),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(x_train, y_train, True)
val_ds = make_ds(x_val, y_val, False)
test_ds = make_ds(x_test, y_test, False)


# %% [4] Small CNN model (~24K parameters)
def build_model():
    inp = keras.Input(shape=(28, 28, 1))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inp, out, name="mnist_tiny_cnn")


model = build_model()
model.summary()


# %% [5] Parameters, model size and MACs
def count_macs(m):
    macs = 0
    for l in m.layers:
        if isinstance(l, layers.Conv2D):
            _, h, w, c = l.output.shape
            k = l.kernel_size[0] * l.kernel_size[1]
            cin = l.input.shape[-1]
            macs += h * w * c * k * cin
        elif isinstance(l, layers.Dense):
            macs += l.input.shape[-1] * l.units
    return macs


params = model.count_params()
print(f"Parameters : {params:,}")
print(f"FP32 size  : {params * 4 / 1024:.1f} KB")
print(f"INT8 size  : {params * 1 / 1024:.1f} KB")
print(f"MACs       : {count_macs(model):,}")


# %% [5b] Estimate of activation memory (tensor arena)
# Rule: number of values in each layer output = H x W x C (weights/filters not counted)
#       INT8: 1 value = 1 byte, FP32: 4 bytes
#       While a layer runs, both its input and output stay in RAM
#       Largest (input + output) among all layers = estimated peak
# Note: this is only an estimate. TFLite Micro reports the real number on the ESP32
def activation_report(m):
    def n(shape):
        return int(np.prod([d for d in shape[1:] if d is not None]))

    print(f"{'Layer':<26}{'Output shape':<18}{'Out':>8}{'In+Out':>9}")
    peak = 0
    total_no_reuse = n(m.input.shape)  # also count the input image values
    for l in m.layers:
        if isinstance(l, (layers.InputLayer, layers.Dropout)):
            continue  # Dropout is not used during inference
        out_n, in_n = n(l.output.shape), n(l.input.shape)
        peak = max(peak, in_n + out_n)
        total_no_reuse += out_n
        print(f"{l.name:<26}{str(l.output.shape[1:]):<18}{out_n:>8,}{in_n + out_n:>9,}")
    print(f"\nEstimated peak (INT8)          : {peak:,} byte = {peak / 1024:.1f} KB")
    print(f"Estimated peak (if FP32)       : {peak * 4:,} byte = {peak * 4 / 1024:.1f} KB")
    print(f"Without buffer reuse (INT8)    : {total_no_reuse:,} byte = {total_no_reuse / 1024:.1f} KB")


activation_report(model)

# %% [6] Train
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                  restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# %% [7] Test (FP32)
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"FP32 test accuracy: {test_acc:.4f}")
model.save("mnist_cnn.keras")


# %% [8] INT8 Quantization (PTQ) -> .tflite
def representative_data_gen():
    # calibration: show part of the training data to set scale/zero-point
    for i in range(min(300, len(x_train))):
        yield [x_train[i:i + 1]]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()

with open("mnist_cnn_int8.tflite", "wb") as f:
    f.write(tflite_model)
print(f".tflite size: {len(tflite_model) / 1024:.1f} KB")

# %% [9] Check INT8 model accuracy (on PC)
interp = tf.lite.Interpreter(model_content=tflite_model)
interp.allocate_tensors()
inp_d = interp.get_input_details()[0]
out_d = interp.get_output_details()[0]
in_scale, in_zp = inp_d["quantization"]
print("Input  scale, zero_point:", in_scale, in_zp)
print("Output scale, zero_point:", out_d["quantization"])

N = min(2000, len(x_test))
correct = 0
for i in range(N):
    q = np.round(x_test[i:i + 1] / in_scale + in_zp).astype(np.int8)
    interp.set_tensor(inp_d["index"], q)
    interp.invoke()
    pred = np.argmax(interp.get_tensor(out_d["index"]))
    correct += int(pred == y_test[i])
print(f"INT8 test accuracy ({N} samples): {correct / N:.4f}")


# %% [10] Create C array for the ESP32 project
def to_c_array(data, name="g_model_data"):
    out = [f"alignas(16) const unsigned char {name}[] = {{"]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        out.append("  " + chunk + ",")
    out.append("};")
    out.append(f"const unsigned int {name}_len = {len(data)};")
    return "\n".join(out)


with open("model_data.cc", "w") as f:
    f.write(to_c_array(tflite_model))
print("model_data.cc created")