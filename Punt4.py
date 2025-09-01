import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# --- 1. Datos sintéticos ---
fs = 8000                       # Frecuencia de muestreo
t = np.linspace(0, 1, fs)       # 1 segundo
signal = np.sin(2 * np.pi * 440 * t)   # Señal seno 440 Hz

np.random.seed(42)
noise = 0.3 * np.random.randn(len(t))
signal_noisy = signal + noise

# --- 2. Preparación de dataset (ventaneo) ---
window = 20
X, Y = [], []
for i in range(len(signal_noisy) - window + 1):  # +1 para alinear con 't'
    X.append(signal_noisy[i:i+window])
    Y.append(signal[i+window-1])
X = np.array(X)
Y = np.array(Y)

# --- 3. Modelo con TensorFlow ---
model = tf.keras.Sequential([
    tf.keras.Input(shape=(window,)),       # evita el warning
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, Y, epochs=10, batch_size=32, verbose=1)

# --- 4. Predicción y reconstrucción ---
Y_pred = model.predict(X).flatten()
signal_filtered = np.concatenate([np.zeros(window-1), Y_pred])  # mismo largo que t

print("Tamaños -> t:", len(t), "| signal_filtered:", len(signal_filtered))

# --- 5. Gráfica comparativa ---
plt.figure(figsize=(10,4))
plt.plot(t[:200], signal[:200], label="Original (limpia)", linewidth=1.5)
plt.plot(t[:200], signal_noisy[:200], label="Con ruido", linewidth=0.8, alpha=0.6)
plt.plot(t[:200], signal_filtered[:200], label="Filtrada (IA)", linewidth=2)
plt.legend(loc="upper right", fontsize=10)
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.title("Zoom: comparación señal limpia, ruidosa y filtrada")
plt.grid(True, alpha=0.3)
plt.show()


# --- 6. Métrica opcional: SNR ---
def snr_db(x, e):
    return 10*np.log10(np.sum(x**2)/np.sum(e**2))

snr_in  = snr_db(signal, signal_noisy - signal)
snr_out = snr_db(signal, signal_filtered - signal)
print(f"SNR entrada: {snr_in:.2f} dB | SNR salida: {snr_out:.2f} dB | Mejora: {snr_out - snr_in:.2f} dB")
