import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping


(x_train_full, y_train_full), (x_test, y_test) = datasets.cifar10.load_data()


x_train_full = x_train_full.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0


num_classes = 10
y_train_full = tf.keras.utils.to_categorical(y_train_full, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)


val_size = 5000
x_val = x_train_full[-val_size:]
y_val = y_train_full[-val_size:]
x_train = x_train_full[:-val_size]
y_train = y_train_full[:-val_size]

print(f"Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

datagen = ImageDataGenerator(
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    rotation_range=10
)
datagen.fit(x_train)


def create_model(activation='softmax', loss='categorical_crossentropy'):
    model = models.Sequential([
        
        layers.Conv2D(16, 3, padding='same', input_shape=(32,32,3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(16, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

       
        layers.Conv2D(32, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        
        layers.Conv2D(64, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),

        
        layers.GlobalAveragePooling2D(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation=activation)
    ])
    
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model


def train_and_evaluate(loss_name, activation, loss_function):
    print(f"\n{'='*60}")
    print(f"Обучение с функцией потерь: {loss_name}")
    print('='*60)
    
    model = create_model(activation=activation, loss=loss_function)
    
    early_stop = EarlyStopping(monitor='val_accuracy', patience=10, 
                               restore_best_weights=True, verbose=1)
    
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=50,
        validation_data=(x_val, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    
    
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nРезультаты для {loss_name}:")
    print(f"  Тестовая точность: {test_acc:.4f}")
    print(f"  Тестовая ошибка:   {test_loss:.4f}")
    
    
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    print(f"  Лучшая валидационная точность: {max(history.history['val_accuracy']):.4f} (эпоха {best_epoch})")
    
    return history, test_acc


hist_cc, acc_cc = train_and_evaluate(
    loss_name="categorical_crossentropy",
    activation="softmax",
    loss_function="categorical_crossentropy"
)


hist_bc, acc_bc = train_and_evaluate(
    loss_name="binary_crossentropy",
    activation="sigmoid",
    loss_function="binary_crossentropy"
)


hist_mse, acc_mse = train_and_evaluate(
    loss_name="mean_squared_error",
    activation="softmax",
    loss_function="mean_squared_error"
)


print("\n" + "="*60)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("="*60)
print(f"{'Функция потерь':<25} {'Тестовая точность':<20}")
print("-"*60)
print(f"{'categorical_crossentropy':<25} {acc_cc:.4f}")
print(f"{'binary_crossentropy':<25} {acc_bc:.4f}")
print(f"{'mean_squared_error':<25} {acc_mse:.4f}")
