import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
import os, zipfile, io, re
from PIL import Image
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard, ReduceLROnPlateau, CSVLogger
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import datetime
from tensorflow.keras import backend as K

# 画像入力サイズ
image_size=256

score = []
with open('score.csv', mode='r', encoding='utf-8') as file:
    reader = csv.reader(file)
    for row in reader:
        score.append(row)

# ZIP読み込み
z = zipfile.ZipFile('./dataset/training_images.zip')
# 画像ファイルパスのみ取得
imgfiles = [ x for x in z.namelist() if re.search(r"\.jpe?g$", x, re.IGNORECASE)]
X=[]
Y=[]
for imgfile in imgfiles:
    # ZIPから画像読み込み
    image = Image.open(io.BytesIO(z.read(imgfile)))
    # RGB変換
    image = image.convert('RGB')
    # リサイズ
    image = image.resize((image_size, image_size))
    # 画像から配列に変換
    data = np.asarray(image)
    file = os.path.basename(imgfile)
    file_split = [i for i in file.split('_')]
    X.append(data)
    Y.append(float(score[int(file_split[0])][0]))
z.close()
X_train = np.array(X)
Y_train = np.array(Y)
del z, imgfiles
print(X_train.shape, Y_train.shape)

# ZIP読み込み
z = zipfile.ZipFile('./dataset/validation_images.zip')
# 画像ファイルパスのみ取得
imgfiles = [ x for x in z.namelist() if re.search(r"\.jpe?g$", x, re.IGNORECASE)]
X=[]
Y=[]
for imgfile in imgfiles:
    # ZIPから画像読み込み
    image = Image.open(io.BytesIO(z.read(imgfile)))
    # RGB変換
    image = image.convert('RGB')
    # リサイズ
    image = image.resize((image_size, image_size))
    # 画像から配列に変換
    data = np.asarray(image)
    file = os.path.basename(imgfile)
    file_split = [i for i in file.split('_')]
    X.append(data)
    Y.append(float(score[int(file_split[0])][0]))
z.close()
X_valid = np.array(X)
Y_valid = np.array(Y)
del z, imgfiles
print(X_valid.shape, Y_valid.shape)

# ZIP読み込み
z = zipfile.ZipFile('./dataset/test_images.zip')
# 画像ファイルパスのみ取得
imgfiles = [ x for x in z.namelist() if re.search(r"\.jpe?g$", x, re.IGNORECASE)]
X=[]
Y=[]
for imgfile in imgfiles:
    # ZIPから画像読み込み
    image = Image.open(io.BytesIO(z.read(imgfile)))
    # RGB変換
    image = image.convert('RGB')
    # リサイズ
    image = image.resize((image_size, image_size))
    # 画像から配列に変換
    data = np.asarray(image)
    file = os.path.basename(imgfile)
    file_split = [i for i in file.split('_')]
    X.append(data)
    Y.append(float(score[int(file_split[0])][0]))
z.close()
X_test = np.array(X)
Y_test = np.array(Y)
del z, imgfiles
print(X_test.shape, Y_test.shape)

# データ型の変換＆正規化
X_train = X_train.astype('float32') / 255
X_valid = X_valid.astype('float32') / 255
X_test = X_test.astype('float32') / 255

base_model = ResNet50(
    include_top = False,
    weights = "imagenet",
    input_shape = (image_size, image_size, 3)
)

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(1)(x)

datagen = ImageDataGenerator(
    featurewise_center = False,
    samplewise_center = False,
    featurewise_std_normalization = False,
    samplewise_std_normalization = False,
    zca_whitening = False,
    rotation_range = 0,
    width_shift_range = 0.1,
    height_shift_range = 0.1,
    horizontal_flip = True,
    vertical_flip = False
)

# EarlyStopping
early_stopping = EarlyStopping(
    monitor = 'val_loss',
    patience = 10,
    verbose = 1
)

# ModelCheckpoint
weights_dir = './weights/'
if os.path.exists(weights_dir) == False:
    os.mkdir(weights_dir)
model_checkpoint = ModelCheckpoint(filepath=os.path.join('tmp', 'model-{epoch:02d}.h5'), monitor='val_loss', save_best_only=True)
csv_logger = CSVLogger('tmp/training.log')

# reduce learning rate
reduce_lr = ReduceLROnPlateau(
    monitor = 'val_loss',
    factor = 0.1,
    patience = 3,
    verbose = 1
)

# log for TensorBoard
logging = TensorBoard(log_dir = "./log/")

# RMSE
def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis = -1))

# ネットワーク定義
model = Model(inputs = base_model.input, outputs = predictions)

print(model.summary()) # ニューラルネットワーク構造の表示

#122層までfreeze
for layer in model.layers[:122]:
    layer.trainable = False

    # Batch Normalizationのfreeze解除
    if layer.name.startswith('batch_normalization'):
        layer.trainable = True
    if layer.name.endswith('bn'):
        layer.trainable = True

#123層以降、学習させる
for layer in model.layers[123:]:
    layer.trainable = True

# layer.trainableの設定後にcompile
model.compile(
    optimizer = Adam(),
    loss = root_mean_squared_error,
)

#time
now = datetime.datetime.now()
print(now)
hist = model.fit(
    datagen.flow(X_train, Y_train, batch_size = 32),
    steps_per_epoch = X_train.shape[0] // 32,
    epochs = 50,
    validation_data = (X_valid, Y_valid),
    callbacks = [reduce_lr, model_checkpoint, csv_logger],
    shuffle = True,
    verbose = 1
)
now = datetime.datetime.now()
print(now)

plt.figure(figsize=(18,6))

# loss
plt.subplot(1, 2, 1)
plt.plot(hist.history["loss"], label="Loss", marker="o")
plt.plot(hist.history["val_loss"], label="Val_loss", marker="o")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(loc="best")
plt.grid(color='gray', alpha=0.2)

plt.show()

score = model.evaluate(X_test, Y_test, verbose=1)
print("evaluate loss: {}".format(score))

model_dir = './model/'
if os.path.exists(model_dir) == False:
    os.mkdir(model_dir)

model.save(model_dir + 'model.hdf5')
model.save('./tmp/model.hdf5')

# optimizerのない軽量モデルを保存（学習や評価不可だが、予測は可能）
model.save(model_dir + 'model-opt.hdf5', include_optimizer = False)
model.save('./tmp/model-opt.hdf5', include_optimizer = False)

# 学習終了後，履歴情報を保存する．
import json
with open('./tmp/history.json', 'w') as f:
    json.dump(str(hist.history), f)

# testデータ30件の予測値
preds = model.predict(X_test[0:30])

# testデータ30件の画像と正解値＆予測値を出力
plt.figure(figsize=(16, 6))
for i in range(30):
    plt.subplot(3, 10, i+1)
    plt.axis("off")
    pred = round(preds[i][0], 3)
    true = round(Y_test[i], 3)
    if abs(pred - true) < 0.581: # 性能が低い場合，数字を赤で表示する時は変更
        plt.title(str(true) + '\n' + str(pred))
    else:
        plt.title(str(true) + '\n' + str(pred), color = "red")
    plt.imshow(X_test[i])
plt.show()